"""
Stage 6 — Automated Quality Filtering.

Applies filters in cost-order (cheapest first, most expensive last):
  1. Structural  — field presence, length bounds, repetition
  2. Heuristic   — info density, contradiction markers
  3. Code        — sandboxed code execution (code domain)
  4. LLM Judge   — sampled quality scoring (all domains)

Writes a filtered JSONL and a JSON filter report.

Judge hand-off (``llm_judge.backend: handoff``): the filter pass samples
records exactly as the HTTP judge would, but marks them ``judge.status:
pending`` instead of calling a model, and the stage is not completed.
``run-stage stage6_filter --dump-requests`` exports the pending judge calls;
``--import-responses`` records the verdicts and, once every pending record
has one, removes rejected records, updates decisions, stats and the report,
and completes the stage.

Debug mode (``stage6_filter.debug_rejections: true``):
  Scans the input, collects the first N rejected records with their reasons,
  writes them to ``debug_rejection_path``, then stops.  The checkpoint DB is
  not touched, so the run is completely safe to repeat after inspection.
"""
from __future__ import annotations

import json
import logging
import os
import random
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import orjson

from sft_pipeline.checkpoint import CheckpointManager
from sft_pipeline.config import PipelineConfig
from sft_pipeline.filters.code_verifier import check_code
from sft_pipeline.filters.heuristic import check_heuristic
from sft_pipeline.filters.llm_judge import check_llm_judge
from sft_pipeline.filters.structural import check_structural
from sft_pipeline.storage import ensure_dir, iter_jsonl, iter_jsonl_dir

logger = logging.getLogger(__name__)

STAGE = "stage6_filter"


def _parse_record(record: dict, delimiters) -> None:
    """
    Populate ``reasoning`` / ``answer`` from the raw ``response`` in place.

    Stage 5 writes raw responses only; the code filter (and the export
    schema) need the parsed fields. Uses the configured reasoning delimiters —
    set ``stage5_inference.delimiters`` to whatever the teacher actually
    emitted (e.g. ``<|channel>thought`` / ``<channel|>``).
    """
    from sft_pipeline.inference.output_parser import parse_output

    if record.get("reasoning") or record.get("answer"):
        return  # already parsed
    response = record.get("response")
    if not response:
        return
    parsed = parse_output(response, delimiters)
    record["reasoning"] = parsed.reasoning
    record["answer"] = parsed.answer


def _apply_filters(record: dict, s6, rng: random.Random, delimiters=None) -> str | None:
    """
    Run the full filter chain on *record*.

    Returns the rejection reason string (``"filter_name:sub_reason"``) if the
    record was rejected, or ``None`` if it passed all filters.
    """
    domain = record.get("domain", "general")
    record.pop("judge", None)  # A rerun must not report an inherited prior verdict.

    if s6.parse_responses and delimiters is not None:
        _parse_record(record, delimiters)

    # 1. Structural
    r = check_structural(record, s6.structural)
    if not r.passed:
        return f"structural:{r.reason}"

    # 2. Heuristic
    r = check_heuristic(record, s6.heuristic)
    if not r.passed:
        return f"heuristic:{r.reason}"

    # 3. Code (only for code domain)
    if s6.code.enabled and domain in s6.code.domains:
        r = check_code(record, s6.code)
        if not r.passed:
            return f"code:{r.reason}"

    # 4. LLM Judge (sampled)
    r = check_llm_judge(record, s6.llm_judge, rng=rng)
    if not r.passed:
        return f"llm_judge:{r.reason}"

    return None


# ---------------------------------------------------------------------------
# Per-shard filtering (shard-map model)
# ---------------------------------------------------------------------------
#
# The filter chain is CPU/subprocess-bound (code sandbox dominates) and every
# record is independent, so the unit of parallelism is a whole INPUT SHARD:
# each task filters one shard in input order, writes its surviving records to
# its own output shard (tmp + atomic rename), and returns only a small stats
# dict. Records never cross a process/node boundary. This one function backs the
# serial, single-node-pool, and Ray paths alike.


def _process_shard(
    shard_path: str,
    key: str,
    out_dir: str,
    s6,
    delimiters,
    seed: int,
) -> dict:
    """Filter one input shard; write survivors to ``out_dir/{key}.jsonl``.

    Returns the stats row for ``_shard_stats.jsonl``. The llm_judge sample RNG is
    seeded deterministically from ``(seed, key)`` so the sampled subset is stable
    per run and independent of task scheduling.
    """
    rng = random.Random(f"{seed}:{key}")
    out_tmp = Path(out_dir) / f"{key}.jsonl.tmp"
    decisions_dir = Path(out_dir) / "_decisions"
    decisions_dir.mkdir(parents=True, exist_ok=True)
    decisions_tmp = decisions_dir / f"{key}.jsonl.tmp"
    n_in = n_pass = n_judge_pending = 0
    rejection_counts: Counter = Counter()
    domain_pass: Counter = Counter()
    domain_fail: Counter = Counter()

    with out_tmp.open("wb") as out_f, decisions_tmp.open("wb") as decisions_f:
        for rec in iter_jsonl(shard_path):
            n_in += 1
            domain = rec.get("domain", "general")
            reason = _apply_filters(rec, s6, rng, delimiters=delimiters)
            decisions_f.write(orjson.dumps({"prompt_id": rec["prompt_id"], "domain": domain,
                "passed": reason is None, "rejection_reason": reason,
                "judge": rec.get("judge", {"status": "not_reached"})}) + b"\n")
            if reason:
                rejection_counts[reason.split(":")[0]] += 1
                domain_fail[domain] += 1
            else:
                out_f.write(orjson.dumps(rec) + b"\n")  # _parse_record enrichment persists
                n_pass += 1
                domain_pass[domain] += 1
                if rec.get("judge", {}).get("status") == "pending":
                    n_judge_pending += 1

    decisions_tmp.replace(decisions_dir / f"{key}.jsonl")
    out_tmp.replace(Path(out_dir) / f"{key}.jsonl")
    return {
        "shard": key, "input": n_in, "passed": n_pass,
        "rejection_counts": dict(rejection_counts),
        "domain_pass": dict(domain_pass), "domain_fail": dict(domain_fail),
        "judge_pending": n_judge_pending,
    }


def _load_shard_stats(stats_path: Path) -> tuple[set[str], dict]:
    """Load completed-shard stats for resume. Returns (done_keys, aggregate)."""
    agg = {
        "input": 0, "passed": 0, "judge_pending": 0,
        "rejection_counts": Counter(), "domain_pass": Counter(), "domain_fail": Counter(),
    }
    done: set[str] = set()
    if not stats_path.exists():
        return done, agg
    for row in iter_jsonl(stats_path):
        key = row.get("shard")
        if not key or key in done:
            continue
        done.add(key)
        agg["input"] += row.get("input", 0)
        agg["passed"] += row.get("passed", 0)
        agg["rejection_counts"].update(row.get("rejection_counts", {}))
        agg["domain_pass"].update(row.get("domain_pass", {}))
        agg["domain_fail"].update(row.get("domain_fail", {}))
        agg["judge_pending"] += row.get("judge_pending", 0)
    logger.info("Stage6: resuming — %d shard(s) already done", len(done))
    return done, agg


def _record_stats(stats: dict, stats_path: Path, agg: dict) -> None:
    """Append a completed shard's stats row and fold it into the aggregate."""
    with stats_path.open("ab") as sf:
        sf.write(orjson.dumps(stats) + b"\n")
    agg["input"] += stats["input"]
    agg["passed"] += stats["passed"]
    agg["rejection_counts"].update(stats["rejection_counts"])
    agg["domain_pass"].update(stats["domain_pass"])
    agg["domain_fail"].update(stats["domain_fail"])
    agg["judge_pending"] += stats.get("judge_pending", 0)
    n_in, n_pass = stats["input"], stats["passed"]
    logger.info(
        "Stage6: %s — %d in, %d passed (%.1f%%)",
        stats["shard"], n_in, n_pass, 100.0 * n_pass / n_in if n_in else 0.0,
    )


def _run_shards_ray(todo, s6, delimiters, seed, out_dir, stats_path, agg, cfg) -> None:
    """Fan the shard filter out across a Ray cluster.

    Workers write their own output shards to the shared filesystem and return
    only stats; the driver is the sole writer of the ledger. A failed shard is
    left unrecorded so a re-run reprocesses it.
    """
    import ray

    from sft_pipeline import ray_utils

    ray_utils.ensure_ray(cfg)
    remote = ray.remote(num_cpus=1)(_process_shard)
    future_to_key = {
        remote.remote(str(shard), key, out_dir, s6, delimiters, seed): key
        for key, shard in todo
    }
    failures = 0
    for _done, _total, key, result, err in ray_utils.as_completed(
        future_to_key, desc="Stage6 shard"
    ):
        if err is not None:
            logger.error("Stage6: shard %s failed; will retry on resume.", key)
            failures += 1
            continue
        _record_stats(result, stats_path, agg)
    if failures:
        raise RuntimeError(f"Stage 6 incomplete: {failures} shards failed; rerun to retry")


def _run_debug(cfg: PipelineConfig) -> None:
    """
    Debug mode: scan input, collect the first N rejected records, write them
    with their ``_rejection_reason`` field to a JSONL file, then exit.

    Does NOT write normal stage output and does NOT modify the checkpoint DB.
    """
    s5 = cfg.stage5_inference
    s6 = cfg.stage6_filter

    stage5_dir = Path(s5.output_dir)
    limit = s6.debug_rejection_limit
    debug_path = Path(s6.debug_rejection_path)
    debug_path.parent.mkdir(parents=True, exist_ok=True)

    rng = random.Random(cfg.global_.seed)

    logger.info(
        "Stage6 DEBUG MODE: scanning %s for the first %d rejected records → %s",
        stage5_dir, limit, debug_path,
    )

    if not s6.parse_responses and (s6.code.enabled or s6.llm_judge.enabled):
        logger.warning(
            "Stage6: parse_responses is off but code/llm_judge filters are enabled. "
            "They need 'reasoning'/'answer' fields; on raw Stage 5 'response' "
            "records those filters do not receive parsed content."
        )

    collected: list[dict] = []
    total_scanned = 0

    for record in iter_jsonl_dir(stage5_dir):
        total_scanned += 1
        reason = _apply_filters(record, s6, rng, delimiters=cfg.stage5_inference.delimiters)
        if reason is not None:
            entry = dict(record)  # shallow copy — don't mutate the original
            entry["_rejection_reason"] = reason
            collected.append(entry)
            logger.debug(
                "DEBUG rejected #%d  pid=%s  reason=%s",
                len(collected), record.get("prompt_id", "?"), reason,
            )
            if len(collected) >= limit:
                break

    # Write debug file
    with debug_path.open("wb") as fh:
        for entry in collected:
            fh.write(orjson.dumps(entry) + b"\n")

    logger.info(
        "Stage6 DEBUG: scanned %d records, collected %d rejections → %s",
        total_scanned, len(collected), debug_path,
    )


def run_stage6(cfg: PipelineConfig, cm: CheckpointManager) -> None:
    s5 = cfg.stage5_inference
    s6 = cfg.stage6_filter

    # ── Debug mode: collect sample rejections and quit without touching the DB ──
    if s6.debug_rejections:
        _run_debug(cfg)
        return

    stage5_dir = Path(s5.output_dir)
    out_dir = ensure_dir(s6.output_dir)

    cm.mark_stage_started(STAGE)

    if not s6.parse_responses and (s6.code.enabled or s6.llm_judge.enabled):
        logger.warning(
            "Stage6: parse_responses is off but code/llm_judge filters are enabled. "
            "They need 'reasoning'/'answer' fields; on raw Stage 5 'response' "
            "records those filters do not receive parsed content. "
            "Enable stage6_filter.parse_responses or disable these filters."
        )

    n_workers = s6.n_workers if s6.n_workers is not None else (os.cpu_count() or 1)
    n_workers = max(1, n_workers)

    input_shards = sorted(stage5_dir.glob("part-*.jsonl"))
    if not input_shards:
        raise FileNotFoundError(
            f"Stage6: no *.jsonl shards found in {stage5_dir}. Run Stage 5 first."
        )

    # Resume ledger lives in a subdir so it isn't globbed as stage output.
    stats_path = ensure_dir(out_dir / "_state") / "shard_stats.jsonl"
    done, agg = _load_shard_stats(stats_path)
    todo = [(shard.stem, shard) for shard in input_shards if shard.stem not in done]

    logger.info(
        "Stage6: starting — input=%s  output=%s  %d shard(s), %d to process  "
        "distributed=%s  n_workers=%d",
        stage5_dir, out_dir, len(input_shards), len(todo), s6.distributed, n_workers,
    )

    delimiters = cfg.stage5_inference.delimiters
    seed = cfg.global_.seed
    t0 = time.time()

    if s6.distributed and todo:
        _run_shards_ray(todo, s6, delimiters, seed, str(out_dir), stats_path, agg, cfg)
    elif n_workers <= 1 or len(todo) <= 1:
        for key, shard in todo:
            _record_stats(
                _process_shard(str(shard), key, str(out_dir), s6, delimiters, seed),
                stats_path, agg,
            )
    else:
        # Single-node parallel: one whole shard per task, bounded submission
        # window. No barrier — a slow shard occupies only its own worker.
        executor = ProcessPoolExecutor(max_workers=min(n_workers, len(todo)))
        try:
            shard_iter = iter(todo)
            pending = set()

            def _submit_next() -> bool:
                try:
                    key, shard = next(shard_iter)
                except StopIteration:
                    return False
                pending.add(executor.submit(
                    _process_shard, str(shard), key, str(out_dir), s6, delimiters, seed
                ))
                return True

            for _ in range(n_workers * 2):
                if not _submit_next():
                    break
            while pending:
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                for fut in finished:
                    _record_stats(fut.result(), stats_path, agg)
                    _submit_next()
        finally:
            executor.shutdown()

    _write_report(agg, s6)
    total_input = agg["input"]
    total_passed = agg["passed"]
    pass_rate = total_passed / max(total_input, 1)

    if agg["judge_pending"]:
        from sft_pipeline.handoff import HandoffPending

        raise HandoffPending(
            f"Stage 6: filtering done, but {agg['judge_pending']} sampled record(s) await an "
            "LLM-judge verdict (llm_judge.backend: handoff). Export them with "
            "`sft-pipeline run-stage stage6_filter --dump-requests PATH`, answer them "
            "externally, then apply the verdicts with `--import-responses PATH`."
        )

    elapsed = time.time() - t0
    rate = total_input / elapsed if elapsed > 0 else 0
    cm.mark_stage_complete(STAGE, output_count=total_passed)
    logger.info(
        "Stage6 complete: input=%d  passed=%d (%.1f%%)  elapsed=%.0fs  rate=%.0f/s",
        total_input, total_passed, 100.0 * pass_rate, elapsed, rate,
    )
    if agg["rejection_counts"]:
        logger.info(
            "Stage6 rejection breakdown: %s",
            ", ".join(f"{k}={v}" for k, v in sorted(agg["rejection_counts"].items())),
        )


def _write_report(agg: dict, s6) -> None:
    """Write the filter report from the aggregated shard stats."""
    total_input = agg["input"]
    total_passed = agg["passed"]
    report = {
        "total_input": total_input,
        "total_passed": total_passed,
        "pass_rate": round(total_passed / max(total_input, 1), 4),
        "rejection_counts": dict(agg["rejection_counts"]),
        "domain_pass_counts": dict(agg["domain_pass"]),
        "domain_fail_counts": dict(agg["domain_fail"]),
    }
    if agg.get("judge_pending"):
        report["judge_pending"] = agg["judge_pending"]
    report_path = Path(s6.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2))
    logger.info("Filter report written to %s", report_path)


# ---------------------------------------------------------------------------
# LLM-judge hand-off (llm_judge.backend: handoff)
# ---------------------------------------------------------------------------
#
# State lives next to the existing ledger:
#   _decisions/<shard>.jsonl     — source of truth for which records are still
#                                  pending (rewritten last when verdicts apply)
#   _state/judge_verdicts.jsonl  — append-only verdicts collected by imports
# Applying verdicts rewrites output shard, then decisions, then the stats
# ledger and report. Every step is keyed by prompt_id, so re-running after a
# crash finishes the job without double-counting.


def _judge_paths(out_dir: Path) -> tuple[Path, Path, Path]:
    return (out_dir / "_decisions", out_dir / "_state" / "judge_verdicts.jsonl",
            out_dir / "_state" / "shard_stats.jsonl")


def _require_filtering_done(cfg: PipelineConfig) -> Path:
    out_dir = Path(cfg.stage6_filter.output_dir)
    input_shards = sorted(Path(cfg.stage5_inference.output_dir).glob("part-*.jsonl"))
    _, _, stats_path = _judge_paths(out_dir)
    done = {row.get("shard") for row in iter_jsonl(stats_path)} if stats_path.exists() else set()
    missing = [s.stem for s in input_shards if s.stem not in done]
    if not input_shards or missing:
        raise RuntimeError(
            "Stage 6 judge hand-off needs the filter pass to finish first "
            f"({len(missing)} of {len(input_shards)} input shard(s) not filtered). "
            "Run `sft-pipeline run-stage stage6_filter` with llm_judge.backend: handoff."
        )
    return out_dir


def _pending_judge_ids(out_dir: Path) -> dict[str, str]:
    """prompt_id -> shard key for every record still awaiting a verdict."""
    decisions_dir, _, _ = _judge_paths(out_dir)
    pending: dict[str, str] = {}
    for f in sorted(decisions_dir.glob("*.jsonl")):
        for row in iter_jsonl(f):
            if (row.get("judge") or {}).get("status") == "pending":
                pending[row["prompt_id"]] = f.stem
    return pending


def _load_judge_verdicts(path: Path) -> dict[str, dict]:
    verdicts: dict[str, dict] = {}
    for row in iter_jsonl(path):
        verdicts.setdefault(row["prompt_id"], row)  # first final verdict wins
    return verdicts


def dump_judge_requests(cfg: PipelineConfig, cm: CheckpointManager, path: Path) -> int:
    """Export judge requests for sampled records that have no verdict yet."""
    from sft_pipeline.filters.llm_judge import judge_messages_for_record
    from sft_pipeline.handoff import write_requests

    s6 = cfg.stage6_filter
    out_dir = _require_filtering_done(cfg)
    _, verdicts_path, _ = _judge_paths(out_dir)
    verdicts = _load_judge_verdicts(verdicts_path)
    wanted = {pid: key for pid, key in _pending_judge_ids(out_dir).items() if pid not in verdicts}

    def _requests():
        for key in sorted(set(wanted.values())):
            for rec in iter_jsonl(out_dir / f"{key}.jsonl"):
                if rec["prompt_id"] in wanted:
                    yield {"prompt_id": rec["prompt_id"],
                           "messages": judge_messages_for_record(rec, s6.llm_judge)}

    n = write_requests(path, _requests())
    if n == 0:
        logger.info("Stage6: no judge requests pending")
    return n


def import_judge_responses(cfg: PipelineConfig, cm: CheckpointManager, path: Path) -> int:
    """Record judge verdicts from ``path``; apply them once none are missing.

    A response that fails, is truncated, or does not parse stays pending (and
    is exported again) when ``llm_judge.on_error`` is ``raise``. With
    ``on_error: pass`` it becomes an ``error`` verdict and the record is kept,
    matching the HTTP judge. Returns the number of new verdicts.
    """
    from sft_pipeline.filters.llm_judge import parse_judge_response
    from sft_pipeline.handoff import ImportStats, iter_responses

    s6 = cfg.stage6_filter
    out_dir = _require_filtering_done(cfg)
    cm.mark_stage_started(STAGE)
    _, verdicts_path, _ = _judge_paths(out_dir)
    verdicts = _load_judge_verdicts(verdicts_path)
    pending = _pending_judge_ids(out_dir)
    stats = ImportStats("Stage6 judge")
    new_rows: list[dict] = []

    for resp in iter_responses(path):
        pid = resp.prompt_id
        if pid is None:
            stats.unattributed += 1
            continue
        if pid in verdicts:
            stats.already_done += 1
            continue
        if pid not in pending:
            stats.unknown += 1
            continue
        error = resp.error
        scores = None
        if error is None and resp.finish_reason == "length":
            error = "truncated: increase the judge's max_tokens"
        if error is None:
            try:
                scores = parse_judge_response(resp.response or "")
            except Exception as exc:  # invalid JSON or schema
                error = f"invalid_verdict: {exc}"
        if scores is not None:
            row = {"prompt_id": pid, "status": "judged", "scores": scores}
        elif s6.llm_judge.on_error == "pass":
            row = {"prompt_id": pid, "status": "error", "error": error}
        else:
            stats.fail(error)
            continue
        verdicts[pid] = row
        new_rows.append(row)
        stats.imported += 1

    if new_rows:
        verdicts_path.parent.mkdir(parents=True, exist_ok=True)
        with verdicts_path.open("ab") as fh:
            for row in new_rows:
                fh.write(orjson.dumps(row) + b"\n")
            fh.flush()
            os.fsync(fh.fileno())

    still_pending = sum(1 for pid in pending if pid not in verdicts)
    stats.log(still_pending)
    if still_pending == 0:
        _apply_judge_verdicts(cfg, cm, out_dir, pending, verdicts)
    return stats.imported


def _apply_judge_verdicts(cfg, cm, out_dir: Path, pending: dict[str, str],
                          verdicts: dict[str, dict]) -> None:
    from sft_pipeline.filters.llm_judge import apply_judge_scores, judge_metadata

    s6 = cfg.stage6_filter
    decisions_dir, _, stats_path = _judge_paths(out_dir)
    meta = judge_metadata(s6.llm_judge)

    def _verdict(rec: dict) -> str | None:
        """Set rec['judge'] from its verdict; return the rejection reason or None."""
        v = verdicts[rec["prompt_id"]]
        if v["status"] == "judged":
            r = apply_judge_scores(rec, v["scores"], s6.llm_judge)
            return None if r.passed else f"llm_judge:{r.reason}"
        rec["judge"] = {**meta, "status": "error", "error": v.get("error")}
        return None

    for key in sorted(set(pending.values())):
        # 1. Output shard: drop rejected records, update the kept ones.
        out_path = out_dir / f"{key}.jsonl"
        tmp = out_path.with_suffix(".jsonl.tmp")
        with tmp.open("wb") as fh:
            for rec in iter_jsonl(out_path):
                if rec["prompt_id"] in pending and (rec.get("judge") or {}).get("status") == "pending":
                    if _verdict(rec) is not None:
                        continue
                fh.write(orjson.dumps(rec) + b"\n")
        tmp.replace(out_path)

        # 2. Decisions: the record of what is still pending, so rewritten last.
        dec_path = decisions_dir / f"{key}.jsonl"
        tmp = dec_path.with_suffix(".jsonl.tmp")
        with tmp.open("wb") as fh:
            for row in iter_jsonl(dec_path):
                if (row.get("judge") or {}).get("status") == "pending" and row["prompt_id"] in verdicts:
                    judged = {"prompt_id": row["prompt_id"]}
                    reason = _verdict(judged)
                    row["judge"] = judged["judge"]
                    row["passed"] = reason is None
                    row["rejection_reason"] = reason
                fh.write(orjson.dumps(row) + b"\n")
        tmp.replace(dec_path)

    # 3. Stats ledger: recompute every touched shard's row from its decisions.
    # Rows still counting pending judgments are included too, so a crash
    # after step 2 (decisions already final) is repaired on the next import.
    touched = set(pending.values())
    rows = []
    for row in iter_jsonl(stats_path):
        if row.get("shard") in touched or row.get("judge_pending"):
            row = _stats_from_decisions(row["shard"], decisions_dir / f"{row['shard']}.jsonl")
        rows.append(row)
    tmp = stats_path.with_suffix(".jsonl.tmp")
    with tmp.open("wb") as fh:
        for row in rows:
            fh.write(orjson.dumps(row) + b"\n")
    tmp.replace(stats_path)

    _, agg = _load_shard_stats(stats_path)
    _write_report(agg, s6)
    if agg["judge_pending"]:
        raise RuntimeError(f"Stage 6: {agg['judge_pending']} judge verdict(s) still pending after apply")
    cm.mark_stage_complete(STAGE, output_count=agg["passed"])
    logger.info("Stage6 complete: judge verdicts applied, %d records passed", agg["passed"])


def _stats_from_decisions(key: str, decisions_path: Path) -> dict:
    n_in = n_pass = n_pending = 0
    rejection_counts: Counter = Counter()
    domain_pass: Counter = Counter()
    domain_fail: Counter = Counter()
    for row in iter_jsonl(decisions_path):
        n_in += 1
        domain = row.get("domain", "general")
        if row["passed"]:
            n_pass += 1
            domain_pass[domain] += 1
            if (row.get("judge") or {}).get("status") == "pending":
                n_pending += 1
        else:
            rejection_counts[row["rejection_reason"].split(":")[0]] += 1
            domain_fail[domain] += 1
    return {
        "shard": key, "input": n_in, "passed": n_pass,
        "rejection_counts": dict(rejection_counts),
        "domain_pass": dict(domain_pass), "domain_fail": dict(domain_fail),
        "judge_pending": n_pending,
    }
