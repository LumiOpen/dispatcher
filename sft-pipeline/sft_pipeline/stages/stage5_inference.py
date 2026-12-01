"""
Stage 5 — Teacher Model Inference.

Reads sampled prompts (Stage 4), generates structured reasoning traces
using a teacher model (Qwen3.5-122B-A10B or similar), and writes responses
with `reasoning` and `answer` fields.

Two execution modes, selected by `stage5_inference.inference_mode`:

  openai_api   (recommended for cluster):
      Async HTTP calls to an already-running vLLM OpenAI-compatible server.
      No GPU required on the pipeline node — all compute is on the vLLM server.
      Semaphore-bounded concurrency; safe to interrupt and resume.
      Run the vLLM server first:  sbatch vllm/slurm_serve_array.sh

  vllm_offline (dev / single-node):
      Loads the model in-process via vLLM's LLM() class.
      Requires vLLM installed and a GPU.  Supports Ray multi-replica.

  handoff (large runs on an external batch system, e.g. dispatcher):
      `run-stage stage5_inference --dump-requests PATH` exports the pending
      prompts; answer them elsewhere; `--import-responses PATH` writes the
      answers as Stage 5 shards. Repeat until nothing is pending. See
      `sft_pipeline/handoff.py` for the file formats.

Checkpointing: every `checkpoint_every` responses are flushed to DuckDB and
the shard is closed.  Re-running the stage resumes from where it left off.
"""
from __future__ import annotations

import asyncio
import logging
import math
import time
from pathlib import Path

from sft_pipeline.checkpoint import CheckpointManager, ItemStatus, prompt_id
from sft_pipeline.config import PipelineConfig
from sft_pipeline.storage import ShardedJSONLWriter, ensure_dir, iter_jsonl

logger = logging.getLogger(__name__)

STAGE = "stage5_inference"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_stage5(cfg: PipelineConfig, cm: CheckpointManager) -> None:
    s4 = cfg.stage4_sample
    s5 = cfg.stage5_inference

    stage4_dir = Path(s4.output_dir)
    out_dir = Path(s5.output_dir)
    ensure_dir(out_dir)

    cm.mark_stage_started(STAGE)
    cm.preload_processed(STAGE)
    _recover_unmarked_outputs(cm, out_dir, s5.checkpoint_every)

    t0 = time.time()
    all_prompts = _load_stage4_prompts(stage4_dir)
    pending = _pending_prompts(all_prompts, cm)

    logger.info(
        "Stage5: %d total prompts, %d already processed, %d pending  [%.0fs]",
        len(all_prompts), len(all_prompts) - len(pending), len(pending),
        time.time() - t0,
    )

    if not pending:
        logger.info("Stage5: all prompts already processed — stage complete")
        cm.mark_stage_complete(STAGE, output_count=cm.processed_count(STAGE))
        return

    already_written = cm.processed_count(STAGE)

    mode = s5.inference_mode
    if mode == "handoff":
        from sft_pipeline.handoff import HandoffPending

        raise HandoffPending(
            f"Stage 5 (handoff): {len(pending)} prompt(s) have no response yet. Export them with "
            "`sft-pipeline run-stage stage5_inference --dump-requests PATH`, answer them "
            "externally, then load the answers with `--import-responses PATH`."
        )
    if mode == "openai_api":
        n_written = _run_openai_api(pending, cfg, cm, out_dir)
    elif s5.n_replicas > 1:
        n_written = _run_ray(pending, cfg, cm, out_dir, already_written)
    else:
        n_written = _run_single_node(pending, cfg, cm, out_dir)

    total_written = already_written + n_written
    cm.mark_stage_complete(STAGE, output_count=total_written)
    logger.info("Stage5 complete: %d responses written", total_written)


# ---------------------------------------------------------------------------
# Shared helpers (all modes)
# ---------------------------------------------------------------------------

def _recover_unmarked_outputs(cm: CheckpointManager, out_dir: Path, checkpoint_every: int) -> None:
    """Recover durable outputs from a crash between writing and checkpointing."""
    recovered = []
    for shard in sorted(out_dir.glob("part-*.jsonl")):
        for rec in iter_jsonl(shard):
            if rec.get("response") and not cm.is_processed(rec["prompt_id"], STAGE):
                recovered.append((rec["prompt_id"], ItemStatus.SUCCESS, str(shard)))
                if len(recovered) >= checkpoint_every:
                    cm.mark_processed_batch(recovered, STAGE)
                    recovered.clear()
    cm.mark_processed_batch(recovered, STAGE)


def _load_stage4_prompts(stage4_dir: Path) -> list[dict]:
    """Load Stage 4 prompts shard-by-shard with progress logs."""
    shards = sorted(stage4_dir.glob("part-*.jsonl"))
    if not shards:
        raise FileNotFoundError(f"No part-*.jsonl found in {stage4_dir}")

    logger.info("Stage5: loading %d shards from %s ...", len(shards), stage4_dir)
    t0 = time.time()
    all_prompts: list[dict] = []
    for i, shard in enumerate(shards):
        before = len(all_prompts)
        all_prompts.extend(iter_jsonl(shard))
        logger.info(
            "Stage5: loaded shard %d/%d  (%+d records, total %d)  [%.0fs]",
            i + 1, len(shards), len(all_prompts) - before, len(all_prompts),
            time.time() - t0,
        )
    return all_prompts


def _pending_prompts(all_prompts: list[dict], cm: CheckpointManager) -> list[dict]:
    """Prompts without a successful response, deduplicated by prompt_id."""
    pending_by_id = {
        p["prompt_id"]: p for p in all_prompts if not cm.is_processed(p["prompt_id"], STAGE)
    }
    return list(pending_by_id.values())


# ---------------------------------------------------------------------------
# File hand-off (inference_mode: handoff, or any mode via the CLI flags)
# ---------------------------------------------------------------------------

def dump_requests(cfg: PipelineConfig, cm: CheckpointManager, path: Path) -> int:
    """Write every prompt that still lacks a response to ``path``. Returns the count."""
    from sft_pipeline.handoff import write_requests
    from sft_pipeline.inference.prompt_formatter import build_chat_messages

    s5 = cfg.stage5_inference
    out_dir = ensure_dir(Path(s5.output_dir))
    cm.preload_processed(STAGE)
    _recover_unmarked_outputs(cm, out_dir, s5.checkpoint_every)
    pending = _pending_prompts(_load_stage4_prompts(Path(cfg.stage4_sample.output_dir)), cm)
    n = write_requests(path, (
        {"prompt_id": rec["prompt_id"], "messages": build_chat_messages(rec["prompt"])}
        for rec in pending
    ))
    if n == 0:
        logger.info("Stage5: nothing pending; no requests to export")
    return n


def import_responses(cfg: PipelineConfig, cm: CheckpointManager, path: Path,
                     skip_failed: bool = False) -> int:
    """Write externally generated responses as Stage 5 shards.

    Successful responses for pending prompts are written and checkpointed;
    failures are recorded as FAILED so the next dump includes them again.
    With ``skip_failed``, the failures in this file are instead recorded as
    SKIPPED: they get no response, are not exported again, and no longer
    block completion (for prompts that can never be answered, e.g. longer
    than the model's context). Completes the stage once no prompt is
    pending. Returns the number imported.
    """
    from sft_pipeline.handoff import ImportStats, iter_responses

    s5 = cfg.stage5_inference
    out_dir = ensure_dir(Path(s5.output_dir))
    cm.mark_stage_started(STAGE)
    cm.preload_processed(STAGE)
    _recover_unmarked_outputs(cm, out_dir, s5.checkpoint_every)

    prompts = {rec["prompt_id"]: rec for rec in _load_stage4_prompts(Path(cfg.stage4_sample.output_dir))}
    stats = ImportStats("Stage5")
    written: set[str] = set()
    failed: dict[str, str] = {}
    checkpoint_buffer: list[tuple[str, ItemStatus, str | None]] = []

    with ShardedJSONLWriter(out_dir, shard_size_mb=s5.shard_size_mb) as writer:
        for resp in iter_responses(path):
            pid = resp.prompt_id
            if pid is None:
                stats.unattributed += 1
                continue
            if pid not in prompts:
                stats.unknown += 1
                continue
            if pid in written or cm.is_processed(pid, STAGE):
                stats.already_done += 1
                continue
            text = resp.response or ""
            if not resp.ok or not (text.strip() or resp.reasoning):
                error = resp.error or "empty response"
                stats.fail(error)
                failed[pid] = error
                continue

            parsed_fields = {}
            if resp.reasoning:
                # Same convention as openai_api: keep a separately returned trace.
                parsed_fields = {"reasoning": resp.reasoning.strip(), "answer": text}
                if not text:
                    text = resp.reasoning
            writer.write({
                **prompts[pid],
                "response": text,
                "teacher_model": s5.model,
                **parsed_fields,
                "finish_reason": resp.finish_reason,
            })
            written.add(pid)
            failed.pop(pid, None)  # a later success for the same id wins
            stats.imported += 1
            checkpoint_buffer.append((pid, ItemStatus.SUCCESS, None))
            if len(checkpoint_buffer) >= s5.checkpoint_every:
                writer.flush()
                cm.mark_processed_batch(checkpoint_buffer, STAGE)
                checkpoint_buffer.clear()
        writer.flush()
        cm.mark_processed_batch(checkpoint_buffer, STAGE)

    status = ItemStatus.SKIPPED if skip_failed else ItemStatus.FAILED
    for pid, error in failed.items():
        cm.mark_processed(pid, STAGE, status, error_msg=error)
    if skip_failed:
        stats.skipped = len(failed)

    still_pending = sum(1 for pid in prompts if not cm.is_processed(pid, STAGE))
    stats.log(still_pending)
    if still_pending == 0:
        cm.mark_stage_complete(STAGE, output_count=cm.processed_count(STAGE))
        logger.info("Stage5 complete: no prompt pending (%d with a response)",
                    cm.processed_count(STAGE))
    return stats.imported


# ---------------------------------------------------------------------------
# OpenAI-compatible API mode (async)
# ---------------------------------------------------------------------------

def _run_openai_api(
    pending: list[dict],
    cfg: PipelineConfig,
    cm: CheckpointManager,
    out_dir: Path,
) -> int:
    """Dispatch async inference against an external vLLM /v1 server."""
    return asyncio.run(_run_openai_api_async(pending, cfg, cm, out_dir))


async def _infer_one(
    client,
    model: str,
    record: dict,
    semaphore: asyncio.Semaphore,
    generation_cfg,
    counter: list,  # [done, failed, start_time]
    total: int,
    extra_body: dict | None = None,
) -> dict:
    """
    Send one prompt to the OpenAI-compatible endpoint and store the raw response.

    Store message content in 'response'. If the server returns reasoning
    separately, also preserve 'reasoning' and 'answer'; otherwise Stage 6
    parses configured delimiters. Token and reasoning handling depends on
    the serving model and server configuration.
    """
    from sft_pipeline.inference.prompt_formatter import build_chat_messages

    pid = record["prompt_id"]
    messages = build_chat_messages(record["prompt"])
    response = ""
    error = None
    parsed_fields = {}
    finish_reason = None

    async with semaphore:
        try:
            completion = await client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=generation_cfg.max_tokens,
                temperature=generation_cfg.temperature,
                top_p=generation_cfg.top_p,
                n=generation_cfg.n_candidates,
                extra_body=extra_body or None,
            )
            candidates = [
                choice for choice in completion.choices
                if choice.finish_reason in ("stop", None) and (choice.message.content or "").strip()
            ]
            if not candidates:
                # A token limit is a model-quality outcome, not a transport
                # failure. Persist it for Stage 6 to reject explicitly.
                candidates = [
                    c for c in completion.choices if c.finish_reason in ("stop", "length", None)
                    and (c.message.content or getattr(c.message, "reasoning_content", None)
                         or getattr(c.message, "reasoning", None))
                ]
            if not candidates:
                raise ValueError("Teacher returned no non-empty candidate")
            choice = max(candidates, key=lambda c: len(c.message.content or ""))
            response = choice.message.content or ""
            finish_reason = choice.finish_reason
            # Reasoning-aware servers may return the trace separately from content.
            reasoning = getattr(choice.message, "reasoning_content", None)
            if not reasoning:
                reasoning = getattr(choice.message, "reasoning", None)
            if isinstance(reasoning, str) and reasoning.strip():
                parsed_fields = {"reasoning": reasoning.strip(), "answer": response}
                if not response:
                    response = reasoning
        except Exception as exc:
            logger.warning("Stage5: inference failed for %s: %s", pid, exc)
            counter[1] += 1
            error = str(exc)

    counter[0] += 1
    done = counter[0]
    if done % 1_000 == 0 or done == total:
        elapsed = time.time() - counter[2]
        rate = done / elapsed if elapsed > 0 else 0
        eta = (total - done) / rate if rate > 0 else float("inf")
        logger.info(
            "Stage5 (openai_api): %d / %d  (%.1f%%)  failures: %d"
            "  rate: %.1f/s  ETA: %.0fs",
            done, total, 100.0 * done / total, counter[1], rate, eta,
        )

    return {
        **record,
        "response": response,
        "teacher_model": model,
        **parsed_fields,
        "finish_reason": finish_reason,
        **({"_inference_error": error} if error is not None else {}),
    }


async def _run_openai_api_async(
    pending: list[dict],
    cfg: PipelineConfig,
    cm: CheckpointManager,
    out_dir: Path,
) -> int:
    """
    Drive all pending prompts through the OpenAI-compatible API.

    Keeps at most `concurrency` tasks active and writes completed results
    immediately. Flushes output before checkpointing to DuckDB every
    `checkpoint_every` records.
    """
    import httpx
    from openai import AsyncOpenAI

    s5 = cfg.stage5_inference
    total = len(pending)

    # ── httpx client ─────────────────────────────────────────────────────────
    # Size the connection pool to match concurrency so requests don't queue
    # inside httpx.  Raise keep-alive timeout to avoid idle connection drops
    # between bursts of checkpointing.
    http_client = httpx.AsyncClient(
        limits=httpx.Limits(
            max_connections=s5.concurrency + 64,
            max_keepalive_connections=s5.concurrency,
        ),
        timeout=httpx.Timeout(s5.request_timeout),
    )
    oai_client = AsyncOpenAI(
        base_url=s5.api_base,
        api_key=s5.api_key or "none",
        http_client=http_client,
        max_retries=s5.max_retries,
    )

    semaphore = asyncio.Semaphore(s5.concurrency)
    # counter: [done, failed, start_time]
    counter: list = [0, 0, time.time()]

    logger.info(
        "Stage5 (openai_api): %d prompts → %s  model=%s  concurrency=%d",
        total, s5.api_base, s5.model, s5.concurrency,
    )

    # Keep task creation bounded as well as HTTP concurrency.
    records = iter(pending)
    tasks = set()

    def submit_next():
        rec = next(records, None)
        if rec is not None:
            tasks.add(asyncio.create_task(_infer_one(
                oai_client, s5.model, rec, semaphore, s5.generation, counter, total,
                s5.extra_body,
            )))

    for _ in range(s5.concurrency):
        submit_next()

    # ── collect results as they complete, write + checkpoint ─────────────────
    total_written = 0
    checkpoint_buffer: list[tuple[str, ItemStatus, str | None]] = []

    try:
        with ShardedJSONLWriter(out_dir, shard_size_mb=s5.shard_size_mb) as writer:
            while tasks:
                done, tasks = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    result = task.result()
                    if "_inference_error" in result:
                        cm.mark_processed(result["prompt_id"], STAGE, ItemStatus.FAILED,
                                          error_msg=result["_inference_error"])
                    else:
                        writer.write(result)
                        total_written += 1
                        checkpoint_buffer.append((result["prompt_id"], ItemStatus.SUCCESS, None))
                    if len(checkpoint_buffer) >= s5.checkpoint_every:
                        writer.flush()
                        cm.mark_processed_batch(checkpoint_buffer, STAGE)
                        checkpoint_buffer.clear()
                    submit_next()

            if checkpoint_buffer:
                writer.flush()
                cm.mark_processed_batch(checkpoint_buffer, STAGE)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await oai_client.close()

    if counter[1]:
        raise RuntimeError(
            f"Stage 5 incomplete: {counter[1]} inference requests failed; "
            "successful outputs are checkpointed. Re-run to retry failed prompts."
        )

    elapsed = time.time() - counter[2]
    logger.info(
        "Stage5 (openai_api): done — %d written, %d failures, %.0fs total  (%.1f/s avg)",
        total_written, counter[1], elapsed, total_written / elapsed if elapsed else 0,
    )
    return total_written


# ---------------------------------------------------------------------------
# Single-node offline vLLM mode
# ---------------------------------------------------------------------------

def _run_single_node(
    pending: list[dict],
    cfg: PipelineConfig,
    cm: CheckpointManager,
    out_dir: Path,
) -> int:
    from sft_pipeline.inference.vllm_batch import run_inference_batch

    s5 = cfg.stage5_inference
    batch_size = s5.batch_size
    checkpoint_every = s5.checkpoint_every
    total_written = 0

    with ShardedJSONLWriter(out_dir, shard_size_mb=s5.shard_size_mb) as writer:
        checkpoint_buffer: list[tuple[str, ItemStatus, str | None]] = []

        for start in range(0, len(pending), batch_size):
            batch = pending[start : start + batch_size]
            logger.info(
                "Stage5 (vllm_offline): batch %d–%d / %d",
                start + 1, min(start + batch_size, len(pending)), len(pending),
            )

            for result in run_inference_batch(
                prompts=batch,
                model_name=s5.model,
                vllm_engine_cfg=s5.vllm_engine,
                generation_cfg=s5.generation,
                skip_special_tokens=s5.skip_special_tokens,
                device=cfg.global_.device,
            ):
                writer.write(result)
                total_written += 1
                shard = writer.written_shards[-1] if writer.written_shards else None
                checkpoint_buffer.append(
                    (result["prompt_id"], ItemStatus.SUCCESS, shard)
                )

            if len(checkpoint_buffer) >= checkpoint_every:
                writer.flush()
                cm.mark_processed_batch(checkpoint_buffer, STAGE)
                checkpoint_buffer.clear()
                logger.info("Stage5: checkpoint flushed at %d", total_written)

        if checkpoint_buffer:
            writer.flush()
            cm.mark_processed_batch(checkpoint_buffer, STAGE)

    return total_written


# ---------------------------------------------------------------------------
# Multi-replica Ray execution (vllm_offline)
# ---------------------------------------------------------------------------

def _run_ray(
    pending: list[dict],
    cfg: PipelineConfig,
    cm: CheckpointManager,
    out_dir: Path,
    already_written: int,
) -> int:
    try:
        import ray
    except ImportError:
        logger.error("Ray not installed. Install with: pip install ray[default]")
        logger.info("Falling back to single-node execution")
        return _run_single_node(pending, cfg, cm, out_dir)

    from sft_pipeline.inference.vllm_batch import build_ray_actor_class

    s5 = cfg.stage5_inference
    n_replicas = s5.n_replicas

    if not ray.is_initialized():
        ray.init(address="auto")
        logger.info("Connected to Ray cluster")

    ActorClass = build_ray_actor_class()
    if ActorClass is None:
        return _run_single_node(pending, cfg, cm, out_dir)

    actors = [
        ActorClass.remote(
            model_name=s5.model,
            vllm_engine_cfg=s5.vllm_engine,
            generation_cfg=s5.generation,
            skip_special_tokens=s5.skip_special_tokens,
            device=cfg.global_.device,
        )
        for _ in range(n_replicas)
    ]
    logger.info("Stage5: spawned %d Ray inference actors", n_replicas)

    shard_size = math.ceil(len(pending) / n_replicas)
    shards = [
        pending[i * shard_size : (i + 1) * shard_size]
        for i in range(n_replicas)
    ]

    batch_size = s5.batch_size
    checkpoint_every = s5.checkpoint_every
    total_written = 0

    def _actor_batches(actor, shard: list[dict]):
        futures = []
        for start in range(0, len(shard), batch_size):
            futures.append(actor.process_batch.remote(shard[start : start + batch_size]))
        results = []
        for fut in futures:
            results.extend(ray.get(fut))
        return results

    all_futures = [
        (_actor_batches, actors[i], shards[i])
        for i in range(len(actors))
        if shards[i]
    ]

    checkpoint_buffer: list[tuple[str, ItemStatus, str | None]] = []

    with ShardedJSONLWriter(out_dir, shard_size_mb=s5.shard_size_mb) as writer:
        for fn, actor, shard in all_futures:
            results = fn(actor, shard)
            for result in results:
                writer.write(result)
                total_written += 1
                shard_path = writer.written_shards[-1] if writer.written_shards else None
                checkpoint_buffer.append(
                    (result["prompt_id"], ItemStatus.SUCCESS, shard_path)
                )
                if len(checkpoint_buffer) >= checkpoint_every:
                    writer.flush()
                    cm.mark_processed_batch(checkpoint_buffer, STAGE)
                    checkpoint_buffer.clear()
                    logger.info(
                        "Stage5 (Ray): checkpoint at %d total",
                        already_written + total_written,
                    )

        if checkpoint_buffer:
            writer.flush()
            cm.mark_processed_batch(checkpoint_buffer, STAGE)

    return total_written
