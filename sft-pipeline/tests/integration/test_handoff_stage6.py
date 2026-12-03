"""Stage 6 LLM-judge file hand-off (llm_judge.backend: handoff)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from sft_pipeline.checkpoint import CheckpointManager
from sft_pipeline.config import load_config
from sft_pipeline.stages import stage6_filter
from sft_pipeline.stages.stage6_filter import (
    dump_judge_requests,
    import_judge_responses,
    run_stage6,
)
from sft_pipeline.storage import iter_jsonl, iter_jsonl_dir

STAGE = "stage6_filter"
_REASONING = (
    "Let me reason about this carefully and in enough detail to clear the "
    "structural length floor. I identify the quantities, apply the relevant "
    "rule step by step, check the intermediate results, and then conclude."
)


def _scores(verdict: str = "correct", overall: int = 8) -> dict:
    return {"reason": "checked", "reference_reason": "", "verdict": verdict,
            "prompt_status": "clear", "reference_status": "not_provided",
            "accuracy": overall, "reasoning": overall, "format": overall, "overall": overall}


def _setup(tmp_path: Path, backend: str = "handoff", sample_rate: float = 1.0,
           on_error: str = "raise", shards: int = 2, per_shard: int = 3):
    stage5 = tmp_path / "stage5"
    stage5.mkdir()
    for s in range(shards):
        with (stage5 / f"part-{s:06d}.jsonl").open("w") as f:
            for i in range(per_shard):
                pid = f"s{s}-r{i}"
                f.write(json.dumps({
                    "prompt_id": pid, "prompt": f"Q {pid}", "domain": "general",
                    "response": f"<think>\n{_REASONING}\n</think>\n<answer>\nThe answer is {i}.\n</answer>",
                }) + "\n")
            # One structural reject per shard: never reaches the judge.
            f.write(json.dumps({"prompt_id": f"s{s}-bad", "prompt": "Q", "domain": "general",
                                "response": "<think>\ntiny\n</think>\n<answer>\nNo.\n</answer>"}) + "\n")
    cfg_yaml = tmp_path / "cfg.yaml"
    cfg_yaml.write_text(
        'global: {run_id: r, seed: 7, base_path: "%s", checkpoint_db: "%s", device: cpu}\n'
        'stage5_inference: {output_dir: "%s"}\n'
        "stage6_filter:\n"
        "  n_workers: 1\n"
        '  output_dir: "%s"\n'
        '  report_path: "%s"\n'
        "  llm_judge: {enabled: true, backend: %s, sample_rate: %s, on_error: %s, model: judge-x}\n"
        % (tmp_path.as_posix(), (tmp_path / "ckpt.duckdb").as_posix(), stage5.as_posix(),
           (tmp_path / "stage6").as_posix(), (tmp_path / "stage6" / "report.json").as_posix(),
           backend, sample_rate, on_error)
    )
    return load_config(cfg_yaml)


def _answer(req: dict, scores: dict | str) -> dict:
    text = scores if isinstance(scores, str) else "<think>hmm</think>" + json.dumps(scores)
    return {**req, "response": text, "task_metadata": {"success": True}}


def _write(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_judge_handoff_round_trip(tmp_path):
    cfg = _setup(tmp_path)
    out_dir = Path(cfg.stage6_filter.output_dir)
    with CheckpointManager(cfg.global_.checkpoint_db) as cm:
        with pytest.raises(RuntimeError, match="await an LLM-judge verdict"):
            run_stage6(cfg, cm)
        assert not cm.is_stage_complete(STAGE)
        assert json.loads(Path(cfg.stage6_filter.report_path).read_text())["judge_pending"] == 6

        assert dump_judge_requests(cfg, cm, tmp_path / "req1.jsonl") == 6
        reqs = {r["prompt_id"]: r for r in iter_jsonl(tmp_path / "req1.jsonl")}
        assert set(reqs) == {f"s{s}-r{i}" for s in range(2) for i in range(3)}
        system, user = reqs["s0-r0"]["messages"]
        assert system["role"] == "system" and "evaluator" in system["content"]
        assert json.loads(user["content"])["candidate"]["answer"] == "The answer is 0."

        # Round 1: 3 pass, 1 rejected, 1 unparseable, 1 TaskFailed.
        _write(tmp_path / "out1.jsonl", [
            _answer(reqs["s0-r0"], _scores()),
            _answer(reqs["s0-r1"], _scores()),
            _answer(reqs["s1-r0"], _scores()),
            _answer(reqs["s0-r2"], _scores(verdict="incorrect", overall=3)),
            _answer(reqs["s1-r1"], "not json at all"),
            {"__ERROR__": {"error": "response_generation_error", "task_data": reqs["s1-r2"]}},
        ])
        assert import_judge_responses(cfg, cm, tmp_path / "out1.jsonl") == 4
        assert not cm.is_stage_complete(STAGE)

        # Only the two failures are exported again (on_error: raise keeps them pending).
        assert dump_judge_requests(cfg, cm, tmp_path / "req2.jsonl") == 2
        reqs2 = list(iter_jsonl(tmp_path / "req2.jsonl"))
        assert {r["prompt_id"] for r in reqs2} == {"s1-r1", "s1-r2"}
        _write(tmp_path / "out2.jsonl", [_answer(r, _scores()) for r in reqs2])
        assert import_judge_responses(cfg, cm, tmp_path / "out2.jsonl") == 2
        assert cm.is_stage_complete(STAGE)

        # Idempotent afterwards; a plain re-run completes without new work.
        assert import_judge_responses(cfg, cm, tmp_path / "out2.jsonl") == 0
        run_stage6(cfg, cm)

    survivors = {r["prompt_id"]: r for r in iter_jsonl_dir(out_dir)}
    assert set(survivors) == {"s0-r0", "s0-r1", "s1-r0", "s1-r1", "s1-r2"}
    assert all(r["judge"]["status"] == "judged" for r in survivors.values())
    assert survivors["s0-r0"]["judge"]["model"] == "judge-x"

    decisions = {r["prompt_id"]: r for f in sorted((out_dir / "_decisions").glob("*.jsonl"))
                 for r in iter_jsonl(f)}
    assert decisions["s0-r2"]["passed"] is False
    assert decisions["s0-r2"]["rejection_reason"] == "llm_judge:judge_incorrect"
    assert not any(d["judge"].get("status") == "pending" for d in decisions.values())

    report = json.loads(Path(cfg.stage6_filter.report_path).read_text())
    assert report["total_input"] == 8 and report["total_passed"] == 5
    assert report["rejection_counts"] == {"structural": 2, "llm_judge": 1}
    assert report["domain_fail_counts"] == {"general": 3}
    assert "judge_pending" not in report


def test_on_error_pass_keeps_record(tmp_path):
    cfg = _setup(tmp_path, on_error="pass", shards=1, per_shard=1)
    with CheckpointManager(cfg.global_.checkpoint_db) as cm:
        with pytest.raises(RuntimeError):
            run_stage6(cfg, cm)
        (req,) = iter_jsonl(tmp_path / "req.jsonl") if dump_judge_requests(
            cfg, cm, tmp_path / "req.jsonl") else []
        _write(tmp_path / "out.jsonl", [{"__ERROR__": {"error": "max_retries_exceeded",
                                                       "original_content": json.dumps(req)}}])
        assert import_judge_responses(cfg, cm, tmp_path / "out.jsonl") == 1
        assert cm.is_stage_complete(STAGE)
    (rec,) = iter_jsonl_dir(Path(cfg.stage6_filter.output_dir))
    assert rec["judge"]["status"] == "error"


def test_crash_before_stats_update_is_recoverable(tmp_path, monkeypatch):
    cfg = _setup(tmp_path, shards=1, per_shard=2)
    with CheckpointManager(cfg.global_.checkpoint_db) as cm:
        with pytest.raises(RuntimeError):
            run_stage6(cfg, cm)
        dump_judge_requests(cfg, cm, tmp_path / "req.jsonl")
        reqs = list(iter_jsonl(tmp_path / "req.jsonl"))
        _write(tmp_path / "out.jsonl", [
            _answer(reqs[0], _scores()), _answer(reqs[1], _scores(verdict="incorrect", overall=2))])

        # Fail after the output shard and decisions are rewritten, before the
        # stats ledger and report are updated.
        real = stage6_filter._stats_from_decisions
        monkeypatch.setattr(stage6_filter, "_stats_from_decisions",
                            lambda *a: (_ for _ in ()).throw(OSError("crash")))
        with pytest.raises(OSError):
            import_judge_responses(cfg, cm, tmp_path / "out.jsonl")
        monkeypatch.setattr(stage6_filter, "_stats_from_decisions", real)

        # Verdicts were saved; an empty import finishes applying them.
        _write(tmp_path / "empty.jsonl", [])
        assert import_judge_responses(cfg, cm, tmp_path / "empty.jsonl") == 0
        assert cm.is_stage_complete(STAGE)
    report = json.loads(Path(cfg.stage6_filter.report_path).read_text())
    assert report["total_passed"] == 1 and report["rejection_counts"]["llm_judge"] == 1


def test_handoff_samples_the_same_records_as_http(tmp_path, monkeypatch):
    """The sampled subset must not depend on the judge backend."""
    monkeypatch.setattr("sft_pipeline.filters.llm_judge._call_judge", lambda **kw: _scores())

    def sampled(backend: str) -> set[str]:
        root = tmp_path / backend
        root.mkdir()
        cfg = _setup(root, backend=backend, sample_rate=0.5, shards=3, per_shard=8)
        with CheckpointManager(cfg.global_.checkpoint_db) as cm:
            try:
                run_stage6(cfg, cm)
            except RuntimeError:
                assert backend == "handoff"
        status = "pending" if backend == "handoff" else "judged"
        return {r["prompt_id"] for r in iter_jsonl_dir(Path(cfg.stage6_filter.output_dir))
                if r["judge"]["status"] == status}

    http, handoff = sampled("http"), sampled("handoff")
    assert http == handoff and 0 < len(http) < 24


def test_crash_between_output_and_decisions_rewrite_is_recoverable(tmp_path, monkeypatch):
    cfg = _setup(tmp_path, shards=1, per_shard=2)
    with CheckpointManager(cfg.global_.checkpoint_db) as cm:
        with pytest.raises(RuntimeError):
            run_stage6(cfg, cm)
        dump_judge_requests(cfg, cm, tmp_path / "req.jsonl")
        reqs = list(iter_jsonl(tmp_path / "req.jsonl"))
        _write(tmp_path / "out.jsonl", [
            _answer(reqs[0], _scores()), _answer(reqs[1], _scores(verdict="incorrect", overall=2))])

        real_replace = Path.replace

        def failing_replace(self, target):
            if Path(target).parent.name == "_decisions":
                raise OSError("crash")
            return real_replace(self, target)

        monkeypatch.setattr(Path, "replace", failing_replace)
        with pytest.raises(OSError):
            import_judge_responses(cfg, cm, tmp_path / "out.jsonl")
        monkeypatch.setattr(Path, "replace", real_replace)

        _write(tmp_path / "empty.jsonl", [])
        import_judge_responses(cfg, cm, tmp_path / "empty.jsonl")
        assert cm.is_stage_complete(STAGE)
    survivors = list(iter_jsonl_dir(Path(cfg.stage6_filter.output_dir)))
    assert [r["prompt_id"] for r in survivors] == [reqs[0]["prompt_id"]]
    report = json.loads(Path(cfg.stage6_filter.report_path).read_text())
    assert report["total_passed"] == 1 and report["rejection_counts"]["llm_judge"] == 1
