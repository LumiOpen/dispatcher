"""Stage 5 file hand-off: dump pending prompts, import dispatcher-style answers, repeat."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from sft_pipeline.checkpoint import CheckpointManager
from sft_pipeline.config import load_config
from sft_pipeline.stages.stage5_inference import dump_requests, import_responses, run_stage5
from sft_pipeline.storage import iter_jsonl, iter_jsonl_dir

STAGE = "stage5_inference"


def _setup(tmp_path: Path, n: int = 5):
    stage4 = tmp_path / "stage4"
    stage4.mkdir()
    with (stage4 / "part-000000.jsonl").open("w") as f:
        for i in range(n):
            f.write(json.dumps({"prompt_id": f"p{i}", "prompt": f"Question {i}?",
                                "domain": "math", "difficulty": "easy", "source": "t"}) + "\n")
    cfg_yaml = tmp_path / "cfg.yaml"
    cfg_yaml.write_text(
        'global: {run_id: r, base_path: "%s", checkpoint_db: "%s", device: cpu}\n'
        'stage4_sample: {output_dir: "%s"}\n'
        'stage5_inference: {inference_mode: handoff, model: teacher-x, '
        'checkpoint_every: 2, output_dir: "%s"}\n'
        % (tmp_path.as_posix(), (tmp_path / "ckpt.duckdb").as_posix(),
           stage4.as_posix(), (tmp_path / "stage5").as_posix())
    )
    return load_config(cfg_yaml)


def _answer(req: dict, text: str) -> dict:
    """Dispatcher InferenceTask output: request echoed + response + metadata."""
    return {**req, "response": text,
            "output_messages": req["messages"] + [{"role": "assistant", "content": text}],
            "task_metadata": {"success": True}}


def _write(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_dump_import_rounds_until_complete(tmp_path):
    cfg = _setup(tmp_path)
    with CheckpointManager(cfg.global_.checkpoint_db) as cm:
        with pytest.raises(RuntimeError, match="--dump-requests"):
            run_stage5(cfg, cm)

        n = dump_requests(cfg, cm, tmp_path / "req1.jsonl")
        reqs = list(iter_jsonl(tmp_path / "req1.jsonl"))
        assert n == 5 and reqs[0] == {
            "prompt_id": "p0", "messages": [{"role": "user", "content": "Question 0?"}]}

        # Round 1: three answers, one TaskFailed, one server tombstone, plus noise.
        _write(tmp_path / "out1.jsonl", [
            _answer(reqs[0], "<think>t0</think>a0"),
            _answer(reqs[1], "a1"),
            {"__ERROR__": {"error": "response_generation_error", "message": "x",
                           "task_data": reqs[2]}},
            {"__ERROR__": {"error": "max_retries_exceeded",
                           "original_content": json.dumps(reqs[3])}},
            _answer(reqs[4], "a4"),
            _answer(reqs[1], "a1-duplicate"),
            _answer({"prompt_id": "not-in-stage4", "messages": []}, "zzz"),
        ])
        assert import_responses(cfg, cm, tmp_path / "out1.jsonl") == 3
        assert not cm.is_stage_complete(STAGE)

        # Only the two failures are exported again.
        assert dump_requests(cfg, cm, tmp_path / "req2.jsonl") == 2
        reqs2 = list(iter_jsonl(tmp_path / "req2.jsonl"))
        assert {r["prompt_id"] for r in reqs2} == {"p2", "p3"}

        _write(tmp_path / "out2.jsonl", [_answer(r, f"retry-{r['prompt_id']}") for r in reqs2])
        assert import_responses(cfg, cm, tmp_path / "out2.jsonl") == 2
        assert cm.is_stage_complete(STAGE)

        # Re-importing is a no-op; the normal run now finds nothing pending.
        assert import_responses(cfg, cm, tmp_path / "out2.jsonl") == 0
        assert dump_requests(cfg, cm, tmp_path / "req3.jsonl") == 0
        run_stage5(cfg, cm)

    out = list(iter_jsonl_dir(Path(cfg.stage5_inference.output_dir)))
    by_id = {r["prompt_id"]: r for r in out}
    assert len(out) == 5 == len(by_id)  # no duplicates
    assert by_id["p1"]["response"] == "a1"  # first answer wins over the duplicate
    assert by_id["p2"]["response"] == "retry-p2"
    rec = by_id["p0"]
    assert rec["domain"] == "math" and rec["difficulty"] == "easy" and rec["source"] == "t"
    assert rec["teacher_model"] == "teacher-x"
    assert "output_messages" not in rec and "task_metadata" not in rec


def test_separate_reasoning_field_is_kept(tmp_path):
    cfg = _setup(tmp_path, n=1)
    with CheckpointManager(cfg.global_.checkpoint_db) as cm:
        _write(tmp_path / "out.jsonl", [{"prompt_id": "p0", "response": "final",
                                         "reasoning_content": "trace", "finish_reason": "stop"}])
        assert import_responses(cfg, cm, tmp_path / "out.jsonl") == 1
    (rec,) = iter_jsonl_dir(Path(cfg.stage5_inference.output_dir))
    assert rec["reasoning"] == "trace" and rec["answer"] == "final"
    assert rec["finish_reason"] == "stop"


def test_empty_response_stays_pending(tmp_path):
    cfg = _setup(tmp_path, n=1)
    with CheckpointManager(cfg.global_.checkpoint_db) as cm:
        _write(tmp_path / "out.jsonl", [{"prompt_id": "p0", "response": "  "}])
        assert import_responses(cfg, cm, tmp_path / "out.jsonl") == 0
        assert dump_requests(cfg, cm, tmp_path / "req.jsonl") == 1


def test_skip_failed_lets_the_stage_complete(tmp_path):
    cfg = _setup(tmp_path, n=3)
    with CheckpointManager(cfg.global_.checkpoint_db) as cm:
        dump_requests(cfg, cm, tmp_path / "req.jsonl")
        reqs = list(iter_jsonl(tmp_path / "req.jsonl"))
        _write(tmp_path / "out.jsonl", [
            _answer(reqs[0], "a0"),
            {"__ERROR__": {"error": "response_generation_error",
                           "message": "maximum context length", "task_data": reqs[1]}},
            _answer(reqs[2], "a2"),
        ])
        assert import_responses(cfg, cm, tmp_path / "out.jsonl", skip_failed=True) == 2
        assert cm.is_stage_complete(STAGE)
        assert cm.processed_count(STAGE) == 2  # skipped items are not counted as output
        assert dump_requests(cfg, cm, tmp_path / "req2.jsonl") == 0
        run_stage5(cfg, cm)  # nothing pending
    assert {r["prompt_id"] for r in iter_jsonl_dir(Path(cfg.stage5_inference.output_dir))} == {"p0", "p2"}
