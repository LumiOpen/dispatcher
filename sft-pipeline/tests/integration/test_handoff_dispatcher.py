"""End-to-end: Stage 5 dump -> dispatcher's real work queue/output writer -> import.

Uses dispatcher's DataTracker (the server's queue + ordered output writer) and
the TeacherTask from examples/backlog_inference/tasks, with a stubbed model
instead of vLLM. Skipped when dispatcher is not importable.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from sft_pipeline.checkpoint import CheckpointManager
from sft_pipeline.config import load_config
from sft_pipeline.stages.stage5_inference import dump_requests, import_responses
from sft_pipeline.storage import iter_jsonl_dir

pytest.importorskip("dispatcher.data_tracker")
from dispatcher.data_tracker import DataTracker  # noqa: E402
from dispatcher.taskmanager.backend.request import Response  # noqa: E402

_TASKS = Path(__file__).resolve().parents[3] / "examples/backlog_inference/tasks/sft_pipeline_tasks.py"
if not _TASKS.exists():
    pytest.skip("dispatcher example tasks not found", allow_module_level=True)
_spec = importlib.util.spec_from_file_location("sft_pipeline_tasks", _TASKS)
sft_tasks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sft_tasks)


def _cfg(tmp_path: Path, n: int):
    stage4 = tmp_path / "stage4"
    stage4.mkdir()
    with (stage4 / "part-000000.jsonl").open("w") as f:
        for i in range(n):
            f.write(json.dumps({"prompt_id": f"p{i}", "prompt": f"Q{i}?", "domain": "math"}) + "\n")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        'global: {run_id: r, base_path: "%s", checkpoint_db: "%s", device: cpu}\n'
        'stage4_sample: {output_dir: "%s"}\n'
        'stage5_inference: {inference_mode: handoff, model: teacher, output_dir: "%s"}\n'
        % (tmp_path.as_posix(), (tmp_path / "ckpt.duckdb").as_posix(), stage4.as_posix(),
           (tmp_path / "stage5").as_posix()))
    return load_config(cfg)


def _serve(requests: Path, output: Path, answer, drop=()):
    """Drain the queue like a worker would; items in ``drop`` are never answered."""
    dt = DataTracker(str(requests), str(output), str(output) + ".checkpoint",
                     work_timeout=0, max_retries=0)
    while not dt.all_work_complete():
        batch = dt.get_work_batch(4) or []  # None == RETRY (nothing ready yet)
        results = []
        for work_id, content in batch:
            task = sft_tasks.TeacherTask(json.loads(content))
            if task.is_done():  # failed before calling the model
                results.append((work_id, json.dumps(task.get_result()[0])))
                continue
            req = task.get_next_request()
            pid = task.data["prompt_id"]
            if pid in drop:
                continue  # worker died: the server will tombstone it on expiry
            text, err = answer(pid)
            content_ = None if err else {"choices": [{"index": 0, "finish_reason": "stop",
                                                      "message": {"role": "assistant", "content": text}}]}
            task.process_result(Response(req, content=content_, error=err))
            results.append((work_id, json.dumps(task.get_result()[0])))
        if results:
            dt.complete_work_batch(results)
    dt.infile.close()
    dt.outfile.close()


def test_dump_dispatch_import(tmp_path):
    cfg = _cfg(tmp_path, n=6)
    with CheckpointManager(cfg.global_.checkpoint_db) as cm:
        assert dump_requests(cfg, cm, tmp_path / "req1.jsonl") == 6
        _serve(tmp_path / "req1.jsonl", tmp_path / "out1.jsonl",
               answer=lambda pid: (None, RuntimeError("vllm down")) if pid == "p1"
               else (f"answer {pid}", None),
               drop={"p4"})
        lines = [json.loads(x) for x in (tmp_path / "out1.jsonl").read_text().splitlines()]
        assert len(lines) == 6  # one output line per request, in input order
        assert lines[4]["__ERROR__"]["error"] == "max_retries_exceeded"

        assert import_responses(cfg, cm, tmp_path / "out1.jsonl") == 4
        assert dump_requests(cfg, cm, tmp_path / "req2.jsonl") == 2  # p1 + p4

        _serve(tmp_path / "req2.jsonl", tmp_path / "out2.jsonl",
               answer=lambda pid: (f"answer {pid}", None))
        assert import_responses(cfg, cm, tmp_path / "out2.jsonl") == 2
        assert cm.is_stage_complete("stage5_inference")

    out = {r["prompt_id"]: r for r in iter_jsonl_dir(tmp_path / "stage5")}
    assert sorted(out) == [f"p{i}" for i in range(6)]
    assert out["p4"]["response"] == "answer p4" and out["p4"]["finish_reason"] == "stop"
    assert out["p4"]["domain"] == "math"
