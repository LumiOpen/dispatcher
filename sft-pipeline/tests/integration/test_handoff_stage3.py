"""Stage 3 annotation hand-off (--dump-annotations / --import-annotations)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from sft_pipeline.checkpoint import CheckpointManager
from sft_pipeline.config import load_config
from sft_pipeline.handoff import HandoffPending
from sft_pipeline.stages.stage3_cluster import _CLUSTERED_MARKER, run_stage3
from sft_pipeline.storage import iter_jsonl, iter_jsonl_dir


def _setup(tmp_path: Path, n: int = 4, extra: str = ""):
    stage1, stage3 = tmp_path / "stage1", tmp_path / "stage3"
    stage1.mkdir()
    stage3.mkdir()
    with (stage1 / "part-000000.jsonl").open("w") as f1, \
            (stage3 / "part-000000.jsonl").open("w") as f3:
        for i in range(n):
            rec = {"prompt_id": f"p{i}", "prompt": f"Prompt {i}", "domain": "general"}
            f1.write(json.dumps(rec) + "\n")
            # Existing clustering output (heuristic labels) that the import enriches.
            f3.write(json.dumps({**rec, "difficulty": "medium", "cluster_id": i,
                                 "centroid_sim": 0.9}) + "\n")
    cfg_yaml = tmp_path / "cfg.yaml"
    cfg_yaml.write_text(
        'global: {run_id: r, base_path: "%s", checkpoint_db: "%s", device: cpu}\n'
        'stage1_collect: {output_dir: "%s"}\n'
        'stage2_generate: {enabled: false, output_dir: "%s"}\n'
        'stage3_cluster: {annotation_enabled: false, %s output_dir: "%s", '
        'embeddings_dir: "%s", faiss_index_path: "%s"}\n'
        % (tmp_path.as_posix(), (tmp_path / "ckpt.duckdb").as_posix(), stage1.as_posix(),
           (tmp_path / "stage2").as_posix(), extra, stage3.as_posix(),
           (stage3 / "emb").as_posix(), (stage3 / "faiss.index").as_posix())
    )
    return load_config(cfg_yaml)


def _ann(domain: str) -> str:
    return json.dumps({"domain": domain, "topics": ["t"], "difficulty": "hard",
                       "language": "en", "summary": "s"})


def _answer(req: dict, text: str) -> dict:
    return {**req, "response": text, "task_metadata": {"success": True}}


def _write(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_annotation_rounds_accumulate(tmp_path):
    cfg = _setup(tmp_path)
    out_dir = Path(cfg.stage3_cluster.output_dir)
    with CheckpointManager(cfg.global_.checkpoint_db) as cm:
        run_stage3(cfg, cm, dump_annotations_path=tmp_path / "req1.jsonl")
        reqs = {r["prompt_id"]: r for r in iter_jsonl(tmp_path / "req1.jsonl")}
        assert set(reqs) == {"p0", "p1", "p2", "p3"}
        assert reqs["p0"]["messages"][0]["role"] == "system"

        # Round 1: two answers, a TaskFailed line and a server tombstone.
        _write(tmp_path / "out1.jsonl", [
            _answer(reqs["p0"], "<think>x</think>" + _ann("math")),
            _answer(reqs["p1"], _ann("code")),
            {"__ERROR__": {"error": "response_generation_error", "task_data": reqs["p2"]}},
            {"__ERROR__": {"error": "max_retries_exceeded",
                           "original_content": json.dumps(reqs["p3"])}},
        ])
        run_stage3(cfg, cm, import_annotations_path=tmp_path / "out1.jsonl")
        by_id = {r["prompt_id"]: r for r in iter_jsonl_dir(out_dir)}
        assert by_id["p0"]["domain"] == "math" and by_id["p0"]["difficulty"] == "hard"
        assert by_id["p2"]["domain"] == "general" and by_id["p2"]["difficulty"] == "medium"
        assert by_id["p2"]["cluster_id"] == 2

        # Round 2 exports only the two failures; importing them keeps round 1.
        run_stage3(cfg, cm, dump_annotations_path=tmp_path / "req2.jsonl")
        reqs2 = list(iter_jsonl(tmp_path / "req2.jsonl"))
        assert {r["prompt_id"] for r in reqs2} == {"p2", "p3"}
        _write(tmp_path / "out2.jsonl", [_answer(r, _ann("science")) for r in reqs2])
        run_stage3(cfg, cm, import_annotations_path=tmp_path / "out2.jsonl")

    by_id = {r["prompt_id"]: r for r in iter_jsonl_dir(out_dir)}
    assert len(by_id) == 4
    assert {k: v["domain"] for k, v in by_id.items()} == {
        "p0": "math", "p1": "code", "p2": "science", "p3": "science"}
    assert all(v["topics"] == ["t"] for v in by_id.values())


def test_handoff_backend_pauses_until_all_prompts_are_annotated(tmp_path):
    # annotation_enabled: true must not trigger HTTP calls in handoff mode.
    cfg = _setup(tmp_path, n=3,
                 extra="annotation_backend: handoff, annotation_enabled: true,")
    out_dir = Path(cfg.stage3_cluster.output_dir)
    (out_dir / _CLUSTERED_MARKER).touch()  # clustering already ran
    with CheckpointManager(cfg.global_.checkpoint_db) as cm:
        with pytest.raises(HandoffPending, match="3 of 3"):
            run_stage3(cfg, cm)

        run_stage3(cfg, cm, dump_annotations_path=tmp_path / "req1.jsonl")
        reqs = list(iter_jsonl(tmp_path / "req1.jsonl"))
        _write(tmp_path / "out1.jsonl", [_answer(reqs[0], _ann("math")),
                                         _answer(reqs[1], _ann("code"))])
        run_stage3(cfg, cm, import_annotations_path=tmp_path / "out1.jsonl")
        assert not cm.is_stage_complete("stage3_cluster")
        with pytest.raises(HandoffPending, match="1 of 3"):
            run_stage3(cfg, cm)  # no re-clustering, still waiting

        run_stage3(cfg, cm, dump_annotations_path=tmp_path / "req2.jsonl")
        (last,) = iter_jsonl(tmp_path / "req2.jsonl")
        _write(tmp_path / "out2.jsonl", [_answer(last, _ann("science"))])
        run_stage3(cfg, cm, import_annotations_path=tmp_path / "out2.jsonl")
        assert cm.is_stage_complete("stage3_cluster")

    assert sorted(r["domain"] for r in iter_jsonl_dir(out_dir)) == ["code", "math", "science"]
