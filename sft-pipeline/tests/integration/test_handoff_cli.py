"""CLI wiring for --dump-requests / --import-responses."""
from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from sft_pipeline.cli import app
from sft_pipeline.storage import iter_jsonl, iter_jsonl_dir

runner = CliRunner()


def _cfg(tmp_path: Path) -> Path:
    stage4 = tmp_path / "stage4"
    stage4.mkdir()
    (stage4 / "part-000000.jsonl").write_text(
        json.dumps({"prompt_id": "p0", "prompt": "Q?", "domain": "math"}) + "\n")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        'global: {run_id: r, base_path: "%s", checkpoint_db: "%s", device: cpu}\n'
        'stage4_sample: {output_dir: "%s"}\n'
        'stage5_inference: {inference_mode: handoff, output_dir: "%s"}\n'
        'stage6_filter: {output_dir: "%s", report_path: "%s"}\n'
        % (tmp_path.as_posix(), (tmp_path / "ckpt.duckdb").as_posix(), stage4.as_posix(),
           (tmp_path / "stage5").as_posix(), (tmp_path / "stage6").as_posix(),
           (tmp_path / "stage6" / "r.json").as_posix()))
    return cfg


def test_stage5_dump_and_import_via_cli(tmp_path):
    cfg = _cfg(tmp_path)
    req = tmp_path / "req.jsonl"
    r = runner.invoke(app, ["run-stage", "stage5_inference", "-c", str(cfg), "--dump-requests", str(req)])
    assert r.exit_code == 0, r.output
    (request,) = iter_jsonl(req)

    out = tmp_path / "out.jsonl"
    out.write_text(json.dumps({**request, "response": "answer"}) + "\n")
    r = runner.invoke(app, ["run-stage", "stage5_inference", "-c", str(cfg), "--import-responses", str(out)])
    assert r.exit_code == 0, r.output
    assert "is complete" in r.output
    (rec,) = iter_jsonl_dir(tmp_path / "stage5")
    assert rec["response"] == "answer"


def test_flag_validation(tmp_path):
    cfg = _cfg(tmp_path)
    r = runner.invoke(app, ["run-stage", "stage4_sample", "-c", str(cfg), "--dump-requests", "x.jsonl"])
    assert r.exit_code == 1 and "only valid for" in r.output
    r = runner.invoke(app, ["run-stage", "stage5_inference", "-c", str(cfg),
                            "--dump-requests", "a", "--import-responses", "b"])
    assert r.exit_code == 1 and "not both" in r.output
    r = runner.invoke(app, ["run-stage", "stage6_filter", "-c", str(cfg), "--dump-requests", "x.jsonl"])
    assert r.exit_code == 1 and "backend: handoff" in r.output
    r = runner.invoke(app, ["run-stage", "stage5_inference", "-c", str(cfg),
                            "--dump-requests", "x.jsonl", "--skip-failed"])
    assert r.exit_code == 1 and "--skip-failed is only valid" in r.output


def test_pending_handoff_is_a_message_not_a_traceback(tmp_path):
    cfg = _cfg(tmp_path)
    # `run` starts at Stage 1; leave only Stage 5 enabled.
    text = (cfg.read_text()
            .replace("stage4_sample: {", "stage4_sample: {enabled: false, ")
            .replace("stage6_filter: {", "stage6_filter: {enabled: false, "))
    cfg.write_text(text + "".join(f"{s}: {{enabled: false}}\n" for s in (
        "stage1_collect", "stage2_generate", "stage3_cluster", "export")))
    for argv in (["run-stage", "stage5_inference", "-c", str(cfg)], ["run", "-c", str(cfg)]):
        r = runner.invoke(app, argv)
        assert r.exit_code == 2, r.output
        assert "waiting for handed-off requests" in r.output and "--dump-requests" in r.output
        assert "Traceback" not in r.output and r.exception is None or isinstance(r.exception, SystemExit)

    from sft_pipeline.checkpoint import CheckpointManager
    from sft_pipeline.config import load_config
    with CheckpointManager(load_config(cfg).global_.checkpoint_db) as cm:
        statuses = {s["stage"]: s["status"] for s in cm.all_stage_statuses()}
    assert statuses.get("stage5_inference") != "failed"
