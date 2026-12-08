"""File hand-off reader/writer (sft_pipeline/handoff.py)."""
from __future__ import annotations

import json

import pytest

from sft_pipeline.handoff import iter_responses, parse_response_line, write_requests

MSGS = [{"role": "user", "content": "hi"}]


def _inference_task_result(pid: str, text: str) -> dict:
    """What dispatcher's InferenceTask writes: the request echoed back plus the answer."""
    return {
        "prompt_id": pid, "messages": MSGS, "response": text,
        "output_messages": MSGS + [{"role": "assistant", "content": text}],
        "task_metadata": {"success": True, "retry_count": 0, "max_retries": 3},
    }


def test_inference_task_result_is_ok():
    r = parse_response_line(_inference_task_result("p1", "answer"))
    assert r.ok and r.prompt_id == "p1" and r.response == "answer" and r.error is None


def test_task_failed_line_recovers_prompt_id():
    r = parse_response_line({"__ERROR__": {
        "error": "response_generation_error", "message": "boom",
        "task_data": {"prompt_id": "p2", "messages": MSGS}}})
    assert not r.ok and r.prompt_id == "p2" and "response_generation_error" in r.error


def test_server_tombstone_recovers_prompt_id():
    r = parse_response_line({"__ERROR__": {
        "error": "max_retries_exceeded", "work_id": 7,
        "original_content": json.dumps({"prompt_id": "p3", "messages": MSGS})}})
    assert not r.ok and r.prompt_id == "p3" and r.error.startswith("max_retries_exceeded")


def test_success_false_metadata_is_failure():
    r = parse_response_line({"prompt_id": "p4", "response": "",
                             "task_metadata": {"success": False, "error_type": "bad"}})
    assert not r.ok and r.prompt_id == "p4" and r.error == "bad"


def test_unattributed_error_line():
    r = parse_response_line({"error": "Failed to parse JSON: ..."})
    assert not r.ok and r.prompt_id is None


def test_missing_and_null_response_are_failures():
    assert parse_response_line({"prompt_id": "p"}).error == "missing 'response' field"
    assert parse_response_line({"prompt_id": "p", "response": None}).error == "null response"


def test_parsed_json_response_kept_as_text():
    r = parse_response_line({"prompt_id": "p", "response": {"domain": "math"}})
    assert r.ok and json.loads(r.response) == {"domain": "math"}


def test_reasoning_and_finish_reason_passed_through():
    r = parse_response_line({"prompt_id": "p", "response": "a", "finish_reason": "length",
                             "reasoning_content": "trace"})
    assert r.finish_reason == "length" and r.reasoning == "trace"


def test_iter_responses_handles_bad_json_and_directories(tmp_path):
    d = tmp_path / "out"
    d.mkdir()
    (d / "a.jsonl").write_text(json.dumps(_inference_task_result("p1", "x")) + "\n{not json\n\n")
    (d / "b.jsonl").write_text(json.dumps(_inference_task_result("p2", "y")) + "\n")
    got = list(iter_responses(d))
    assert [r.prompt_id for r in got] == ["p1", None, "p2"]
    assert got[1].error and "invalid JSON" in got[1].error


def test_write_requests_atomic_and_validated(tmp_path):
    path = tmp_path / "sub" / "req.jsonl"
    assert write_requests(path, [{"prompt_id": "p", "messages": MSGS}]) == 1
    assert json.loads(path.read_text()) == {"prompt_id": "p", "messages": MSGS}
    assert not list(path.parent.glob("*.tmp"))
    with pytest.raises(ValueError):
        write_requests(tmp_path / "bad.jsonl", [{"prompt_id": "p"}])
