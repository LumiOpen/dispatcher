"""Tasks in examples/backlog_inference/tasks/sft_pipeline_tasks.py."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from dispatcher.taskmanager.backend.request import Response

_PATH = Path(__file__).resolve().parents[2] / "examples/backlog_inference/tasks/sft_pipeline_tasks.py"
_spec = importlib.util.spec_from_file_location("sft_pipeline_tasks", _PATH)
tasks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tasks)

MSGS = [{"role": "user", "content": "Q?"}]


def _run(task_cls, data, content=None, error=None):
    task = task_cls(data)
    if task.is_done():  # failed before yielding
        return task.get_result()[0], None
    req = task.get_next_request()
    task.process_result(Response(req, content=content, error=error))
    assert task.is_done()
    return task.get_result()[0], req


def _chat(text, finish_reason="stop"):
    return {"choices": [{"index": 0, "finish_reason": finish_reason,
                         "message": {"role": "assistant", "content": text}}]}


@pytest.mark.parametrize("cls", [tasks.TeacherTask, tasks.AnnotationTask, tasks.JudgeTask])
def test_returns_only_id_response_and_finish_reason(cls):
    result, req = _run(cls, {"prompt_id": "p1", "messages": MSGS}, content=_chat("hi", "length"))
    assert result == {"prompt_id": "p1", "response": "hi", "finish_reason": "length"}
    assert req.content["messages"] == MSGS
    assert req.content["max_tokens"] == cls.GEN_PARAMS["max_tokens"]


def test_teacher_enables_thinking_and_keeps_special_tokens():
    _, req = _run(tasks.TeacherTask, {"prompt_id": "p", "messages": MSGS}, content=_chat("x"))
    assert req.content["extra_body"]["chat_template_kwargs"] == {"enable_thinking": True}
    assert req.content["extra_body"]["skip_special_tokens"] is False


def test_judge_is_greedy():
    assert tasks.JudgeTask.GEN_PARAMS["temperature"] == 0.0


def test_backend_error_becomes_error_line_with_prompt_id():
    result, _ = _run(tasks.TeacherTask, {"prompt_id": "p2", "messages": MSGS},
                     error=RuntimeError("down"))
    assert result["__ERROR__"]["error"] == "response_generation_error"
    assert result["__ERROR__"]["task_data"]["prompt_id"] == "p2"


def test_invalid_request_fails_without_calling_the_model():
    result, req = _run(tasks.JudgeTask, {"prompt_id": "p3"})
    assert req is None and result["__ERROR__"]["error"] == "invalid_request"
