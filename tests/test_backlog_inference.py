import json
import shlex
from contextlib import closing
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dispatcher import client, server
from dispatcher.data_tracker import DataTracker
from dispatcher.taskmanager.backend.request import Response
from dispatcher.taskmanager.cli import _import_dotted
from dispatcher.taskmanager.task.base import Task
from dispatcher.taskmanager.tasksource.dispatcher import DispatcherTaskSource


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "backlog_inference"
CONFIGS = EXAMPLE / "configs"


def profile_value(profile, name):
    # Inspect the shipped literal settings without executing site-specific setup.
    for line in profile.read_text().splitlines():
        if line.startswith(f"{name}="):
            value, = shlex.split(line.split("=", 1)[1], comments=True)
            return value
    pytest.fail(f"{profile.name} has no {name} setting")


@pytest.mark.parametrize("worker", sorted(CONFIGS.glob("dispatcher-worker-*.conf")), ids=lambda p: p.stem)
def test_worker_profile_finds_its_server_and_task(worker, monkeypatch):
    server_name = worker.name.replace("dispatcher-worker-", "dispatcher-server-")
    # The GLM worker filename includes its quantization and parallelism settings.
    server_profile = CONFIGS / server_name.replace("glm52-fp8-tp4.conf", "glm52.conf")
    assert profile_value(worker, "SERVER_ADDRESS_FILE") == "." + profile_value(server_profile, "SESSION_NAME")

    monkeypatch.syspath_prepend(str(EXAMPLE))
    assert issubclass(_import_dotted(profile_value(worker, "TASK")), Task)


def test_translation_retry_preserves_partial_result_and_output_order(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    task_cls = _import_dotted("tasks.prompt_translation_task.PromptTranslationTask")
    input_path = tmp_path / "input.jsonl"
    output_path = tmp_path / "output.jsonl"
    row = {"id": "sample", "prompt": "One", "ground_truth": ["One"]}
    input_path.write_text(json.dumps(row) + "\ninvalid JSON\n")

    tracker = DataTracker(input_path, output_path, str(tmp_path / "checkpoint"), max_retries=1)
    # Route WorkClient's HTTP calls through the actual API in process.
    with closing(tracker), closing(TestClient(server.app)) as http:
        monkeypatch.setattr(server, "dt", tracker)
        monkeypatch.setattr(client.requests, "get", http.get)
        monkeypatch.setattr(client.requests, "post", http.post)
        for attempt in range(2):
            worker = DispatcherTaskSource("testserver", task_cls, batch_size=2)
            task, = worker.get_next_tasks()
            assert (task.context.work_id, task.context.retry_count) == (0, attempt)
            prompt = task.get_next_request()
            answer = task.get_next_request()
            task.process_result(Response.from_error(answer, RuntimeError("backend unavailable")))
            task.process_result(Response(prompt, {"choices": [{"message": {"content": "Yksi"}}]}))
            assert task.should_retry() == (attempt == 0)
            worker.save_task_result(task)
            if attempt == 0:
                # The later row already has a parse error, buffered behind ID 0.
                assert output_path.read_bytes() == b""

        assert worker.get_next_tasks() == []
        assert worker.is_exhausted

    partial, malformed = map(json.loads, output_path.read_text().splitlines())
    assert partial["id"] == "sample"
    assert partial["translated_prompt"] == "Yksi"
    metadata = partial["task_metadata"]
    assert metadata["success"] is False
    assert metadata["error_type"] == "ground_truth_translation_error"
    assert metadata["retry_count"] == metadata["max_retries"] == 1
    assert "Failed to parse JSON" in malformed["error"]
