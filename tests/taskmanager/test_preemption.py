import json
import signal
from unittest.mock import Mock, patch

import pytest
import responses

from dispatcher.taskmanager import cli
from .mocks import MockTask


@responses.activate
def test_worker_sigterm_releases_active_batch_and_closes_backend(monkeypatch):
    url = "http://testserver"
    responses.get(
        f"{url}/work",
        json={"status": "OK", "items": [{"work_id": i, "content": "{}"} for i in (7, 8)]},
    )
    responses.post(f"{url}/release", json={"status": "OK", "released_count": 2})
    handlers = {}
    monkeypatch.setattr(signal, "signal", handlers.__setitem__)

    def interrupt_active_batch(manager, source, backend):
        manager.active_tasks = source.get_next_tasks()
        handlers[signal.SIGTERM](signal.SIGTERM, None)

    backend = Mock()
    with patch.object(cli, "VLLMBackendManager", return_value=backend), patch.object(
        cli.TaskManager, "process_tasks", interrupt_active_batch
    ), pytest.raises(SystemExit) as shutdown:
        cli.run(task_cls=MockTask, model="test", dispatcher_url=url, batch_size=2)

    assert shutdown.value.code == 0
    assert [call.request.url.split("?")[0] for call in responses.calls] == [
        f"{url}/work", f"{url}/release",
    ]
    assert sorted(json.loads(responses.calls[1].request.body)["work_ids"]) == [7, 8]
    backend.close.assert_called_once_with()


@responses.activate
def test_sigterm_installed_before_vllm_launch(monkeypatch, tmp_path):
    handlers = {}
    monkeypatch.setattr(signal, "signal", handlers.__setitem__)
    backend = Mock()
    input_path = tmp_path / "input.jsonl"
    output_path = tmp_path / "output.jsonl"
    input_path.write_text("")

    def launch():
        handlers[signal.SIGTERM](signal.SIGTERM, None)

    backend.launch.side_effect = launch

    with patch.object(cli, "VLLMBackendManager", return_value=backend), pytest.raises(SystemExit) as shutdown:
        cli.run(
            task_cls=MockTask,
            model="test",
            input_path=input_path,
            output_path=output_path,
        )

    assert shutdown.value.code == 0
    backend.launch.assert_called_once_with()
    backend.close.assert_called_once_with()
