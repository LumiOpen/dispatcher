import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

import pytest

import dispatcher
from dispatcher.client import WorkClient
from dispatcher.models import WorkStatus


pytestmark = pytest.mark.skipif(os.name != "posix", reason="requires POSIX signals and inherited sockets")


SERVER = """
import asyncio
from pathlib import Path
import socket
import sys

import uvicorn

from dispatcher import server
from dispatcher.data_tracker import DataTracker

fd, mode = sys.argv[1:]
server.dt = DataTracker("input.jsonl", "output.jsonl", "checkpoint", work_timeout=60)
# Observe completion before the workers' next scheduled poll.
server.shutdown_interval = 0.1
first_fetch_delayed = False

@server.app.middleware("http")
async def delay_first_fetch(request, call_next):
    global first_fetch_delayed
    if mode == "normal" or request.url.path != "/work" or first_fetch_delayed:
        return await call_next(request)
    first_fetch_delayed = True
    response = await call_next(request)
    Path("batch-issued").touch()
    await asyncio.sleep(8)
    if mode == "hold":
        while not Path("resume-fetch").exists():
            await asyncio.sleep(0.02)
    return response

with socket.socket(fileno=int(fd)) as listener:
    server.server = uvicorn.Server(uvicorn.Config(server.app))
    server.server.run(sockets=[listener])
"""

WORKER = """
from dispatcher.taskmanager.cli import main
from dispatcher.taskmanager.task.base import Task

class EchoTask(Task):
    def get_next_request(self):
        return None

    def process_result(self, response):
        raise AssertionError("echo tasks do not use the backend")

    def is_done(self):
        return True

    def get_result(self):
        return self.data, self.context

main()
"""


def wait_until(condition, message, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.02)
    pytest.fail(message)


@pytest.fixture
def start_process(tmp_path):
    processes = []
    dispatcher_path = str(Path(dispatcher.__file__).resolve().parent.parent)
    pythonpath = os.pathsep.join(filter(None, (dispatcher_path, os.environ.get("PYTHONPATH"))))
    env = {**os.environ, "PYTHONPATH": pythonpath}

    def start(name, source, *args, pass_fds=()):
        logfile = tmp_path / f"{name}.log"
        with logfile.open("w") as log:
            process = subprocess.Popen(
                [sys.executable, "-u", "-c", source, *args],
                cwd=tmp_path,
                stdout=log,
                stderr=subprocess.STDOUT,
                pass_fds=pass_fds,
                env=env,
            )
        processes.append(process)
        return process, logfile

    yield start

    for process in reversed(processes):
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)


def start_server(tmp_path, start_process, rows, mode="normal"):
    (tmp_path / "input.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        fd = listener.fileno()
        process, logfile = start_process("server", SERVER, str(fd), mode, pass_fds=(fd,))
    wait_until(
        lambda: "Application startup complete" in logfile.read_text(),
        f"Dispatcher did not start (see {logfile})",
    )
    return url, process, logfile


def start_worker(start_process, url, name, batch_size=4):
    return start_process(
        name, WORKER, "--dispatcher", url, "--model", "unused", "--no-launch",
        "--task", "__main__.EchoTask", "--workers", "1", "--batch-size", str(batch_size),
    )


def assert_exit(process, logfile, timeout=6):
    try:
        code = process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        pytest.fail(f"{logfile.stem} failed to exit:\n{logfile.read_text()}")
    assert code == 0, logfile.read_text()


def assert_output(tmp_path, expected):
    output = tmp_path / "output.jsonl"
    assert [json.loads(line) for line in output.read_text().splitlines()] == expected


def test_sigterm_during_fetch_releases_batch_to_polling_worker(tmp_path, start_process):
    rows = [{"id": i} for i in range(4)]
    url, _, server_log = start_server(tmp_path, start_process, rows, mode="hold")
    terminating, terminating_log = start_worker(start_process, url, "terminating")
    wait_until(lambda: (tmp_path / "batch-issued").exists(), "First fetch did not issue work")
    peer, peer_log = start_worker(start_process, url, "peer", batch_size=6)
    wait_until(lambda: "GET /work?batch_size=6" in server_log.read_text(), "Peer never polled")

    started = time.monotonic()
    terminating.send_signal(signal.SIGTERM)
    wait_until(
        lambda: "releasing after response" in terminating_log.read_text(),
        "Worker did not defer SIGTERM during fetch",
        timeout=3,
    )
    (tmp_path / "resume-fetch").touch()

    assert_exit(terminating, terminating_log, timeout=15)
    assert "Released 4/4 work items" in terminating_log.read_text()
    assert time.monotonic() - started < 30
    assert_exit(peer, peer_log)
    assert_output(tmp_path, rows)


def test_polling_workers_see_completion_before_server_exits(tmp_path, start_process):
    rows = [{"id": 0}]
    url, server, server_log = start_server(tmp_path, start_process, rows)
    client = WorkClient(url)
    [item] = client.get_work(batch_size=1).items
    first, first_log = start_worker(start_process, url, "first", batch_size=4)
    second, second_log = start_worker(start_process, url, "second", batch_size=6)
    wait_until(
        lambda: all(f"GET /work?batch_size={size}" in server_log.read_text() for size in (4, 6)),
        "Both workers must poll while the only work item is held",
    )

    item.set_result(json.dumps(rows[0]))
    assert client.submit_results([item]).status == WorkStatus.OK
    assert_exit(first, first_log)
    assert_exit(second, second_log)
    for logfile in (first_log, second_log):
        assert "Dispatcher reports all work is complete" in logfile.read_text()
    assert_exit(server, server_log)
    assert_output(tmp_path, rows)


def test_slow_fetch_does_not_orphan_work_without_signal(tmp_path, start_process):
    rows = [{"id": i} for i in range(8)]
    url, _, _ = start_server(tmp_path, start_process, rows, mode="slow")
    worker, worker_log = start_worker(start_process, url, "worker")

    assert_exit(worker, worker_log, timeout=15)
    assert_output(tmp_path, rows)
