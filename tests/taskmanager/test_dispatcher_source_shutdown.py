import signal
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from dispatcher import server
from dispatcher.data_tracker import DataTracker
from dispatcher.models import BatchResultResponse, BatchWorkResponse, ReleaseWorkResponse, WorkItem, WorkStatus
from dispatcher.taskmanager.cli import _install_signal_handlers
from dispatcher.taskmanager.taskmanager import TaskManager
from dispatcher.taskmanager.tasksource.dispatcher import DispatcherTaskSource


class DummyTask:
    def __init__(self, data, context):
        self.context = context

    def get_result(self):
        return {"ok": True}, self.context

    def is_done(self):
        return True

    def should_retry(self):
        return False


class TestFetchedWorkShutdown(unittest.TestCase):
    def test_shutdown_after_reassignment_preserves_peer_result(self):
        for failed_submit in (False, True):
            with self.subTest(failed_submit=failed_submit), tempfile.TemporaryDirectory() as tmp:
                infile = Path(tmp) / "input"
                outfile = Path(tmp) / "output"
                infile.write_text("{}\n")
                tracker = DataTracker(str(infile), str(outfile), str(infile) + ".cp", max_retries=1)
                source = DispatcherTaskSource("http://testserver", DummyTask)
                manager = TaskManager()
                with (
                    closing(tracker),
                    patch.object(server, "dt", tracker),
                    patch("dispatcher.client.requests", TestClient(server.app)),
                ):
                    manager.active_tasks.extend(source.get_next_tasks())
                    if failed_submit:
                        failure = BatchResultResponse(status=WorkStatus.SERVER_UNAVAILABLE, count=0)
                        with patch.object(source.client, "submit_results", return_value=failure):
                            manager._handle_completed_tasks(source)
                        self.assertFalse(manager.active_tasks)

                    # Expire only the first assignment. The peer has the last allowed retry.
                    with patch.object(tracker, "work_timeout", 0):
                        peer = source.client.get_work().items[0]
                    self.assertEqual(peer.retry_count, 1)
                    with patch("dispatcher.taskmanager.cli.signal.signal"):
                        _install_signal_handlers(Mock(), manager, source)
                        with self.assertRaises(SystemExit):
                            source.shutdown_handler(signal.SIGTERM, None)

                    self.assertEqual(source.client.get_work().status, WorkStatus.RETRY)
                    peer.set_result("peer")
                    source.client.submit_results([peer])
                    self.assertEqual(outfile.read_text(), "peer\n")

    @patch("dispatcher.taskmanager.tasksource.dispatcher.WorkClient")
    def test_fetched_batch_released_before_activation(self, client_class):
        client = client_class.return_value
        client.get_work.return_value = BatchWorkResponse(status=WorkStatus.OK, items=[
            WorkItem(work_id=i, content='{"x": 1}') for i in range(3)
        ])
        client.release_work.return_value = ReleaseWorkResponse(status=WorkStatus.OK, released_count=3)
        source = DispatcherTaskSource("localhost:9999", DummyTask, batch_size=3)
        self.assertEqual(len(source.get_next_tasks()), 3)
        self.assertEqual(set(source.outstanding_assignments), {0, 1, 2})

        handlers = {}
        with patch("dispatcher.taskmanager.cli.signal.signal", side_effect=lambda sig, fn: handlers.setdefault(sig, fn)):
            _install_signal_handlers(Mock(), TaskManager(), source)
            with self.assertRaises(SystemExit):
                handlers[signal.SIGTERM](signal.SIGTERM, None)
        client.release_work.assert_called_once_with([0, 1, 2])

    @patch("dispatcher.taskmanager.tasksource.dispatcher.WorkClient")
    def test_acknowledged_results_leave_only_unconfirmed_work(self, client_class):
        client = client_class.return_value
        client.get_work.return_value = BatchWorkResponse(status=WorkStatus.OK, items=[
            WorkItem(work_id=i, content='{"x": 1}', assignment_id=f"attempt-{i}") for i in range(2)
        ])
        client.submit_results.side_effect = [
            BatchResultResponse(status=WorkStatus.OK, count=1),
            BatchResultResponse(status=WorkStatus.SERVER_UNAVAILABLE, count=0),
        ]
        source = DispatcherTaskSource("localhost:9999", DummyTask, batch_size=2)
        tasks = source.get_next_tasks()
        source.save_task_result(tasks[0])
        source.save_task_result(tasks[1])
        self.assertEqual(source.outstanding_assignments, {1: "attempt-1"})

    @patch("dispatcher.taskmanager.tasksource.dispatcher.WorkClient")
    def test_unconfirmed_result_on_legacy_controller_is_left_to_timeout(self, client_class):
        client = client_class.return_value
        client.get_work.return_value = BatchWorkResponse(
            status=WorkStatus.OK, items=[WorkItem(work_id=0, content="{}")]
        )
        client.submit_results.return_value = BatchResultResponse(status=WorkStatus.SERVER_UNAVAILABLE, count=0)
        source = DispatcherTaskSource("localhost:9999", DummyTask)
        source.save_task_result(source.get_next_tasks()[0])
        self.assertEqual(source.outstanding_assignments, {})

    @patch("dispatcher.taskmanager.tasksource.dispatcher.WorkClient")
    def test_signal_during_fetch_releases_returned_batch(self, client_class):
        client = client_class.return_value
        client.release_work.return_value = ReleaseWorkResponse(status=WorkStatus.OK, released_count=2)
        source = DispatcherTaskSource("localhost:9999", DummyTask, batch_size=2)
        handlers = {}

        def delayed_get_work(batch_size):
            handlers[signal.SIGTERM](signal.SIGTERM, None)
            return BatchWorkResponse(status=WorkStatus.OK, items=[
                WorkItem(work_id=i, content='{"x": 1}', assignment_id=f"attempt-{i}") for i in range(2)
            ])

        client.get_work.side_effect = delayed_get_work
        with patch("dispatcher.taskmanager.cli.signal.signal", side_effect=lambda sig, fn: handlers.setdefault(sig, fn)):
            _install_signal_handlers(Mock(), TaskManager(), source)
            with self.assertRaises(SystemExit):
                source.get_next_tasks()
        client.release_work.assert_called_once_with([0, 1], assignment_ids={0: "attempt-0", 1: "attempt-1"})

    @patch("dispatcher.taskmanager.tasksource.dispatcher.WorkClient")
    def test_signal_during_fetch_releases_before_processing_bad_item(self, client_class):
        client = client_class.return_value
        client.release_work.return_value = ReleaseWorkResponse(status=WorkStatus.OK, released_count=1)
        source = DispatcherTaskSource("localhost:9999", DummyTask)
        handlers = {}

        def delayed_get_work(batch_size):
            handlers[signal.SIGTERM](signal.SIGTERM, None)
            return BatchWorkResponse(status=WorkStatus.OK, items=[WorkItem(work_id=4, content="invalid")])

        client.get_work.side_effect = delayed_get_work
        with patch("dispatcher.taskmanager.cli.signal.signal", side_effect=lambda sig, fn: handlers.setdefault(sig, fn)):
            _install_signal_handlers(Mock(), TaskManager(), source)
            with self.assertRaises(SystemExit):
                source.get_next_tasks()
        client.release_work.assert_called_once_with([4])
        client.submit_results.assert_not_called()

    @patch("dispatcher.taskmanager.tasksource.dispatcher.WorkClient")
    def test_signal_during_failed_fetch_still_exits_without_release(self, client_class):
        # SIGTERM arrives mid-fetch. The worker receives no work IDs and should
        # exit cleanly without sending a release.
        client = client_class.return_value
        source = DispatcherTaskSource("localhost:9999", DummyTask)
        handlers = {}

        def signal_then_timeout(batch_size):
            handlers[signal.SIGTERM](signal.SIGTERM, None)
            return BatchWorkResponse(status=WorkStatus.SERVER_UNAVAILABLE, items=[])

        client.get_work.side_effect = signal_then_timeout
        with patch("dispatcher.taskmanager.cli.signal.signal", side_effect=lambda sig, fn: handlers.setdefault(sig, fn)):
            _install_signal_handlers(Mock(), TaskManager(), source)
            with self.assertRaises(SystemExit) as shutdown:
                source.get_next_tasks()
        self.assertEqual(shutdown.exception.code, 0)
        client.release_work.assert_not_called()
        self.assertEqual(set(source.outstanding_assignments), set())

    @patch("dispatcher.taskmanager.tasksource.dispatcher.time.monotonic")
    @patch("dispatcher.taskmanager.tasksource.dispatcher.WorkClient")
    def test_unavailable_controller_uses_backoff_and_logs_recovery(self, client_class, monotonic):
        now = [0.0]
        monotonic.side_effect = lambda: now[0]
        client = client_class.return_value
        client.get_work.side_effect = [
            BatchWorkResponse(status=WorkStatus.SERVER_UNAVAILABLE),
            BatchWorkResponse(status=WorkStatus.SERVER_UNAVAILABLE),
            BatchWorkResponse(status=WorkStatus.OK, items=[WorkItem(work_id=7, content='{}')]),
        ]
        source = DispatcherTaskSource("localhost:9999", DummyTask)
        with self.assertLogs(source.logger, level="INFO") as logs:
            source.get_next_tasks()
            now[0] = 0.99
            source.get_next_tasks()
            self.assertEqual(client.get_work.call_count, 1)
            now[0] = 1.0
            source.get_next_tasks()
            now[0] = 2.99
            source.get_next_tasks()
            self.assertEqual(client.get_work.call_count, 2)
            now[0] = 3.0
            self.assertEqual(len(source.get_next_tasks()), 1)
        self.assertIn("retrying in 1 seconds", logs.output[0])
        self.assertIn("retrying in 2 seconds", logs.output[1])
        self.assertIn("available again", logs.output[2])
        self.assertEqual(set(source.outstanding_assignments), {7})

    @patch("dispatcher.taskmanager.tasksource.dispatcher.time.monotonic")
    @patch("dispatcher.taskmanager.tasksource.dispatcher.WorkClient")
    def test_retry_polls_after_one_second(self, client_class, monotonic):
        now = [0.0]
        monotonic.side_effect = lambda: now[0]
        client = client_class.return_value
        client.get_work.side_effect = [
            BatchWorkResponse(status=WorkStatus.RETRY, retry_in=300),
            BatchWorkResponse(status=WorkStatus.ALL_WORK_COMPLETE),
        ]
        source = DispatcherTaskSource("localhost:9999", DummyTask)
        source.get_next_tasks()
        now[0] = 0.99
        source.get_next_tasks()
        self.assertEqual(client.get_work.call_count, 1)
        now[0] = 1.0
        source.get_next_tasks()
        self.assertEqual(client.get_work.call_count, 2)
        self.assertTrue(source.is_exhausted)
