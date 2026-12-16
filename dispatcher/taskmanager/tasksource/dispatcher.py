import json
import logging
import time
from typing import List

from dispatcher.client import WorkClient
from dispatcher.models import WorkItem, WorkStatus

from ..task.base import Task
from .base import TaskSource

RETRY_POLL_INTERVAL = 1.0

class DispatcherTaskSource(TaskSource):
    """Task source that uses a Dispatcher server for task distribution and result collection."""
    
    def __init__(self, dispatcher_server: str, task_class: type, batch_size: int = 1):
        """
        Initialize a Dispatcher-based task source.
        
        Args:
            dispatcher_server: Dispatcher server address (host:port)
            task_class: Task implementation class to instantiate
            batch_size: Maximum number of tasks to get in each request
        """
        self.dispatcher_server = dispatcher_server
        self.task_class = task_class
        self.batch_size = batch_size
        
        self.logger = logging.getLogger(__name__)
        
        # Initialize client immediately
        try:
            self.client = WorkClient(self.dispatcher_server)
            self.logger.info(f"Initialized Dispatcher client for server {self.dispatcher_server}")
        except Exception as e:
            self.logger.error(f"Failed to initialize Dispatcher client: {e}")
            self._is_exhausted = True  # Mark as exhausted so we don't keep trying
            raise
        
        self._is_exhausted = False
        # Includes fetched items that have not reached TaskManager.active_tasks.
        self.outstanding_work_ids = set()
        self.fetch_in_progress = False
        self.deferred_signal = None
        self.shutdown_handler = None
        self._next_fetch_at = 0.0
        self._unavailable_retry_delay = 1

    def _submit_result(self, item):
        try:
            response = self.client.submit_results([item])
            if response.status == WorkStatus.OK and response.count == 1:
                self.logger.debug("Submitted result for work item %s", item.work_id)
            else:
                self.logger.warning("Result for work item %s was not confirmed", item.work_id)
        finally:
            # A later shutdown could otherwise release a peer's retry of this row.
            self.outstanding_work_ids.discard(item.work_id)

    def _controller_unavailable(self):
        delay = self._unavailable_retry_delay
        self._next_fetch_at = time.monotonic() + delay
        self._unavailable_retry_delay = min(delay * 2, 30)
        self.logger.warning("Dispatcher %s unavailable; retrying in %s seconds", self.dispatcher_server, delay)
    
    def get_next_tasks(self) -> List[Task]:
        """Get up to batch_size tasks from the Dispatcher server."""
        if self._is_exhausted or time.monotonic() < self._next_fetch_at:
            return []
        
        try:
            self.fetch_in_progress = True
            try:
                resp = self.client.get_work(batch_size=self.batch_size)
                # Record ownership before a deferred signal can run cleanup.
                if resp.status == WorkStatus.OK:
                    self.outstanding_work_ids.update(item.work_id for item in resp.items)
            finally:
                self.fetch_in_progress = False
                if self.deferred_signal is not None:
                    self.shutdown_handler(self.deferred_signal, None)

            if resp.status == WorkStatus.SERVER_UNAVAILABLE:
                self._controller_unavailable()
                return []

            if self._unavailable_retry_delay > 1:
                self.logger.info("Dispatcher %s is available again", self.dispatcher_server)
                self._unavailable_retry_delay = 1
            self._next_fetch_at = 0.0
            
            if resp.status == WorkStatus.OK and resp.items:
                tasks = []
                
                for work_item in resp.items:
                    try:
                        # Parse the JSON content
                        try:
                            task_data = json.loads(work_item.content)
                        except json.JSONDecodeError as e:
                            self.logger.error(f"Error parsing JSON for work item {work_item.work_id}: {e}")
                            # Return an error to the dispatcher
                            work_item.set_result(json.dumps({"error": f"Failed to parse JSON: {e}"}))
                            self._submit_result(work_item)
                            continue
                        
                        # Create a task with the data and work_item as context
                        task = self.task_class(task_data, context=work_item)
                        tasks.append(task)
                        
                    except Exception as e:
                        self.logger.exception(f"Error creating task for work item {work_item.work_id}: {e}")
                        # Return an error to the dispatcher
                        work_item.set_result(json.dumps({"error": f"Failed to create task: {str(e)}"}))
                        self._submit_result(work_item)
                
                if tasks:
                    self.logger.debug(f"Created {len(tasks)} new tasks from Dispatcher")
                return tasks
                
            elif resp.status == WorkStatus.ALL_WORK_COMPLETE:
                self.logger.info("Dispatcher reports all work is complete")
                self._is_exhausted = True
            elif resp.status == WorkStatus.RETRY:
                # Poll for released work and completion even when the server
                # advertises a long retry delay.
                self._next_fetch_at = time.monotonic() + RETRY_POLL_INTERVAL
            
            return []  # Return empty list for no new tasks
            
        except Exception as e:
            self.logger.exception(f"Error getting work from Dispatcher: {e}")
            self._controller_unavailable()
            return []
    
    def save_task_result(self, task: Task) -> None:
        """Save task result back to the Dispatcher server."""
        try:
            # Get the result and context from the task
            result, context = task.get_result()
            
            # The context should be the original work_item
            work_item = context

            # If the task should be retried, release the work item back to the dispatcher
            if task.should_retry():
                resp = self.client.release_work([work_item.work_id])
                if resp.status != WorkStatus.OK or resp.released_count != 1:
                    self.logger.warning(
                        "Failed to release retry work item %s immediately; status=%s released_count=%s. "
                        "It will be retried after dispatcher timeout.",
                        work_item.work_id,
                        resp.status,
                        resp.released_count,
                    )
                else:
                    self.logger.debug(f"Released work item {work_item.work_id} for retry: {task.retry_reason}")
                return

            work_item.set_result(json.dumps(result, ensure_ascii=False))
            
            self._submit_result(work_item)
        except Exception as e:
            self.logger.exception(f"Error saving task result: {e}")
        finally:
            # TaskManager retires the task even if saving or releasing failed.
            item = getattr(task, "context", None)
            if isinstance(item, WorkItem):
                self.outstanding_work_ids.discard(item.work_id)
    
    @property
    def is_exhausted(self) -> bool:
        """Check if the Dispatcher has no more work available."""
        return self._is_exhausted
