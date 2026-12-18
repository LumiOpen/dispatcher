import os
import time
import json
import logging
import heapq
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field

logging.basicConfig(level=logging.INFO)


@dataclass
class LockStats:
    interval_start: float = field(default_factory=time.perf_counter)
    acquires: int = 0
    wait_total: float = 0.0
    wait_max: float = 0.0
    hold_total: float = 0.0
    hold_max: float = 0.0

    def record_acquire(self, wait_seconds):
        self.acquires += 1
        self.wait_total += wait_seconds
        if wait_seconds > self.wait_max:
            self.wait_max = wait_seconds

    def record_release(self, hold_seconds):
        self.hold_total += hold_seconds
        if hold_seconds > self.hold_max:
            self.hold_max = hold_seconds

    def snapshot(self, now=None, active_hold_seconds=0.0):
        now = time.perf_counter() if now is None else now
        elapsed = max(now - self.interval_start, 1e-9)
        hold_total = self.hold_total + active_hold_seconds
        hold_max = max(self.hold_max, active_hold_seconds)
        return {
            "interval_seconds": elapsed,
            "acquires": self.acquires,
            "wait_avg_ms": (self.wait_total / self.acquires * 1000) if self.acquires else 0.0,
            "wait_max_ms": self.wait_max * 1000,
            "hold_avg_ms": (hold_total / self.acquires * 1000) if self.acquires else 0.0,
            "hold_max_ms": hold_max * 1000,
            "utilization_pct": min(100.0, hold_total / elapsed * 100),
        }

    def snapshot_and_reset(self, now=None, active_hold_seconds=0.0):
        now = time.perf_counter() if now is None else now
        snapshot = self.snapshot(now, active_hold_seconds=active_hold_seconds)
        self.interval_start = now
        self.acquires = 0
        self.wait_total = 0.0
        self.wait_max = 0.0
        self.hold_total = 0.0
        self.hold_max = 0.0
        return snapshot


class DataTracker:
    # Sentinel timestamp used by release_work() to force immediate reissue.
    # Any heap entry with this timestamp is guaranteed to be expired because
    # now - work_timeout is always far greater than 0 (epoch).
    ALWAYS_EXPIRED_TIMESTAMP = 0

    def __init__(self, infile_path, outfile_path, checkpoint_path,
                 work_timeout=900, checkpoint_interval=60, max_retries=3):
        """
        Parameters:
          - infile_path: Path to the input JSONL file.
          - outfile_path: Path to the output JSONL file.
          - checkpoint_path: Path to the checkpoint file.
          - work_timeout: Seconds after which issued work is considered expired.
          - checkpoint_interval: Seconds between checkpoint writes.
          - max_retries: Number of reissues before an item is discarded. -1 means infinite.
        """
        self.infile_path = infile_path
        self.outfile_path = outfile_path
        self.checkpoint_path = checkpoint_path
        self.work_timeout = work_timeout
        self.checkpoint_interval = checkpoint_interval
        self.max_retries = max_retries

        self.last_processed_work_id = -1   # Last contiguous work id written.
        self.next_work_id = 0              # Next work id to assign.
        self.input_offset = 0              # Start of next line after last recorded work

        self.last_checkpoint_time = time.time()
        self.expired_reissues = 0

        self.issued = {}            # work_id -> (content, input_offset, retry_count, issued_at)
        self.issued_heap = []       # min-heap of (timestamp, work_id); uses lazy deletion
        self.pending_write = {}     # work_id -> result

        self._state_lock = threading.Lock()
        self._lock_stats = LockStats()
        self._active_lock_hold_start = None

        # NOTE: we open these files in binary mode because os.seek/os.tell do
        # not actually represent byte offsets in text files, but an opque
        # internal figure, and we want to be able to compare offset to file
        # size.
        self.infile = open(self.infile_path, "rb")
        self.outfile = open(self.outfile_path, "ab+")
        self._load_checkpoint()

    @contextmanager
    def _measured_state_lock(self):
        """Acquire the DataTracker state lock and record wait/hold timing.

        The stats updates happen while holding _state_lock, so LockStats does
        not need its own synchronization.
        """
        wait_start = time.perf_counter()
        self._state_lock.acquire()
        hold_start = time.perf_counter()
        self._active_lock_hold_start = hold_start
        self._lock_stats.record_acquire(hold_start - wait_start)
        try:
            yield
        finally:
            hold_end = time.perf_counter()
            self._lock_stats.record_release(hold_end - self._active_lock_hold_start)
            self._active_lock_hold_start = None
            self._state_lock.release()

    def _snapshot_lock_stats(self, reset=False):
        """Return lock stats while _state_lock is already held.

        If reset=True during an active hold, split that hold across the old and
        new intervals so utilization remains meaningful on both sides.
        """
        now = time.perf_counter()
        active_hold_seconds = 0.0
        if self._active_lock_hold_start is not None:
            active_hold_seconds = now - self._active_lock_hold_start

        if reset:
            snapshot = self._lock_stats.snapshot_and_reset(now, active_hold_seconds=active_hold_seconds)
            if self._active_lock_hold_start is not None:
                self._active_lock_hold_start = now
                self._lock_stats.acquires = 1
            return snapshot
        return self._lock_stats.snapshot(now, active_hold_seconds=active_hold_seconds)

    def _load_checkpoint(self):
        # Rebuild progress on startup so every input row still maps to its output line.
        # Scan surviving output from a usable checkpoint, or from the start.
        cp = {}
        rejected_checkpoint = False
        if os.path.exists(self.checkpoint_path) and os.path.getsize(self.checkpoint_path) > 0:
            try:
                with open(self.checkpoint_path, "r") as f:
                    cp = json.load(f)
            except json.JSONDecodeError:
                cp = None
            minimums = {"last_processed_work_id": -1, "input_offset": 0, "output_offset": 0}
            # JSON booleans decode to a subclass of int, but are not valid positions.
            if not isinstance(cp, dict) or any(
                type(cp.get(field)) is not int or cp[field] < minimum
                for field, minimum in minimums.items()
            ):
                logging.warning("Invalid checkpoint JSON; recovering from output start.")
                rejected_checkpoint = True
                cp = {}

        if cp.get("output_offset", 0) > os.path.getsize(self.outfile_path):
            logging.warning("Checkpoint is ahead of output; recovering from output start.")
            rejected_checkpoint = True
            cp = {}

        self.last_processed_work_id = cp.get("last_processed_work_id", -1)
        self.input_offset = cp.get("input_offset", 0)
        if self.input_offset > os.path.getsize(self.infile_path):
            raise ValueError(f"Checkpoint {self.checkpoint_path} points past the end of input {self.infile_path}.")
        self.infile.seek(self.input_offset)
        self.outfile.seek(cp.get("output_offset", 0))

        # Stream the remaining output and count only complete, matched lines.
        last_complete = self.outfile.tell()
        while line := self.outfile.readline():
            input_offset = self.infile.tell()
            if not self.infile.readline():
                raise ValueError(f"Output {self.outfile_path} has more rows than input {self.infile_path}.")
            if not line.endswith(b"\n"):
                logging.warning("Incomplete output line; truncating from byte %s", last_complete)
                self.infile.seek(input_offset)
                self.outfile.truncate(last_complete)
                self.outfile.seek(last_complete)
                break
            self.last_processed_work_id += 1
            last_complete = self.outfile.tell()

        self.input_offset = self.infile.tell()
        self.next_work_id = self.last_processed_work_id + 1
        if rejected_checkpoint:
            # Replace it before new output can grow past the stale offset.
            self._write_checkpoint()
            self.last_checkpoint_time = time.time()
        logging.info(f"Recovered: last_processed_work_id={self.last_processed_work_id}, "
                     f"input_offset={self.input_offset}, output_offset={self.outfile.tell()}")

    def all_work_complete(self) -> bool:
        """
        Returns True if the input file is exhausted and no pending work remains.
        """
        with self._measured_state_lock():
            remaining = os.stat(self.infile_path).st_size - self.infile.tell()
            return remaining == 0 and len(self.issued) == 0 and len(self.pending_write) == 0


    def get_work_batch(self, batch_size=1):
        batch = []
        with self._measured_state_lock():
            now = time.time()
            # check first for expired work needing to be reissued
            while self.issued_heap and len(batch) < batch_size:
                heap_ts, work_id = self.issued_heap[0]

                # Perform lazy deletion of stale entries from the timeout heap.
                # An item is stale if it's already been written to disk (and thus
                # is no longer in `self.issued`) or if it's safely completed
                # and just waiting in the `pending_write` buffer.
                if work_id not in self.issued or work_id in self.pending_write:
                    heapq.heappop(self.issued_heap)
                    continue

                content, input_offset, retry_count, issued_at = self.issued[work_id]

                # Skip stale heap entries whose timestamp doesn't match the
                # current issued_at. This happens when release_work() replaces
                # issued_at with ALWAYS_EXPIRED_TIMESTAMP and pushes a new heap
                # entry to match — the *original* (old_ts, work_id) entry is
                # still in the heap but no longer matches and must be discarded.
                if heap_ts != issued_at:
                    heapq.heappop(self.issued_heap)
                    continue

                # If we are here, the item is genuinely in-flight. Check if it has expired.
                if now - self.work_timeout > heap_ts:
                    heapq.heappop(self.issued_heap)

                    # Check if the item has exceeded its max retries.
                    if self.max_retries != -1 and retry_count >= self.max_retries:
                        logging.warning(f"Work item {work_id} exceeded max_retries ({self.max_retries}). Writing tombstone.")
                        
                        tombstone = {
                            "__ERROR__": {
                                "error": "max_retries_exceeded",
                                "work_id": work_id,
                                "original_content": content.strip()
                            }
                        }
                        # Use the non-locking internal method to complete the work,
                        # since we already hold the lock.
                        self._complete_work_batch([(work_id, json.dumps(tombstone))])
                        continue # Move to the next item in the heap.

                    # If not discarded, reissue the work. This will increment its retry count.
                    batch.append(self._track_issued_work(now, content, input_offset, work_id))
                    continue
                
                # The oldest item on the heap has not expired, so we can stop checking.
                break

            while len(batch) < batch_size:
                # get new work
                line = self.infile.readline()
                if not line:
                    break
                line = line.decode("utf-8")
                content = line.rstrip("\n")
                input_offset = self.infile.tell()
                batch.append(self._track_issued_work(now, content, input_offset))
        if batch:
            return batch
        return None


    def release_work(self, work_ids):
        """Release in-flight work items so they can be reissued immediately.

        Called when a worker job is preempted (e.g. SIGTERM) and wants to return
        its assigned work to the queue.

        For each released item we do two things with ALWAYS_EXPIRED_TIMESTAMP:

        1. Push (ALWAYS_EXPIRED_TIMESTAMP, work_id) onto issued_heap.
           Because issued_heap is a min-heap keyed by timestamp,
           get_work_batch() pops the smallest timestamps first and treats any
           entry where ``now - work_timeout > heap_ts`` as expired.  Since
           ALWAYS_EXPIRED_TIMESTAMP (epoch 0) is always far in the past, the
           entry is immediately eligible for reissue.

        2. Set the issued_at field in self.issued to the same
           ALWAYS_EXPIRED_TIMESTAMP value.  get_work_batch() performs lazy
           deletion: when it pops a heap entry whose timestamp doesn't match
           the current issued_at for that work_id, it discards the entry as
           stale.  By changing issued_at, the *original* heap entry (with the
           real timestamp from when the work was first dispatched) will be
           detected as stale and harmlessly skipped.

        This is safe because both writes happen under _state_lock, and it
        reuses the existing expired-work path in get_work_batch(): the
        ALWAYS_EXPIRED_TIMESTAMP entry trivially passes the expiry check
        (``now - work_timeout > heap_ts``), so _track_issued_work() is called
        to increment retry_count, record a fresh issued_at, and return the
        item in the next batch. The stale original heap entry is cleaned up
        lazily when get_work_batch() pops it and sees a timestamp mismatch
        (step 2 above).

        Returns the number of items actually released.
        """
        released = 0
        with self._measured_state_lock():
            for work_id in work_ids:
                if work_id in self.issued and work_id not in self.pending_write:
                    content, input_offset, retry_count, _ = self.issued[work_id]
                    self.issued[work_id] = (content, input_offset, retry_count, self.ALWAYS_EXPIRED_TIMESTAMP)
                    heapq.heappush(self.issued_heap, (self.ALWAYS_EXPIRED_TIMESTAMP, work_id))
                    released += 1
                    logging.info(f"Released work item {work_id} for immediate reissue.")
        return released

    def get_retry_metadata(self, work_id):
        with self._state_lock:
            if work_id not in self.issued:
                return 0, self.max_retries

            _, _, retry_count, _ = self.issued[work_id]
            return retry_count, self.max_retries

    def _track_issued_work(self, when, content, input_offset, work_id=None):
        if work_id is None:
            # This is brand new work.
            work_id = self.next_work_id
            self.next_work_id += 1
            retry_count = 0
            self.issued[work_id] = (content, input_offset, retry_count, when)
        else:
            # This is reissued work.
            self.expired_reissues += 1
            logging.info(f"Reissuing {work_id} after expiration ({self.expired_reissues=}).")
            assert(work_id in self.issued)
            _content, _input_offset, retry_count, _ = self.issued[work_id]
            retry_count += 1
            self.issued[work_id] = (_content, _input_offset, retry_count, when)

        heapq.heappush(self.issued_heap, (when, work_id))
        return work_id, content


    def _complete_work_batch(self, batch):
        """
        Internal work completion logic. Assumes the caller holds the state lock.
        """
        normalized = []
        for work_id, result in batch:
            if not isinstance(result, str):
                raise ValueError(f"Missing result for work item {work_id}")
            if result.endswith("\r\n"):
                result = result[:-2]
            elif result.endswith("\n"):
                result = result[:-1]
            if "\n" in result or "\r" in result:
                raise ValueError(f"Result for work item {work_id} contains a line break")
            normalized.append((work_id, result))

        for work_id, result in normalized:
            if work_id <= self.last_processed_work_id or work_id in self.pending_write:
                logging.warning(f"Duplicate completion for row {work_id}; discarding.")
            elif work_id not in self.issued:
                logging.warning(f"Completion for row {work_id} not issued; discarding.")
            else:
                self.pending_write[work_id] = result
        self._flush_pending_writes()
            
        now = time.time()
        if now - self.last_checkpoint_time >= self.checkpoint_interval:
            self._write_checkpoint()
            self.last_checkpoint_time = now
            lock_stats = self._snapshot_lock_stats(reset=True)
            logging.info(f"Checkpoint: last_processed_work_id={self.last_processed_work_id}, "
                         f"input_offset={self.input_offset}, output_offset={self.outfile.tell()}, "
                         f"issued={len(self.issued)}, pending={len(self.pending_write)}, "
                         f"heap_size={len(self.issued_heap)}, expired_reissues={self.expired_reissues}, "
                         f"lock_utilization_pct={lock_stats['utilization_pct']:.3f}, "
                         f"lock_acquires={lock_stats['acquires']}, "
                         f"lock_wait_avg_ms={lock_stats['wait_avg_ms']:.3f}, "
                         f"lock_wait_max_ms={lock_stats['wait_max_ms']:.3f}, "
                         f"lock_hold_avg_ms={lock_stats['hold_avg_ms']:.3f}, "
                         f"lock_hold_max_ms={lock_stats['hold_max_ms']:.3f}")

    def complete_work_batch(self, batch):
        """
        Public method for completing a batch of work. Acquires the lock before
        calling the internal implementation.
        """
        with self._measured_state_lock():
            self._complete_work_batch(batch)

    def get_lock_stats(self, reset=False):
        # Do not use _measured_state_lock() here: reading metrics should not
        # itself count as measured DataTracker work.
        with self._state_lock:
            return self._snapshot_lock_stats(reset=reset)


    def _flush_pending_writes(self):
        writes = []
        next_id = self.last_processed_work_id + 1
        while next_id in self.pending_write:
            result = self.pending_write.pop(next_id)
            self.last_processed_work_id = next_id
            
            _, self.input_offset, _, _ = self.issued[next_id]
            del self.issued[next_id]

            output = result + "\n"
            output = output.encode("utf-8")
            writes.append(output)

            next_id += 1

        if writes:
            self.outfile.write(b''.join(writes))
            self.outfile.flush()


    def _write_checkpoint(self):
        cp = {
            "last_processed_work_id": self.last_processed_work_id,
            "input_offset": self.input_offset,
            "output_offset": self.outfile.tell()
        }
        temp_path = self.checkpoint_path + ".tmp"
        with open(temp_path, "w") as f:
            json.dump(cp, f)
            f.flush()
            os.fsync(f.fileno())
        os.rename(temp_path, self.checkpoint_path)

    def close(self):
        with self._measured_state_lock():
            # Write a final checkpoint and log status before shutting down.
            self._write_checkpoint()
            lock_stats = self._snapshot_lock_stats()
            logging.info(f"Final checkpoint written: last_processed_work_id={self.last_processed_work_id}, "
                         f"input_offset={self.input_offset}, output_offset={self.outfile.tell()}, "
                         f"issued={len(self.issued)}, pending={len(self.pending_write)}, "
                         f"heap_size={len(self.issued_heap)}, expired_reissues={self.expired_reissues}, "
                         f"lock_utilization_pct={lock_stats['utilization_pct']:.3f}, "
                         f"lock_acquires={lock_stats['acquires']}, "
                         f"lock_wait_avg_ms={lock_stats['wait_avg_ms']:.3f}, "
                         f"lock_wait_max_ms={lock_stats['wait_max_ms']:.3f}, "
                         f"lock_hold_avg_ms={lock_stats['hold_avg_ms']:.3f}, "
                         f"lock_hold_max_ms={lock_stats['hold_max_ms']:.3f}")
            self.infile.close()
            self.outfile.close()
