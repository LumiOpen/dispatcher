"""
File hand-off to an external batch-inference system (e.g. dispatcher).

Stages that call a model can export their pending requests to a JSONL file,
have them answered elsewhere, and import the answers back:

    sft-pipeline run-stage <stage> --config cfg.yaml --dump-requests  requests.jsonl
    # ... run dispatcher (or any batch system) over requests.jsonl ...
    sft-pipeline run-stage <stage> --config cfg.yaml --import-responses responses.jsonl

Request lines (one per item) use the format dispatcher's ``InferenceTask``
reads directly::

    {"prompt_id": "sha256:...", "messages": [{"role": "user", "content": "..."}]}

Response lines need ``prompt_id`` and ``response`` (the model's text). Any
other fields — e.g. the copy of the request that ``InferenceTask`` echoes
back — are ignored, except ``finish_reason`` and ``reasoning_content`` /
``reasoning`` when present. Dispatcher failure lines are recognised and
reported as failures rather than crashing the import:

    {"__ERROR__": {"error": ..., "task_data": {...}}}                 # TaskFailed
    {"__ERROR__": {"error": "max_retries_exceeded", "original_content": "..."}}  # tombstone
    {..., "task_metadata": {"success": false, "error": ...}}          # build_result(success=False)

Contract that makes the loop safe to repeat: a dump writes only items that
are still pending, and an import skips items that are already done. Failed
or missing items simply stay pending and go into the next dump.

This module has no third-party dependencies.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

logger = logging.getLogger(__name__)


class HandoffPending(RuntimeError):
    """A stage cannot complete until its handed-off requests are answered.

    Not a failure: the CLI prints the message (which says what to run next)
    and exits with status 2, without marking the stage failed.
    """


@dataclass
class HandoffResponse:
    """One parsed response line."""
    prompt_id: str | None
    response: str | None = None        # model text; None on failure
    error: str | None = None           # set when the line reports a failure
    finish_reason: str | None = None
    reasoning: str | None = None       # separate reasoning trace, if the server returned one
    line_no: int = 0

    @property
    def ok(self) -> bool:
        return self.error is None and self.response is not None


def write_requests(path: str | Path, requests: Iterable[dict]) -> int:
    """Write request dicts to ``path`` as JSONL (atomically). Returns the count.

    Each request must have ``prompt_id`` and ``messages``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    n = 0
    with tmp.open("w", encoding="utf-8") as fh:
        for req in requests:
            if not req.get("prompt_id") or not isinstance(req.get("messages"), list):
                raise ValueError("hand-off request needs 'prompt_id' and a 'messages' list")
            fh.write(json.dumps(req, ensure_ascii=False) + "\n")
            n += 1
            if n % 100_000 == 0:
                logger.info("hand-off: %d requests written ...", n)
    os.replace(tmp, path)
    logger.info("hand-off: wrote %d requests to %s", n, path)
    return n


def _response_files(path: str | Path) -> list[Path]:
    """A file, or every ``*.jsonl`` in a directory (sorted)."""
    p = Path(path)
    if p.is_dir():
        files = sorted(p.glob("*.jsonl"))
        if not files:
            raise FileNotFoundError(f"no *.jsonl files in {p}")
        return files
    if not p.exists():
        raise FileNotFoundError(p)
    return [p]


def _pid_from_error(err: dict) -> str | None:
    data = err.get("task_data")
    if isinstance(data, dict) and data.get("prompt_id"):
        return data["prompt_id"]
    original = err.get("original_content")
    if isinstance(original, str):
        try:
            obj = json.loads(original)
        except json.JSONDecodeError:
            return None
        if isinstance(obj, dict):
            return obj.get("prompt_id")
    return None


def parse_response_line(obj: dict, line_no: int = 0) -> HandoffResponse:
    """Interpret one decoded response line."""
    if not isinstance(obj, dict):
        return HandoffResponse(None, error="response line is not a JSON object", line_no=line_no)

    err = obj.get("__ERROR__")
    if isinstance(err, dict):
        msg = err.get("error") or "error"
        if err.get("message"):
            msg = f"{msg}: {err['message']}"
        return HandoffResponse(_pid_from_error(err), error=str(msg), line_no=line_no)

    pid = obj.get("prompt_id")
    meta = obj.get("task_metadata")
    if isinstance(meta, dict) and meta.get("success") is False:
        msg = meta.get("error_type") or meta.get("error") or "task reported success=false"
        return HandoffResponse(pid, error=str(msg), line_no=line_no)
    if pid is None:
        # e.g. dispatcher's "Failed to parse JSON" result, which has no id.
        return HandoffResponse(None, error=str(obj.get("error") or "missing prompt_id"),
                               line_no=line_no)
    if "response" not in obj:
        return HandoffResponse(pid, error="missing 'response' field", line_no=line_no)

    raw = obj["response"]
    if raw is None:
        return HandoffResponse(pid, error="null response", line_no=line_no)
    # Some exporters store an already-parsed JSON answer; keep it as text.
    text = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
    reasoning = obj.get("reasoning_content") or obj.get("reasoning")
    return HandoffResponse(
        pid, response=text,
        finish_reason=obj.get("finish_reason"),
        reasoning=reasoning if isinstance(reasoning, str) and reasoning.strip() else None,
        line_no=line_no,
    )


def iter_responses(path: str | Path) -> Iterator[HandoffResponse]:
    """Yield parsed responses from a file or a directory of ``*.jsonl`` files.

    Lines that are not valid JSON are reported as failures without an id.
    """
    for f in _response_files(path):
        with f.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    yield HandoffResponse(None, error=f"{f.name}:{line_no}: invalid JSON ({exc})",
                                          line_no=line_no)
                    continue
                yield parse_response_line(obj, line_no)


class ImportStats:
    """Counters every import reports in the same way."""

    def __init__(self, stage: str):
        self.stage = stage
        self.imported = 0
        self.already_done = 0
        self.failed = 0
        self.unknown = 0
        self.unattributed = 0
        self.skipped = 0
        self.errors: dict[str, int] = {}

    def fail(self, error: str) -> None:
        self.failed += 1
        key = error.split(":", 1)[0][:80]
        self.errors[key] = self.errors.get(key, 0) + 1

    def log(self, still_pending: int | None = None) -> None:
        logger.info(
            "%s hand-off import: %d imported, %d already done, %d failed, "
            "%d unknown prompt_id, %d failure lines without prompt_id",
            self.stage, self.imported, self.already_done, self.failed,
            self.unknown, self.unattributed,
        )
        if self.errors:
            logger.info("%s hand-off failures by type: %s", self.stage,
                        ", ".join(f"{k}={v}" for k, v in sorted(self.errors.items())))
        if self.skipped:
            logger.warning("%s: %d failed item(s) marked skipped (--skip-failed); they will "
                           "not be exported again and have no output.", self.stage, self.skipped)
        if still_pending:
            logger.warning(
                "%s: %d item(s) still pending. Run --dump-requests again to export "
                "only those, answer them, and import again.", self.stage, still_pending,
            )
