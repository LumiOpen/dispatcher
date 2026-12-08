"""
Dispatcher tasks for the SFT pipeline's file hand-off (see sft-pipeline/).

The pipeline exports requests with
    sft-pipeline run-stage <stage> --config CFG --dump-requests requests.jsonl
where every line is {"prompt_id": ..., "messages": [...]}. Point a dispatcher
server at that file, run workers with one of the tasks below, and import the
server's output file with --import-responses.

Each task makes one chat call and returns only
    {"prompt_id", "response", "finish_reason"}
— not a copy of the request — so the output stays small, and the pipeline
can reject truncated generations. Failures raise TaskFailed; the resulting
__ERROR__ lines (and server tombstones) are recognised by the importer, and
those items are exported again on the next --dump-requests.

Generation parameters live in GEN_PARAMS, as for the other tasks in this
directory. The defaults mirror the pipeline's config defaults; edit them to
match your model.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Generator, List, Union

from dispatcher.taskmanager.backend.request import Request, Response
from dispatcher.taskmanager.task import TaskFailed
from dispatcher.taskmanager.task.base import GeneratorTask

__all__ = ["SFTChatTask", "TeacherTask", "AnnotationTask", "JudgeTask"]

logger = logging.getLogger(__name__)


class SFTChatTask(GeneratorTask):
    """One chat completion per hand-off request."""

    GEN_PARAMS: Dict[str, Any] = {"temperature": 0.7, "top_p": 0.95, "max_tokens": 4096}

    def task_generator(self) -> Generator[Union[Request, List[Request]], Any, Dict[str, Any]]:
        pid = self.data.get("prompt_id")
        messages = self.data.get("messages")
        if not pid or not isinstance(messages, list):
            raise TaskFailed("request needs prompt_id and messages", error_type="invalid_request")

        resp: Response = yield Request({"messages": messages, **self.GEN_PARAMS})
        if not resp.is_success:
            raise TaskFailed(f"backend request failed: {resp.error}",
                             error_type="response_generation_error")
        text = resp.get_text()
        if text is None:
            raise TaskFailed("backend response had no text", error_type="response_parsing_error")
        try:
            finish_reason = resp.content["choices"][0].get("finish_reason")
        except (KeyError, IndexError, TypeError):
            finish_reason = None
        return {"prompt_id": pid, "response": text, "finish_reason": finish_reason}


class TeacherTask(SFTChatTask):
    """Stage 5 teacher responses (thinking model; reasoning kept in the text).

    Matches the settings used for the production Stage 5 run: thinking on, and
    special tokens kept so stage5_inference.delimiters can split reasoning.
    """

    GEN_PARAMS = {
        "temperature": 0.8,
        "top_p": 0.95,
        "max_tokens": 32768,
        "extra_body": {
            "chat_template_kwargs": {"enable_thinking": True},
            "skip_special_tokens": False,
        },
    }


class AnnotationTask(SFTChatTask):
    """Stage 3 prompt annotation (stage3_cluster.annotation_* defaults)."""

    GEN_PARAMS = {"temperature": 0.2, "max_tokens": 1024}


class JudgeTask(SFTChatTask):
    """Stage 6 LLM judge (stage6_filter.llm_judge defaults: greedy, 512 tokens)."""

    GEN_PARAMS = {"temperature": 0.0, "max_tokens": 512}
