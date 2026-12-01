"""Stage 5 openai_api mode: one request, with server-specific extra_body fields."""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

from sft_pipeline.config import GenerationConfig, Stage5Config
from sft_pipeline.stages.stage5_inference import _infer_one


class _FakeCompletions:
    def __init__(self):
        self.kwargs = None

    async def create(self, **kwargs):
        self.kwargs = kwargs
        msg = SimpleNamespace(content="<|channel>thought\nwhy<channel|>42")
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")])


def _client():
    completions = _FakeCompletions()
    return SimpleNamespace(chat=SimpleNamespace(completions=completions)), completions


def _run(extra_body):
    client, completions = _client()
    rec = asyncio.run(_infer_one(
        client, "teacher", {"prompt_id": "p0", "prompt": "Q?"}, asyncio.Semaphore(1),
        GenerationConfig(n_candidates=1), [0, 0, time.time()], 1, extra_body,
    ))
    return rec, completions.kwargs


def test_extra_body_is_sent():
    body = {"chat_template_kwargs": {"enable_thinking": True}, "skip_special_tokens": False}
    rec, kwargs = _run(body)
    assert kwargs["extra_body"] == body
    assert rec["response"] == "<|channel>thought\nwhy<channel|>42"


def test_no_extra_body_by_default():
    assert Stage5Config().extra_body == {}
    _, kwargs = _run({})
    assert kwargs["extra_body"] is None
