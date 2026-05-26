"""Unit tests for ollama_mcp.server.

The tests target the underscore-prefixed pure functions (_do_generate,
_do_list_models) directly — these are the testable layer; the @mcp.tool()
wrappers just call them.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from unittest.mock import MagicMock

import httpx
import pytest

from ollama_mcp.server import (
    MAX_TOKENS_HARD_CAP,
    _do_generate,
    _do_list_models,
    strip_fences,
)


# -------- fakes ------------------------------------------------------------

class FakeResponse:
    def __init__(self, payload: dict):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def _fake_client_factory(post_payload=None, get_payload=None, raise_on=None):
    """Build a fake httpx.Client.

    `raise_on` should be an httpx.HTTPError subclass to raise on the post/get
    call (simulates Ollama down).
    """
    @contextmanager
    def factory(*args, **kwargs):
        client = MagicMock()
        if raise_on is not None:
            client.post.side_effect = raise_on
            client.get.side_effect = raise_on
        else:
            if post_payload is not None:
                client.post.return_value = FakeResponse(post_payload)
            if get_payload is not None:
                client.get.return_value = FakeResponse(get_payload)
        yield client
    return factory


# -------- strip_fences ----------------------------------------------------

def test_strip_fences_python():
    text = "```python\ndef foo():\n    return 1\n```"
    assert strip_fences(text) == "def foo():\n    return 1"


def test_strip_fences_unlabeled():
    text = "```\nplain block\n```"
    assert strip_fences(text) == "plain block"


def test_strip_fences_with_whitespace():
    text = "  \n```js\nconst x = 1;\n```\n  "
    assert strip_fences(text) == "const x = 1;"


def test_strip_fences_no_fence():
    assert strip_fences("just text") == "just text"


def test_strip_fences_partial_fence_left_alone():
    """Don't strip if fences are inline rather than wrapping the whole text."""
    text = "Here is code: ```python\nfoo()\n``` end."
    assert strip_fences(text) == text


# -------- _do_generate: the critical minimal-output contract --------------

def test_local_generate_excludes_context():
    """CRITICAL: result must NOT include the raw `context` token-ID array.

    This is the load-bearing test for the whole project — if the tool result
    carries Ollama's `context` array into Claude's window, the dispatch hands
    back the exact token savings it was meant to create.
    """
    huge_context = list(range(5000))  # simulate a real token-ID array
    fake_response = {
        "response": "hello world",
        "model": "qwen2.5-coder:14b-instruct",
        "context": huge_context,
        "eval_count": 3,
        "prompt_eval_count": 10,
        "total_duration": 1_234_567_890,
        "load_duration": 100_000_000,
        "prompt_eval_duration": 200_000_000,
        "eval_duration": 300_000_000,
        "done": True,
    }
    result = _do_generate(
        prompt="hi",
        system=None,
        model=None,
        max_tokens=100,
        temperature=0.2,
        num_ctx=None,
        strip_code_fences=True,
        _client_factory=_fake_client_factory(post_payload=fake_response),
    )

    # Absence of bloat
    assert "context" not in result
    assert "total_duration" not in result
    assert "load_duration" not in result
    assert "prompt_eval_duration" not in result
    assert "eval_duration" not in result
    assert "done" not in result

    # Presence of the four-key contract
    assert set(result.keys()) == {"text", "model", "completion_tokens", "latency_ms"}

    # Size bound — entire result serializes to a small JSON payload
    assert len(json.dumps(result)) < 500


def test_local_generate_fails_loud_on_unreachable():
    """When Ollama is unreachable, raise RuntimeError — never fake success."""
    with pytest.raises(RuntimeError, match="Ollama dispatch failed"):
        _do_generate(
            prompt="hi",
            system=None,
            model=None,
            max_tokens=100,
            temperature=0.2,
            num_ctx=None,
            strip_code_fences=True,
            _client_factory=_fake_client_factory(
                raise_on=httpx.ConnectError("unreachable")
            ),
        )


def test_local_generate_strips_fences_by_default():
    fake_response = {
        "response": "```python\ndef foo():\n    return 1\n```",
        "model": "qwen2.5-coder:14b-instruct",
        "eval_count": 5,
    }
    result = _do_generate(
        prompt="write foo",
        system=None,
        model=None,
        max_tokens=100,
        temperature=0.2,
        num_ctx=None,
        strip_code_fences=True,
        _client_factory=_fake_client_factory(post_payload=fake_response),
    )
    assert result["text"] == "def foo():\n    return 1"


def test_local_generate_keeps_fences_when_disabled():
    fenced = "```python\ndef foo():\n    return 1\n```"
    fake_response = {"response": fenced, "model": "m", "eval_count": 5}
    result = _do_generate(
        prompt="write foo",
        system=None,
        model=None,
        max_tokens=100,
        temperature=0.2,
        num_ctx=None,
        strip_code_fences=False,
        _client_factory=_fake_client_factory(post_payload=fake_response),
    )
    assert result["text"] == fenced


def test_local_generate_caps_max_tokens():
    """max_tokens > MAX_TOKENS_HARD_CAP gets clamped before dispatch."""
    captured_body = {}

    @contextmanager
    def factory(*args, **kwargs):
        client = MagicMock()

        def fake_post(url, json=None):
            captured_body.update(json)
            return FakeResponse({"response": "ok", "model": "m", "eval_count": 1})

        client.post.side_effect = fake_post
        yield client

    _do_generate(
        prompt="hi",
        system=None,
        model=None,
        max_tokens=5000,  # way over the cap
        temperature=0.2,
        num_ctx=None,
        strip_code_fences=True,
        _client_factory=factory,
    )
    assert captured_body["options"]["num_predict"] == MAX_TOKENS_HARD_CAP


def test_local_generate_passes_num_ctx_explicitly():
    """num_ctx must always be in options — Ollama default 2048 silently truncates."""
    captured_body = {}

    @contextmanager
    def factory(*args, **kwargs):
        client = MagicMock()

        def fake_post(url, json=None):
            captured_body.update(json)
            return FakeResponse({"response": "ok", "model": "m", "eval_count": 1})

        client.post.side_effect = fake_post
        yield client

    # Default
    _do_generate(
        prompt="hi", system=None, model=None, max_tokens=100, temperature=0.2,
        num_ctx=None, strip_code_fences=True, _client_factory=factory,
    )
    assert "num_ctx" in captured_body["options"]
    assert captured_body["options"]["num_ctx"] == 8192  # OLLAMA_DEFAULT_NUM_CTX

    # Explicit
    _do_generate(
        prompt="hi", system=None, model=None, max_tokens=100, temperature=0.2,
        num_ctx=16384, strip_code_fences=True, _client_factory=factory,
    )
    assert captured_body["options"]["num_ctx"] == 16384


# -------- _do_list_models ------------------------------------------------

def test_local_models_returns_minimal_shape():
    fake_response = {
        "models": [
            {"name": "qwen2.5-coder:14b-instruct", "size": 9_000_000_000, "digest": "abc"},
            {"name": "qwen2.5-coder:32b-instruct", "size": 20_000_000_000, "digest": "def"},
        ]
    }
    result = _do_list_models(_client_factory=_fake_client_factory(get_payload=fake_response))
    assert set(result.keys()) == {"base_url", "default_model", "models"}
    assert result["models"] == [
        "qwen2.5-coder:14b-instruct",
        "qwen2.5-coder:32b-instruct",
    ]
    # No `size` / `digest` / etc. bloat in the returned payload
    assert "size" not in json.dumps(result)
    assert "digest" not in json.dumps(result)


def test_local_models_fails_loud_on_unreachable():
    with pytest.raises(RuntimeError, match="Ollama health check failed"):
        _do_list_models(
            _client_factory=_fake_client_factory(raise_on=httpx.ConnectError("down"))
        )
