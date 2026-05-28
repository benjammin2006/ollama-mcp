"""Unit tests for ollama_mcp.server.

The tests target the underscore-prefixed pure functions (_do_generate,
_do_list_models, _do_log_outcome) directly — these are the testable layer;
the @mcp.tool() wrappers just call them.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest

from ollama_mcp.server import (
    MAX_TOKENS_HARD_CAP,
    _do_generate,
    _do_list_models,
    _do_log_outcome,
    _do_record_landing,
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


def _gen_kwargs(tmp_path: Path, **overrides):
    """Common kwargs for _do_generate tests — directs the log to tmp_path."""
    base = dict(
        prompt="hi",
        system=None,
        model=None,
        max_tokens=100,
        temperature=0.2,
        num_ctx=None,
        strip_code_fences=True,
        task_type=None,
        _log_path=tmp_path / "dispatch.jsonl",
        _now=lambda: "2026-05-26T12:00:00.000Z",
        _uuid=lambda: "test-uuid-1234",
    )
    base.update(overrides)
    return base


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


# -------- _do_generate: critical minimal-output contract ------------------

def test_local_generate_excludes_context(tmp_path):
    """CRITICAL: result must NOT include the raw `context` token-ID array.

    Load-bearing test: if the tool result carries Ollama's `context` array
    into Claude's window, the dispatch hands back the exact token savings it
    was meant to create.
    """
    huge_context = list(range(5000))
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
        **_gen_kwargs(tmp_path,
                      _client_factory=_fake_client_factory(post_payload=fake_response))
    )

    # Absence of bloat
    assert "context" not in result
    assert "total_duration" not in result
    assert "load_duration" not in result
    assert "prompt_eval_duration" not in result
    assert "eval_duration" not in result
    assert "done" not in result

    # Presence of the five-key contract (call_id added in v0.2)
    assert set(result.keys()) == {"text", "model", "completion_tokens", "latency_ms", "call_id"}

    # Size bound — entire result serializes to a small JSON payload
    assert len(json.dumps(result)) < 500


def test_local_generate_returns_call_id(tmp_path):
    """Result includes a call_id (string) that callers pass to local_log_outcome."""
    fake_response = {"response": "x", "model": "m", "eval_count": 1}
    result = _do_generate(
        **_gen_kwargs(tmp_path,
                      _client_factory=_fake_client_factory(post_payload=fake_response))
    )
    assert "call_id" in result
    assert isinstance(result["call_id"], str)
    assert result["call_id"]  # not empty


def test_local_generate_fails_loud_on_unreachable(tmp_path):
    """When Ollama is unreachable, raise RuntimeError — never fake success.
    Also must NOT write to the dispatch log (no successful call to record)."""
    log_path = tmp_path / "dispatch.jsonl"
    with pytest.raises(RuntimeError, match="Ollama dispatch failed"):
        _do_generate(
            **_gen_kwargs(tmp_path,
                          _log_path=log_path,
                          _client_factory=_fake_client_factory(
                              raise_on=httpx.ConnectError("unreachable")))
        )
    assert not log_path.exists(), "failed dispatch should not write to log"


def test_local_generate_strips_fences_by_default(tmp_path):
    fake_response = {
        "response": "```python\ndef foo():\n    return 1\n```",
        "model": "qwen2.5-coder:14b-instruct",
        "eval_count": 5,
    }
    result = _do_generate(
        **_gen_kwargs(tmp_path,
                      prompt="write foo",
                      _client_factory=_fake_client_factory(post_payload=fake_response))
    )
    assert result["text"] == "def foo():\n    return 1"


def test_local_generate_keeps_fences_when_disabled(tmp_path):
    fenced = "```python\ndef foo():\n    return 1\n```"
    fake_response = {"response": fenced, "model": "m", "eval_count": 5}
    result = _do_generate(
        **_gen_kwargs(tmp_path,
                      prompt="write foo",
                      strip_code_fences=False,
                      _client_factory=_fake_client_factory(post_payload=fake_response))
    )
    assert result["text"] == fenced


def test_local_generate_caps_max_tokens(tmp_path):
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

    _do_generate(**_gen_kwargs(tmp_path, max_tokens=5000, _client_factory=factory))
    assert captured_body["options"]["num_predict"] == MAX_TOKENS_HARD_CAP


def test_local_generate_passes_num_ctx_explicitly(tmp_path):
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

    _do_generate(**_gen_kwargs(tmp_path, _client_factory=factory))
    assert "num_ctx" in captured_body["options"]
    assert captured_body["options"]["num_ctx"] == 8192

    _do_generate(**_gen_kwargs(tmp_path, num_ctx=16384, _client_factory=factory))
    assert captured_body["options"]["num_ctx"] == 16384


# -------- _do_generate: vision input (images) -----------------------------

def test_local_generate_omits_images_by_default(tmp_path):
    """No `images` key in the request body when caller omits it.

    The Ollama text models reject requests carrying an empty `images` list on
    some versions, so the absence must be exact (not `[]`).
    """
    captured_body = {}

    @contextmanager
    def factory(*args, **kwargs):
        client = MagicMock()

        def fake_post(url, json=None):
            captured_body.update(json)
            return FakeResponse({"response": "ok", "model": "m", "eval_count": 1})

        client.post.side_effect = fake_post
        yield client

    _do_generate(**_gen_kwargs(tmp_path, _client_factory=factory))
    assert "images" not in captured_body


def test_local_generate_passes_images_through(tmp_path):
    """When `images` is provided, it appears verbatim in the body."""
    captured_body = {}

    @contextmanager
    def factory(*args, **kwargs):
        client = MagicMock()

        def fake_post(url, json=None):
            captured_body.update(json)
            return FakeResponse({"response": "a cat", "model": "qwen2.5vl:7b", "eval_count": 2})

        client.post.side_effect = fake_post
        yield client

    fake_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
    result = _do_generate(
        **_gen_kwargs(tmp_path,
                      prompt="describe",
                      images=[fake_b64],
                      _client_factory=factory)
    )
    assert captured_body["images"] == [fake_b64]
    assert result["text"] == "a cat"


def test_local_generate_passes_multiple_images(tmp_path):
    """Multiple base64 images are passed through in order."""
    captured_body = {}

    @contextmanager
    def factory(*args, **kwargs):
        client = MagicMock()

        def fake_post(url, json=None):
            captured_body.update(json)
            return FakeResponse({"response": "ok", "model": "m", "eval_count": 1})

        client.post.side_effect = fake_post
        yield client

    imgs = ["AAA", "BBB", "CCC"]
    _do_generate(
        **_gen_kwargs(tmp_path, prompt="compare", images=imgs, _client_factory=factory)
    )
    assert captured_body["images"] == imgs


def test_local_generate_empty_images_list_omits_key(tmp_path):
    """Treat empty list the same as None — no `images` key in body.

    Defensive against callers who default to `[]` rather than None.
    """
    captured_body = {}

    @contextmanager
    def factory(*args, **kwargs):
        client = MagicMock()

        def fake_post(url, json=None):
            captured_body.update(json)
            return FakeResponse({"response": "ok", "model": "m", "eval_count": 1})

        client.post.side_effect = fake_post
        yield client

    _do_generate(**_gen_kwargs(tmp_path, images=[], _client_factory=factory))
    assert "images" not in captured_body


# -------- _do_generate: instrumentation (Phase 3) -------------------------

def test_local_generate_writes_dispatch_log(tmp_path):
    """Every successful dispatch appends one line to the dispatch log."""
    log_path = tmp_path / "dispatch.jsonl"
    fake_response = {
        "response": "ok", "model": "qwen2.5-coder:14b-instruct",
        "eval_count": 42, "prompt_eval_count": 100,
    }
    result = _do_generate(
        **_gen_kwargs(tmp_path,
                      _log_path=log_path,
                      task_type="jsdoc",
                      _client_factory=_fake_client_factory(post_payload=fake_response))
    )

    assert log_path.exists()
    lines = log_path.read_text().strip().splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])

    assert entry["call_id"] == result["call_id"]
    assert entry["task_type"] == "jsdoc"
    assert entry["model"] == "qwen2.5-coder:14b-instruct"
    assert entry["num_ctx"] == 8192
    assert entry["prompt_tokens"] == 100
    assert entry["completion_tokens"] == 42
    assert "latency_ms" in entry
    assert "ts" in entry


def test_local_generate_log_appends_not_truncates(tmp_path):
    """Multiple dispatches append to the same file."""
    log_path = tmp_path / "dispatch.jsonl"
    fake_response = {"response": "ok", "model": "m", "eval_count": 1}

    uuids = iter(["id-1", "id-2", "id-3"])
    for _ in range(3):
        _do_generate(
            **_gen_kwargs(tmp_path,
                          _log_path=log_path,
                          _uuid=lambda u=next(uuids): u,
                          _client_factory=_fake_client_factory(post_payload=fake_response))
        )

    lines = log_path.read_text().strip().splitlines()
    assert len(lines) == 3
    ids = [json.loads(line)["call_id"] for line in lines]
    assert ids == ["id-1", "id-2", "id-3"]


def test_local_generate_unspecified_task_type_logs_none(tmp_path):
    """If caller omits task_type, the log entry's task_type is null (JSON)."""
    log_path = tmp_path / "dispatch.jsonl"
    fake_response = {"response": "ok", "model": "m", "eval_count": 1}
    _do_generate(
        **_gen_kwargs(tmp_path,
                      _log_path=log_path,
                      _client_factory=_fake_client_factory(post_payload=fake_response))
    )
    entry = json.loads(log_path.read_text().strip())
    assert entry["task_type"] is None


# -------- _do_list_models -------------------------------------------------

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
    assert "size" not in json.dumps(result)
    assert "digest" not in json.dumps(result)


def test_local_models_fails_loud_on_unreachable():
    with pytest.raises(RuntimeError, match="Ollama health check failed"):
        _do_list_models(
            _client_factory=_fake_client_factory(raise_on=httpx.ConnectError("down"))
        )


# -------- _do_log_outcome -------------------------------------------------

def test_log_outcome_appends_entry(tmp_path):
    log_path = tmp_path / "outcome.jsonl"
    result = _do_log_outcome(
        "abc-123", True, "validation passed",
        _log_path=log_path, _now=lambda: "2026-05-26T12:00:00.000Z",
    )
    assert result == {"ok": True, "call_id": "abc-123"}
    entry = json.loads(log_path.read_text().strip())
    assert entry == {
        "ts": "2026-05-26T12:00:00.000Z",
        "call_id": "abc-123",
        "accepted": True,
        "note": "validation passed",
    }


def test_log_outcome_rejected_with_no_note(tmp_path):
    log_path = tmp_path / "outcome.jsonl"
    _do_log_outcome(
        "xyz", False, None,
        _log_path=log_path, _now=lambda: "2026-05-26T12:00:00.000Z",
    )
    entry = json.loads(log_path.read_text().strip())
    assert entry["accepted"] is False
    assert entry["note"] is None


def test_log_outcome_coerces_truthy_to_bool(tmp_path):
    """`accepted` should always serialize as a JSON bool, never 1 / 0 / 'yes'."""
    log_path = tmp_path / "outcome.jsonl"
    _do_log_outcome(
        "x", 1, None,  # type: ignore[arg-type] — simulating accidental int
        _log_path=log_path, _now=lambda: "t",
    )
    entry = json.loads(log_path.read_text().strip())
    assert entry["accepted"] is True
    assert isinstance(entry["accepted"], bool)


# -------- _do_record_landing (Phase 4) -----------------------------------

def test_record_landing_appends_entry(tmp_path):
    log_path = tmp_path / "landing.jsonl"
    result = _do_record_landing(
        "abc-123", ["src/foo.js", "src/bar.js"],
        _log_path=log_path, _now=lambda: "2026-05-26T12:00:00.000Z",
    )
    assert result == {
        "ok": True,
        "call_id": "abc-123",
        "file_paths": ["src/foo.js", "src/bar.js"],
    }
    entry = json.loads(log_path.read_text().strip())
    assert entry == {
        "ts": "2026-05-26T12:00:00.000Z",
        "call_id": "abc-123",
        "file_paths": ["src/foo.js", "src/bar.js"],
    }


def test_record_landing_coerces_paths_to_str(tmp_path):
    """Accept Path objects, store as strings (consistent with JSON serialization)."""
    log_path = tmp_path / "landing.jsonl"
    _do_record_landing(
        "xyz", [Path("/tmp/a.py"), Path("rel/b.py")],
        _log_path=log_path, _now=lambda: "t",
    )
    entry = json.loads(log_path.read_text().strip())
    assert entry["file_paths"] == ["/tmp/a.py", "rel/b.py"]


def test_record_landing_appends_not_truncates(tmp_path):
    log_path = tmp_path / "landing.jsonl"
    _do_record_landing("a", ["x.py"], _log_path=log_path, _now=lambda: "t1")
    _do_record_landing("b", ["y.py", "z.py"], _log_path=log_path, _now=lambda: "t2")
    lines = log_path.read_text().strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["call_id"] == "a"
    assert json.loads(lines[1])["file_paths"] == ["y.py", "z.py"]
