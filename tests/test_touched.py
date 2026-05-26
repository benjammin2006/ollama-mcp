"""Unit tests for ollama_mcp.touched."""
from __future__ import annotations

import json
from pathlib import Path

from ollama_mcp.touched import format_touched, touched_files


def _write_jsonl(path: Path, entries: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")


def test_touched_files_empty(tmp_path):
    assert touched_files(tmp_path) == {}


def test_touched_files_joins_landing_with_dispatch(tmp_path):
    """Each landing should pull task_type + completion_tokens from the dispatch log."""
    _write_jsonl(tmp_path / "dispatch-log.jsonl", [
        {"call_id": "a", "task_type": "jsdoc", "completion_tokens": 80},
        {"call_id": "b", "task_type": "test-boilerplate", "completion_tokens": 220},
    ])
    _write_jsonl(tmp_path / "landing-log.jsonl", [
        {"ts": "2026-05-26T10:00:00.000Z", "call_id": "a", "file_paths": ["src/foo.js"]},
        {"ts": "2026-05-26T11:00:00.000Z", "call_id": "b",
         "file_paths": ["src/bar.test.js", "src/baz.test.js"]},
    ])

    by_file = touched_files(tmp_path)
    assert set(by_file.keys()) == {"src/foo.js", "src/bar.test.js", "src/baz.test.js"}
    assert by_file["src/foo.js"][0]["task_type"] == "jsdoc"
    assert by_file["src/foo.js"][0]["completion_tokens"] == 80
    assert by_file["src/bar.test.js"][0]["task_type"] == "test-boilerplate"


def test_touched_files_since_filter(tmp_path):
    """`since_ts` excludes landings strictly earlier."""
    _write_jsonl(tmp_path / "dispatch-log.jsonl", [
        {"call_id": "old", "task_type": "jsdoc", "completion_tokens": 10},
        {"call_id": "new", "task_type": "jsdoc", "completion_tokens": 20},
    ])
    _write_jsonl(tmp_path / "landing-log.jsonl", [
        {"ts": "2026-05-26T08:00:00.000Z", "call_id": "old", "file_paths": ["old.js"]},
        {"ts": "2026-05-26T12:00:00.000Z", "call_id": "new", "file_paths": ["new.js"]},
    ])

    recent = touched_files(tmp_path, since_ts="2026-05-26T10:00:00.000Z")
    assert "new.js" in recent
    assert "old.js" not in recent


def test_touched_files_multiple_landings_in_one_file(tmp_path):
    """Two dispatches into the same file produce two records under that file."""
    _write_jsonl(tmp_path / "dispatch-log.jsonl", [
        {"call_id": "a", "task_type": "jsdoc", "completion_tokens": 30},
        {"call_id": "b", "task_type": "jsdoc", "completion_tokens": 40},
    ])
    _write_jsonl(tmp_path / "landing-log.jsonl", [
        {"ts": "t1", "call_id": "a", "file_paths": ["src/utils.js"]},
        {"ts": "t2", "call_id": "b", "file_paths": ["src/utils.js"]},
    ])
    by_file = touched_files(tmp_path)
    assert len(by_file["src/utils.js"]) == 2
    assert {r["call_id"] for r in by_file["src/utils.js"]} == {"a", "b"}


def test_touched_files_handles_landing_with_missing_dispatch(tmp_path):
    """A landing whose call_id isn't in dispatch-log still shows up (with nulls)."""
    _write_jsonl(tmp_path / "landing-log.jsonl", [
        {"ts": "t", "call_id": "orphan", "file_paths": ["src/x.js"]},
    ])
    by_file = touched_files(tmp_path)
    assert "src/x.js" in by_file
    assert by_file["src/x.js"][0]["task_type"] is None
    assert by_file["src/x.js"][0]["completion_tokens"] is None


def test_touched_files_skips_entries_without_call_id(tmp_path):
    _write_jsonl(tmp_path / "landing-log.jsonl", [
        {"ts": "t", "file_paths": ["src/x.js"]},  # no call_id
        {"ts": "t", "call_id": "ok", "file_paths": ["src/y.js"]},
    ])
    by_file = touched_files(tmp_path)
    assert by_file == {"src/y.js": [{"call_id": "ok", "ts": "t", "task_type": None, "completion_tokens": None}]}


# -------- format_touched ---------------------------------------------------

def test_format_touched_empty():
    assert "no files touched" in format_touched({})


def test_format_touched_renders_records():
    by_file = {
        "src/foo.js": [
            {"call_id": "abc", "ts": "2026-05-26T10:00:00.000Z",
             "task_type": "jsdoc", "completion_tokens": 80},
        ],
    }
    out = format_touched(by_file)
    assert "src/foo.js" in out
    assert "call_id=abc" in out
    assert "task_type=jsdoc" in out
    assert "tokens=80" in out
