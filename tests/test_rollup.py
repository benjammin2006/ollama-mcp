"""Unit tests for ollama_mcp.rollup."""
from __future__ import annotations

import json
from pathlib import Path

from ollama_mcp.rollup import format_rollup, load_jsonl, rollup


def _write_jsonl(path: Path, entries: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")


# -------- load_jsonl ------------------------------------------------------

def test_load_jsonl_missing_file_returns_empty(tmp_path):
    assert load_jsonl(tmp_path / "nope.jsonl") == []


def test_load_jsonl_skips_malformed_lines(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"ok": true}\nnot json\n{"also": "ok"}\n\n')
    entries = load_jsonl(path)
    assert entries == [{"ok": True}, {"also": "ok"}]


# -------- rollup ----------------------------------------------------------

def test_rollup_empty_dir(tmp_path):
    """Missing logs → no task-type stats, no orphans."""
    result = rollup(tmp_path)
    orphans = result.pop("_orphan_outcomes")
    assert result == {}
    assert orphans == 0


def test_rollup_joins_by_call_id(tmp_path):
    _write_jsonl(tmp_path / "dispatch-log.jsonl", [
        {"call_id": "a", "task_type": "jsdoc", "completion_tokens": 100, "latency_ms": 1000},
        {"call_id": "b", "task_type": "jsdoc", "completion_tokens": 200, "latency_ms": 2000},
        {"call_id": "c", "task_type": "prose", "completion_tokens": 150, "latency_ms": 1500},
    ])
    _write_jsonl(tmp_path / "outcome-log.jsonl", [
        {"call_id": "a", "accepted": True},
        {"call_id": "b", "accepted": False},
        # c unjudged
    ])

    stats = rollup(tmp_path)
    assert stats["_orphan_outcomes"] == 0

    jsdoc = stats["jsdoc"]
    assert jsdoc["calls"] == 2
    assert jsdoc["accepted"] == 1
    assert jsdoc["rejected"] == 1
    assert jsdoc["unjudged"] == 0
    assert jsdoc["accept_rate"] == 0.5
    assert jsdoc["total_completion_tokens"] == 300
    assert jsdoc["avg_completion_tokens"] == 150
    assert jsdoc["total_latency_ms"] == 3000
    assert jsdoc["avg_latency_ms"] == 1500

    prose = stats["prose"]
    assert prose["calls"] == 1
    assert prose["accepted"] == 0
    assert prose["rejected"] == 0
    assert prose["unjudged"] == 1
    assert prose["accept_rate"] is None  # nothing judged yet


def test_rollup_unspecified_task_type(tmp_path):
    """task_type=null dispatches roll up under 'unspecified'."""
    _write_jsonl(tmp_path / "dispatch-log.jsonl", [
        {"call_id": "a", "task_type": None, "completion_tokens": 50, "latency_ms": 500},
    ])
    stats = rollup(tmp_path)
    assert "unspecified" in stats
    assert stats["unspecified"]["calls"] == 1


def test_rollup_reports_orphan_outcomes(tmp_path):
    """Outcomes whose call_id never appears in the dispatch log are flagged."""
    _write_jsonl(tmp_path / "dispatch-log.jsonl", [
        {"call_id": "real", "task_type": "jsdoc", "completion_tokens": 10, "latency_ms": 100},
    ])
    _write_jsonl(tmp_path / "outcome-log.jsonl", [
        {"call_id": "real", "accepted": True},
        {"call_id": "ghost1", "accepted": True},
        {"call_id": "ghost2", "accepted": False},
    ])
    stats = rollup(tmp_path)
    assert stats["_orphan_outcomes"] == 2


def test_rollup_handles_dispatches_with_no_call_id(tmp_path):
    """Malformed dispatch lines missing call_id are skipped, not crashed on."""
    _write_jsonl(tmp_path / "dispatch-log.jsonl", [
        {"task_type": "jsdoc", "completion_tokens": 10},  # no call_id
        {"call_id": "ok", "task_type": "jsdoc", "completion_tokens": 20, "latency_ms": 200},
    ])
    stats = rollup(tmp_path)
    assert stats["jsdoc"]["calls"] == 1  # only the valid one counted


# -------- format_rollup ---------------------------------------------------

def test_format_rollup_empty(tmp_path):
    out = format_rollup(rollup(tmp_path), tmp_path)
    assert "No dispatches logged" in out


def test_format_rollup_produces_table(tmp_path):
    _write_jsonl(tmp_path / "dispatch-log.jsonl", [
        {"call_id": "a", "task_type": "jsdoc", "completion_tokens": 100, "latency_ms": 1000},
        {"call_id": "b", "task_type": "jsdoc", "completion_tokens": 200, "latency_ms": 2000},
    ])
    _write_jsonl(tmp_path / "outcome-log.jsonl", [
        {"call_id": "a", "accepted": True},
        {"call_id": "b", "accepted": True},
    ])
    out = format_rollup(rollup(tmp_path), tmp_path)
    assert "jsdoc" in out
    assert "Totals:" in out
    assert "100%" in out  # both accepted
    assert "300" in out  # total completion tokens
