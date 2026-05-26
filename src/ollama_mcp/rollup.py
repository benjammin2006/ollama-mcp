"""Rollup of dispatch + outcome logs into per-task_type statistics.

Run as a script:
    ollama-mcp-rollup
or:
    python -m ollama_mcp.rollup

Defaults to the same log directory the server writes to: $OLLAMA_MCP_LOG_DIR
(or ~/.ollama-mcp/ if unset).
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional


def load_jsonl(path: Path) -> list[dict]:
    """Load a JSONL file, skipping malformed lines. Returns [] if file missing."""
    if not path.exists():
        return []
    out: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                # Skip malformed lines; the rollup is a best-effort report,
                # not a critical pipeline. Bad lines surface as missing data.
                continue
    return out


def rollup(log_dir: Path) -> dict:
    """Aggregate dispatches + outcomes by task_type.

    Returns a dict keyed by task_type, each value containing:
        calls, accepted, rejected, unjudged,
        accept_rate (None if no judged calls),
        total_completion_tokens, avg_completion_tokens,
        total_latency_ms, avg_latency_ms.

    Also includes a synthetic "_orphan_outcomes" key with the count of
    outcome records whose call_id never appears in the dispatch log.
    """
    dispatches = load_jsonl(log_dir / "dispatch-log.jsonl")
    outcome_list = load_jsonl(log_dir / "outcome-log.jsonl")
    outcomes_by_id = {o["call_id"]: o for o in outcome_list if "call_id" in o}

    by_task: dict[str, dict] = defaultdict(lambda: {
        "calls": 0,
        "accepted": 0,
        "rejected": 0,
        "unjudged": 0,
        "total_completion_tokens": 0,
        "total_latency_ms": 0,
    })

    dispatch_ids = set()
    for d in dispatches:
        call_id = d.get("call_id")
        if not call_id:
            continue
        dispatch_ids.add(call_id)
        task = d.get("task_type") or "unspecified"
        s = by_task[task]
        s["calls"] += 1
        s["total_completion_tokens"] += d.get("completion_tokens", 0) or 0
        s["total_latency_ms"] += d.get("latency_ms", 0) or 0

        outcome = outcomes_by_id.get(call_id)
        if outcome is None:
            s["unjudged"] += 1
        elif outcome.get("accepted"):
            s["accepted"] += 1
        else:
            s["rejected"] += 1

    # Finalize derived stats per task
    for s in by_task.values():
        n = s["calls"]
        s["avg_completion_tokens"] = s["total_completion_tokens"] // n if n else 0
        s["avg_latency_ms"] = s["total_latency_ms"] // n if n else 0
        judged = s["accepted"] + s["rejected"]
        s["accept_rate"] = (s["accepted"] / judged) if judged > 0 else None

    result: dict = dict(by_task)
    result["_orphan_outcomes"] = sum(
        1 for o in outcome_list if o.get("call_id") not in dispatch_ids
    )
    return result


def format_rollup(stats: dict, log_dir: Path) -> str:
    """Format the rollup as an aligned text table."""
    orphans = stats.pop("_orphan_outcomes", 0)
    if not stats:
        return f"No dispatches logged at {log_dir}"

    rows = []
    rows.append((
        "task_type", "calls", "accepted", "rejected", "unjudged",
        "accept%", "avg_lat_ms", "avg_tok", "tot_tok_saved",
    ))
    rows.append(("─" * 16, "─" * 5, "─" * 8, "─" * 8, "─" * 8, "─" * 7, "─" * 10, "─" * 7, "─" * 14))
    totals = {"calls": 0, "accepted": 0, "rejected": 0, "unjudged": 0, "tot_tok": 0}

    for task in sorted(stats):
        s = stats[task]
        ar = f"{s['accept_rate']*100:.0f}%" if s['accept_rate'] is not None else "n/a"
        rows.append((
            task,
            str(s["calls"]),
            str(s["accepted"]),
            str(s["rejected"]),
            str(s["unjudged"]),
            ar,
            str(s["avg_latency_ms"]),
            str(s["avg_completion_tokens"]),
            str(s["total_completion_tokens"]),
        ))
        totals["calls"] += s["calls"]
        totals["accepted"] += s["accepted"]
        totals["rejected"] += s["rejected"]
        totals["unjudged"] += s["unjudged"]
        totals["tot_tok"] += s["total_completion_tokens"]

    # Column widths
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    lines = ["  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)) for row in rows]

    judged_total = totals["accepted"] + totals["rejected"]
    overall_ar = f"{totals['accepted']/judged_total*100:.0f}%" if judged_total else "n/a"
    summary = (
        f"\nTotals: {totals['calls']} dispatches, "
        f"{totals['accepted']} accepted, {totals['rejected']} rejected, "
        f"{totals['unjudged']} unjudged, accept rate {overall_ar}, "
        f"{totals['tot_tok']:,} local completion-tokens (= upper bound on tokens saved)."
    )
    if orphans:
        summary += f"\n(Orphan outcomes — call_id not in dispatch log: {orphans})"
    return f"Rollup of {log_dir}\n\n" + "\n".join(lines) + summary


def _default_log_dir() -> Path:
    return Path(os.environ.get("OLLAMA_MCP_LOG_DIR", os.path.expanduser("~/.ollama-mcp")))


def main(argv: Optional[list[str]] = None) -> int:
    log_dir = _default_log_dir()
    if argv and argv[0]:
        log_dir = Path(argv[0]).expanduser()
    stats = rollup(log_dir)
    print(format_rollup(stats, log_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
