"""Query which files have had dispatched output land in them.

Used by build-conductor (or any reviewer) to identify files needing elevated
review after worker sessions used local-dispatch.

Run as a script:
    ollama-mcp-touched-files [--since <ISO ts>] [--log-dir <path>]
or:
    python -m ollama_mcp.touched
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

from .rollup import load_jsonl


def touched_files(log_dir: Path, since_ts: Optional[str] = None) -> dict:
    """Return {file_path: [{call_id, ts, task_type, completion_tokens}]}.

    `since_ts` is an ISO timestamp; landings strictly earlier are excluded.
    String comparison works for our timestamp format (`YYYY-MM-DDThh:mm:ss.sssZ`).
    """
    landings = load_jsonl(log_dir / "landing-log.jsonl")
    dispatches_by_id = {
        d["call_id"]: d
        for d in load_jsonl(log_dir / "dispatch-log.jsonl")
        if "call_id" in d
    }

    by_file: dict[str, list[dict]] = {}
    for entry in landings:
        ts = entry.get("ts", "")
        if since_ts and ts < since_ts:
            continue
        call_id = entry.get("call_id")
        if not call_id:
            continue
        dispatch = dispatches_by_id.get(call_id, {})
        for fp in entry.get("file_paths", []):
            by_file.setdefault(fp, []).append({
                "call_id": call_id,
                "ts": ts,
                "task_type": dispatch.get("task_type"),
                "completion_tokens": dispatch.get("completion_tokens"),
            })

    return by_file


def format_touched(by_file: dict) -> str:
    """Format the touched-files map as a reviewer-friendly text block."""
    if not by_file:
        return "(no files touched by dispatched output in the queried window)"

    lines: list[str] = []
    for fp in sorted(by_file):
        records = by_file[fp]
        lines.append(fp)
        for r in records:
            tt = r.get("task_type") or "unspecified"
            tok = r.get("completion_tokens") or 0
            lines.append(
                f"  call_id={r['call_id']}  task_type={tt}  tokens={tok}  ts={r['ts']}"
            )
    return "\n".join(lines)


def _default_log_dir() -> Path:
    return Path(os.environ.get("OLLAMA_MCP_LOG_DIR", os.path.expanduser("~/.ollama-mcp")))


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="List files where local-dispatch output has landed."
    )
    parser.add_argument(
        "--since",
        default=None,
        help="ISO timestamp; show only landings strictly later. "
        "Compare format: 2026-05-26T12:00:00.000Z",
    )
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Override OLLAMA_MCP_LOG_DIR (default ~/.ollama-mcp/).",
    )
    args = parser.parse_args(argv)

    log_dir = Path(args.log_dir).expanduser() if args.log_dir else _default_log_dir()
    by_file = touched_files(log_dir, since_ts=args.since)
    print(format_touched(by_file))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
