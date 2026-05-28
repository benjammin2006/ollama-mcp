"""FastMCP server exposing a local Ollama dispatch model.

Contract (see README.md for rationale):
- Minimal output: never include Ollama's raw `context` token-ID array.
- Fail loud: explicit RuntimeError on backend unreachable; no silent fallback.
- Explicit num_ctx: always passed on every call (Ollama default 2048 silently truncates).
- Server-side fence stripping: strip surrounding ```fenced``` blocks before returning.
- Optional vision input: `images=[base64, ...]` is passed through to Ollama
  verbatim. Requires a VLM backend (qwen2.5vl:7b, llama3.2-vision, etc.).
- Instrumentation: every successful dispatch is logged to dispatch-log.jsonl with a
  call_id; the caller (Claude via the local-dispatch skill) reports outcome via
  local_log_outcome → outcome-log.jsonl. Rollup joins by call_id.
"""
from __future__ import annotations

import json
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import httpx
from mcp.server.fastmcp import FastMCP

# --------------------------------------------------------------------- config

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://mini-llm.local:11434")
OLLAMA_DEFAULT_MODEL = os.environ.get("OLLAMA_DEFAULT_MODEL", "qwen2.5-coder:14b-instruct")
OLLAMA_DEFAULT_NUM_CTX = int(os.environ.get("OLLAMA_DEFAULT_NUM_CTX", "8192"))
OLLAMA_TIMEOUT_S = float(os.environ.get("OLLAMA_TIMEOUT_S", "120"))

# Hard upper bound on max_tokens, regardless of caller input. Probe 3 measured
# 16.9 tok/s on the 14B; 1024 tokens ≈ 60 s, which is right at the MCP timeout.
# Anything larger should be split or run async.
MAX_TOKENS_HARD_CAP = 1024

# Instrumentation logs (Phase 3).
LOG_DIR = Path(os.environ.get("OLLAMA_MCP_LOG_DIR", os.path.expanduser("~/.ollama-mcp")))
DISPATCH_LOG = LOG_DIR / "dispatch-log.jsonl"
OUTCOME_LOG = LOG_DIR / "outcome-log.jsonl"
# Landing log (Phase 4): records which files dispatched output landed in,
# so build-conductor (or any reviewer) can grep for files needing extra review.
LANDING_LOG = LOG_DIR / "landing-log.jsonl"

# --------------------------------------------------------------------- helpers

# Match a string that is entirely a fenced code block. Capture the inside.
_FENCE_RE = re.compile(r"\A\s*```(?:[^\n]*)\n(.*?)\n```\s*\Z", re.DOTALL)


def strip_fences(text: str) -> str:
    """Strip surrounding markdown code fences if the entire output is fenced.

    Only strips when the *entire* text is one fenced block — not when fences
    appear inside prose. This is safe for dispatch tasks where we ask the
    model to emit a function/docstring/JSON object and it wraps the output.
    """
    m = _FENCE_RE.match(text)
    return m.group(1) if m else text


def _utcnow_iso() -> str:
    """UTC timestamp in ISO 8601 with millisecond precision and a Z suffix."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _append_jsonl(path: Path, entry: dict) -> None:
    """Append a JSON object as one line. Creates parent dir if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, separators=(",", ":")) + "\n")


def _do_generate(
    prompt: str,
    system: Optional[str],
    model: Optional[str],
    max_tokens: int,
    temperature: float,
    num_ctx: Optional[int],
    strip_code_fences: bool,
    task_type: Optional[str] = None,
    images: Optional[list[str]] = None,
    *,
    _client_factory=httpx.Client,
    _log_path: Path = DISPATCH_LOG,
    _now=_utcnow_iso,
    _uuid=lambda: str(uuid.uuid4()),
) -> dict:
    """Pure dispatch logic — separable from the MCP decorator for testing.

    `_client_factory`, `_log_path`, `_now`, `_uuid` are seams for tests.
    """
    effective_model = model or OLLAMA_DEFAULT_MODEL
    effective_num_ctx = num_ctx if num_ctx is not None else OLLAMA_DEFAULT_NUM_CTX
    effective_max_tokens = min(max_tokens, MAX_TOKENS_HARD_CAP)
    call_id = _uuid()

    body: dict = {
        "model": effective_model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_ctx": effective_num_ctx,
            "num_predict": effective_max_tokens,
            "temperature": temperature,
        },
    }
    if system:
        body["system"] = system
    if images:
        body["images"] = images

    t0 = time.time()
    try:
        with _client_factory(timeout=OLLAMA_TIMEOUT_S) as client:
            r = client.post(f"{OLLAMA_BASE_URL}/api/generate", json=body)
            r.raise_for_status()
            raw = r.json()
    except httpx.HTTPError as e:
        # Fail loud — see memory: feedback-ban-silent-gate-fallbacks.
        # Claude must decide explicitly to generate natively, not be tricked
        # into thinking the dispatch succeeded. We do NOT log failed dispatches
        # to the JSONL — the loud error is sufficient signal.
        raise RuntimeError(
            f"Ollama dispatch failed: {type(e).__name__}: {e}. "
            f"Server unreachable at {OLLAMA_BASE_URL}. "
            f"Claude should generate this output natively instead."
        ) from e

    latency_ms = int((time.time() - t0) * 1000)
    text = raw.get("response", "")
    if strip_code_fences:
        text = strip_fences(text)

    # Log this dispatch for the rollup (Phase 3). Outcome is recorded later
    # via local_log_outcome and joined by call_id.
    _append_jsonl(_log_path, {
        "ts": _now(),
        "call_id": call_id,
        "task_type": task_type,
        "model": effective_model,
        "num_ctx": effective_num_ctx,
        "prompt_tokens": raw.get("prompt_eval_count", 0),
        "completion_tokens": raw.get("eval_count", 0),
        "latency_ms": latency_ms,
    })

    # MINIMAL OUTPUT. Critical: never include `context` (token-ID array, can
    # be thousands of tokens of noise that would defeat the token-saving
    # purpose of dispatch). Also never include `total_duration`, `load_duration`,
    # `prompt_eval_duration`, `eval_duration` — Claude doesn't need those.
    return {
        "text": text,
        "model": raw.get("model", effective_model),
        "completion_tokens": raw.get("eval_count", 0),
        "latency_ms": latency_ms,
        "call_id": call_id,
    }


def _do_list_models(*, _client_factory=httpx.Client) -> dict:
    try:
        with _client_factory(timeout=10) as client:
            r = client.get(f"{OLLAMA_BASE_URL}/api/tags")
            r.raise_for_status()
            data = r.json()
    except httpx.HTTPError as e:
        raise RuntimeError(
            f"Ollama health check failed: {type(e).__name__}: {e}. "
            f"Server unreachable at {OLLAMA_BASE_URL}."
        ) from e

    return {
        "base_url": OLLAMA_BASE_URL,
        "default_model": OLLAMA_DEFAULT_MODEL,
        "models": [m["name"] for m in data.get("models", [])],
    }


def _do_log_outcome(
    call_id: str,
    accepted: bool,
    note: Optional[str] = None,
    *,
    _log_path: Path = OUTCOME_LOG,
    _now=_utcnow_iso,
) -> dict:
    """Append an outcome record. Does not validate call_id against the dispatch
    log — the rollup script reports any orphan outcomes as a data-quality flag.
    """
    _append_jsonl(_log_path, {
        "ts": _now(),
        "call_id": call_id,
        "accepted": bool(accepted),
        "note": note,
    })
    return {"ok": True, "call_id": call_id}


def _do_record_landing(
    call_id: str,
    file_paths: list[str],
    *,
    _log_path: Path = LANDING_LOG,
    _now=_utcnow_iso,
) -> dict:
    """Record which file(s) a dispatch's output landed in.

    Build-conductor reads this log during Phase 3 to identify files that
    need elevated review — the local 14B is fluent but can produce wrong
    imports, hallucinated APIs, or code that violates codebase layer rules.
    """
    paths = [str(p) for p in file_paths]
    _append_jsonl(_log_path, {
        "ts": _now(),
        "call_id": call_id,
        "file_paths": paths,
    })
    return {"ok": True, "call_id": call_id, "file_paths": paths}


# --------------------------------------------------------------------- MCP

mcp = FastMCP("ollama-mcp")


@mcp.tool()
def local_generate(
    prompt: str,
    system: Optional[str] = None,
    model: Optional[str] = None,
    max_tokens: int = 1024,
    temperature: float = 0.2,
    num_ctx: Optional[int] = None,
    strip_code_fences: bool = True,
    task_type: Optional[str] = None,
    images: Optional[list[str]] = None,
) -> dict:
    """Generate text via the local Ollama dispatch model.

    For generation-heavy, low-reasoning subtasks where Claude has already
    gathered the context and the local model just needs to emit the payload.
    Also supports vision-language models (e.g. qwen2.5vl:7b) when `images`
    is passed — used for screenshot OCR and UI inspection.

    Args:
        prompt: The prompt to send (with whatever context Claude has gathered).
        system: Optional system prompt to constrain output format.
        model: Optional model override (default qwen2.5-coder:14b-instruct).
            For image inputs, pass a vision model (e.g. "qwen2.5vl:7b").
        max_tokens: Cap on generated tokens (hard cap MAX_TOKENS_HARD_CAP=1024).
        temperature: Sampling temperature (default 0.2 for code/structured output).
        num_ctx: Context window in tokens (default OLLAMA_DEFAULT_NUM_CTX=8192).
            CRITICAL: Ollama's own default is 2048 and silently truncates;
            always pass explicitly.
        strip_code_fences: If the model wraps its entire output in a markdown
            code fence, strip it before returning.
        task_type: Short label for the dispatch category (e.g. "jsdoc",
            "test-boilerplate", "prose-draft", "mechanical-transform",
            "screenshot-ocr"). Used by the rollup to compute per-category
            accept rate. Pass it — orphan "unspecified" rows are harder to act on.
        images: Optional list of base64-encoded image strings. When present,
            the backend model must be a VLM (e.g. qwen2.5vl:7b). The caller
            base64-encodes the image bytes; the server passes them through
            verbatim. None / empty list → text-only generation (default).

    Returns:
        dict with keys: text, model, completion_tokens, latency_ms, call_id.
        NEVER returns the raw Ollama `context` array.
        Pass call_id to local_log_outcome after validating the output.

    Raises:
        RuntimeError: If Ollama is unreachable — Claude should decide
            explicitly to generate natively rather than retry blindly.
    """
    return _do_generate(
        prompt, system, model, max_tokens, temperature, num_ctx, strip_code_fences,
        task_type=task_type,
        images=images,
    )


@mcp.tool()
def local_models() -> dict:
    """List models available on the local Ollama dispatch server.

    Useful for health checks and confirming the dispatch backend is reachable.

    Returns:
        dict with keys: base_url, default_model, models (list of model names).

    Raises:
        RuntimeError: If the Ollama server is unreachable.
    """
    return _do_list_models()


@mcp.tool()
def local_log_outcome(call_id: str, accepted: bool, note: Optional[str] = None) -> dict:
    """Record whether Claude accepted or rejected a prior dispatch output.

    Call this after validating the output of local_generate. The rollup
    (ollama-mcp-rollup) joins dispatch records to outcomes by call_id and
    surfaces accept-rate per task_type — the data that feeds Risk #2's
    reject-rate kill switch (drop dispatch for any task_type >40% rejected).

    Args:
        call_id: The call_id returned by local_generate.
        accepted: True if Claude used the output; False if Claude re-did the
            generation natively.
        note: Optional short reason — especially useful for rejects (e.g.
            "validation failed: missing @returns tag", "wrong import path").

    Returns:
        dict with keys: ok, call_id.
    """
    return _do_log_outcome(call_id, accepted, note)


@mcp.tool()
def local_record_landing(call_id: str, file_paths: list[str]) -> dict:
    """Record which file(s) a dispatched output was inserted into.

    Call this AFTER local_log_outcome(accepted=True) and AFTER you've actually
    written the output into the file(s) on disk. The landing log feeds
    `ollama-mcp-touched-files`, which build-conductor uses during integration
    review to identify files needing elevated scrutiny.

    Why this matters: the local 14B is fluent but not codebase-aware. It can
    produce code with wrong imports, hallucinated APIs, off-by-one errors, or
    architectural-boundary leaks. Build-conductor's Phase 3 review treats any
    file in the landing log as semi-trusted and applies an extra review pass.

    Do NOT call this if accepted=False — no output landed.

    Args:
        call_id: The call_id returned by local_generate.
        file_paths: List of file paths (relative or absolute) where the
            dispatched output now lives.

    Returns:
        dict with keys: ok, call_id, file_paths.
    """
    return _do_record_landing(call_id, file_paths)


# --------------------------------------------------------------------- entry

def main() -> None:
    """Entry point for the ollama-mcp script (stdio transport)."""
    mcp.run()


if __name__ == "__main__":
    main()
