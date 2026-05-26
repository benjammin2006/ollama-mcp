"""FastMCP server exposing a local Ollama dispatch model.

Contract (see README.md for rationale):
- Minimal output: never include Ollama's raw `context` token-ID array.
- Fail loud: explicit RuntimeError on backend unreachable; no silent fallback.
- Explicit num_ctx: always passed on every call (Ollama default 2048 silently truncates).
- Server-side fence stripping: strip surrounding ```fenced``` blocks before returning.
"""
from __future__ import annotations

import os
import re
import time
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


def _do_generate(
    prompt: str,
    system: Optional[str],
    model: Optional[str],
    max_tokens: int,
    temperature: float,
    num_ctx: Optional[int],
    strip_code_fences: bool,
    *,
    _client_factory=httpx.Client,
) -> dict:
    """Pure dispatch logic — separable from the MCP decorator for testing.

    `_client_factory` is the httpx.Client constructor by default; tests inject
    a fake.
    """
    effective_model = model or OLLAMA_DEFAULT_MODEL
    effective_num_ctx = num_ctx if num_ctx is not None else OLLAMA_DEFAULT_NUM_CTX
    effective_max_tokens = min(max_tokens, MAX_TOKENS_HARD_CAP)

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

    t0 = time.time()
    try:
        with _client_factory(timeout=OLLAMA_TIMEOUT_S) as client:
            r = client.post(f"{OLLAMA_BASE_URL}/api/generate", json=body)
            r.raise_for_status()
            raw = r.json()
    except httpx.HTTPError as e:
        # Fail loud — see memory: feedback-ban-silent-gate-fallbacks.
        # Claude must decide explicitly to generate natively, not be tricked
        # into thinking the dispatch succeeded.
        raise RuntimeError(
            f"Ollama dispatch failed: {type(e).__name__}: {e}. "
            f"Server unreachable at {OLLAMA_BASE_URL}. "
            f"Claude should generate this output natively instead."
        ) from e

    latency_ms = int((time.time() - t0) * 1000)
    text = raw.get("response", "")
    if strip_code_fences:
        text = strip_fences(text)

    # MINIMAL OUTPUT. Critical: never include `context` (token-ID array, can
    # be thousands of tokens of noise that would defeat the token-saving
    # purpose of dispatch). Also never include `total_duration`, `load_duration`,
    # `prompt_eval_duration`, `eval_duration` — Claude doesn't need those.
    return {
        "text": text,
        "model": raw.get("model", effective_model),
        "completion_tokens": raw.get("eval_count", 0),
        "latency_ms": latency_ms,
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
) -> dict:
    """Generate text via the local Ollama dispatch model.

    For generation-heavy, low-reasoning subtasks where Claude has already
    gathered the context and the local model just needs to emit the payload.

    Args:
        prompt: The prompt to send (with whatever context Claude has gathered).
        system: Optional system prompt to constrain output format.
        model: Optional model override (default qwen2.5-coder:14b-instruct).
        max_tokens: Cap on generated tokens (hard cap MAX_TOKENS_HARD_CAP=1024).
        temperature: Sampling temperature (default 0.2 for code/structured output).
        num_ctx: Context window in tokens (default OLLAMA_DEFAULT_NUM_CTX=8192).
            CRITICAL: Ollama's own default is 2048 and silently truncates;
            always pass explicitly.
        strip_code_fences: If the model wraps its entire output in a markdown
            code fence, strip it before returning.

    Returns:
        dict with keys: text, model, completion_tokens, latency_ms.
        NEVER returns the raw Ollama `context` array.

    Raises:
        RuntimeError: If Ollama is unreachable — Claude should decide
            explicitly to generate natively rather than retry blindly.
    """
    return _do_generate(
        prompt, system, model, max_tokens, temperature, num_ctx, strip_code_fences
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


# --------------------------------------------------------------------- entry

def main() -> None:
    """Entry point for the ollama-mcp script (stdio transport)."""
    mcp.run()


if __name__ == "__main__":
    main()
