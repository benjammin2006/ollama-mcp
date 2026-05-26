# ollama-mcp

MCP server exposing a local Ollama dispatch model as a Claude Code tool. Designed to offload generation-heavy, low-reasoning subtasks (docstrings, test boilerplate, prose drafts) from Claude to a local Qwen2.5-Coder model — saving generation-side tokens while context-gathering and validation stay with Claude.

Parent plan: `~/Documents/GitHub/harmonic-composer/.claude/plans/ollama-mcp-dispatch-server.md`.

## Design contract

- **Minimal output.** `local_generate` returns only `{text, model, completion_tokens, latency_ms}` — never Ollama's raw response, which includes a `context` token-ID array that would defeat the dispatch's token-saving purpose.
- **Fail loud.** When the Ollama backend is unreachable, the tool raises an explicit error. Claude then decides — explicitly — to generate natively. The server never fakes a success or silently substitutes.
- **Explicit `num_ctx`.** Ollama's default `num_ctx` is 2048, which silently truncates anything longer (verified — the model hallucinates plausible content for missing context). The server always passes `num_ctx` explicitly, defaulting to `OLLAMA_DEFAULT_NUM_CTX` (8192).
- **Server-side fence stripping.** If the model wraps its output in a markdown code fence, the server strips it before returning, so Claude doesn't spend tokens parsing.

## Configuration

| Env var | Default | Purpose |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://mini-llm.local:11434` | Ollama HTTP endpoint |
| `OLLAMA_DEFAULT_MODEL` | `qwen2.5-coder:14b-instruct` | Model to use when caller doesn't specify |
| `OLLAMA_DEFAULT_NUM_CTX` | `8192` | Context window per call when caller doesn't specify |
| `OLLAMA_TIMEOUT_S` | `120` | HTTP timeout for generation calls |

## Install + register

```bash
pip install -e ~/dev/ollama-mcp
claude mcp add --scope user ollama-mcp -- ollama-mcp
```

## Test

```bash
pip install -e '.[dev]'
pytest
```

## Tools exposed

- `local_generate(prompt, system?, model?, max_tokens=1024, temperature=0.2, num_ctx?, strip_code_fences=True)` — generate text. Returns `{text, model, completion_tokens, latency_ms}`.
- `local_models()` — list available models on the backend. Returns `{base_url, default_model, models}`.
