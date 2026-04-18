# Legal RAG — observability (no app code changes)

This folder is **outside** `q1_legal_rag/` so you can add tracing and debugging **without editing the application**.

## Option A — LangSmith (recommended)

LangChain / LangGraph honor tracing env vars. You run `main.py` as usual, but with tracing on; **another tab** shows the trace in the LangSmith web UI (LLM calls, tool calls, latency, inputs/outputs, errors).

### 1. Get an API key

1. Sign up at [LangSmith](https://smith.langchain.com/) (LangChain account).
2. Create an API key (Settings → API Keys).

### 2. Terminal A — run the app with tracing

From your project root (`q1_legal_rag/`), **before** `python main.py`:

```bash
export LANGCHAIN_TRACING_V2=true
export LANGCHAIN_API_KEY="lsv2_pt_..."   # your key
export LANGCHAIN_PROJECT="legal-rag-local"

cd /path/to/q1_legal_rag
python main.py
```

Or use the helper script in this folder (see `run-with-langsmith.example.sh`).

### 3. Terminal B — open the dashboard

Open **https://smith.langchain.com** → pick project **legal-rag-local** (or whatever you set). Each question/invoke shows as a **trace**: nested runs, **retrieve_chunks**, **grade_chunks**, **task** (subagents), LLM generations, and failures.

### What you’ll see

- **Graph / trace tree** — orchestrator steps and timing (explains the 20–30s wait).
- **Tool calls** — arguments and return payloads (retrieved chunks JSON, graded chunks).
- **LLM runs** — model id, messages, raw responses (where the provider exposes them).
- **Errors** — stack traces attached to the failing span.

### Notes

- **No code changes** in `q1_legal_rag/` — only environment variables.
- If traces are missing, confirm `langchain` / `langgraph` versions are recent enough and that you did not disable tracing elsewhere.
- Data is sent to LangSmith when tracing is on — use a dev project name and avoid production secrets in prompts if policy requires it.

---

## Option B — Terminal-only (rough)

There is **no** built-in “second terminal mirror” of agent internals without either tracing (LangSmith) or **changing the app** to log or stream events.

Useful **without** touching the app:

- **Activity Monitor / `top`** — confirms the Python process is busy (CPU), not hung.
- **Network tab** — if you use a system proxy or debug proxy for HTTPS, you may see calls to `ollama.com` (often encrypted; LangSmith is still easier for LLM/tool visibility).

---

## Files here

| File | Purpose |
|------|--------|
| `run-with-langsmith.example.sh` | Copy to `run-with-langsmith.sh`, fill in key/path, `chmod +x`, run from anywhere |
