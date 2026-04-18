# Question 1 — Legal multi-agent RAG

This folder contains the **submission** for the legal-document RAG assignment.

## Where to go

| Item | Location |
|------|----------|
| **Main project** (code, `Dockerfile`, primary docs) | [`q1_legal_rag/`](./q1_legal_rag/) |
| **Full README** (run locally, Docker, architecture) | [`q1_legal_rag/README.md`](./q1_legal_rag/README.md) |
| **Dockerfile** | [`q1_legal_rag/Dockerfile`](./q1_legal_rag/Dockerfile) |

**Quick start:** `cd q1_legal_rag` → follow **How to run** in that README (local Python or Docker).

Optional: [`legal_rag_observability/`](./legal_rag_observability/) — LangSmith tracing notes (no changes required inside `q1_legal_rag/`).

## Deliverables checklist

- **Runnable:** Python **3.11+**, `pip install -r q1_legal_rag/requirements.txt`, add PDFs + embedding model, set `OLLAMA_API_KEY`, run `ingest.py` then `main.py` (details in project README).
- **Documented:** Agent roles, LangChain / LangGraph / DeepAgents flow, indexing vs query approach, local and Docker instructions — in [`q1_legal_rag/README.md`](./q1_legal_rag/README.md).
- **Dockerfile:** [`q1_legal_rag/Dockerfile`](./q1_legal_rag/Dockerfile) with [`.dockerignore`](./q1_legal_rag/.dockerignore) for lean builds; runtime mounts for `data/`, `models/legal-embedder/`, `chroma_db/` as documented.
