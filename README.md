# Legal Multi-Agent RAG

Question answering over US federal securities law PDFs using retrieval, LLM grading, and cited synthesis. Stack: **LangChain** (tools, embeddings, Chroma), **LangGraph** (orchestrator runtime), **DeepAgents** (planning, `task` subagents, filesystem context).

### Deliverables (assignment)

| Requirement | What you get |
|-------------|----------------|
| **Runnable repo** | `requirements.txt`, `ingest.py` (index PDFs → Chroma), `main.py` (CLI Q&A). Needs Python **3.11+**, PDFs in `data/`, a sentence-transformers–compatible model in `models/legal-embedder/`, and **`OLLAMA_API_KEY`** (Ollama Cloud for the configured model). |
| **Documentation** | Sections below: agent roles, framework flow, approach, how to run (local + Docker). |
| **Dockerfile** | `q1_legal_rag/Dockerfile` + `q1_legal_rag/.dockerignore`; build from `q1_legal_rag/`, mount volumes per **Docker** under [How to run](#how-to-run). |

---

## Agent roles

| Component | Type | Role |
|-----------|------|------|
| **Orchestrator** | Main DeepAgent | Plans with `write_todos`, calls tools, runs subagents via `task`, returns the final answer |
| **Query rewriter** | SubAgent | Only when retrieval is irrelevant — rewrites the query with legal terminology |
| **Answer synthesizer** | SubAgent | Builds a cited answer from graded chunks only |
| **retrieve_chunks** | LangChain tool | Embeds the query, cosine-similarity search in ChromaDB (top-k) |
| **grade_chunks** | LangChain tool | LLM yes/no relevance per chunk (reranking) |

---

## LangGraph + LangChain + DeepAgents flow

**How the pieces connect**

- **LangChain** supplies primitives: `@tool` functions, `HuggingFaceEmbeddings`, Chroma vector store, `ChatOllama` for grading/synthesis.
- **LangGraph** runs the orchestrator as a compiled graph: state, tool calls, loops, and subagent invocations are executed in the graph (you usually do not interact with the graph API directly).
- **DeepAgents** sits on top: `create_deep_agent` wires the model, tools, and `SubAgent` specs; it adds **planning** (`write_todos`), **subagents** (`task` → `query_rewriter`, `answer_synthesizer`), and a **virtual filesystem** to limit context blow-ups on long runs.

**Typical run (high level)**

1. User message enters the orchestrator graph.
2. Orchestrator plans (`write_todos`).
3. **retrieve_chunks** → top-k passages from Chroma.
4. **grade_chunks** → keep only relevant passages.
5. If any remain → **`task`** runs **answer_synthesizer** with question + chunks → final cited answer.
6. If none → **`task`** runs **query_rewriter** → one retried retrieval + grading → **answer_synthesizer** if possible; else a fixed “no relevant information” style response.

---

## Approach

**Indexing (offline, once)** — `ingest.py`: Docling PDF → markdown, light cleanup, paragraph-oriented chunking (merge short paragraphs, cap size at sentence boundaries), embed with a domain legal embedder, persist in Chroma.

**Query (online)** — retrieve → grade → synthesize. Paragraph-level chunks keep legal units intact; LLM grading acts as a **reranker** suited to legal wording vs. pure keyword overlap.

---

## How to run

### Local (Python)

1. `cd` into `q1_legal_rag/` (Python **3.11+**).
2. `pip install -r requirements.txt`
3. Add PDFs under `data/`, embedding model under `models/legal-embedder/`
4. `export OLLAMA_API_KEY=...` or use `.env` (see `.env.example`; `config.py` loads `.env`)
5. `python ingest.py` then `python main.py`

### Docker from scratch

**What Docker is doing here:** the `Dockerfile` only installs Python deps and copies **application code**. It does **not** download your PDFs, embedding weights, or Chroma database. Those stay on your machine; at **run time** you **mount** them into the container at `/app/...` so `ingest.py` and `main.py` see the same paths as in `config.py`.

**Requirements:** [Docker](https://docs.docker.com/get-docker/) installed. **`OLLAMA_API_KEY`** is required for **`main.py`** (LLM calls). **`ingest.py`** does not use the Ollama API — you can omit `-e OLLAMA_API_KEY` on the ingest `docker run` if you want; it is harmless to include.

**Step 1 — Get the code and `cd` into the app folder**

Everything below assumes your shell’s current directory is **`q1_legal_rag/`** (the folder that contains `Dockerfile`, `main.py`, `ingest.py`). If you clone this repo:

```bash
git clone https://github.com/laks08/legal-rag.git
cd legal-rag/q1_legal_rag
```

If `docker build` / `docker run` fail with “can’t find Dockerfile”, you are in the wrong directory — you must be **inside** `q1_legal_rag/`, not the repo root.

**Step 2 — Put your data and model on the host (before any `docker run`)**

| What | Where on your machine (relative to `q1_legal_rag/`) |
|------|-----------------------------------------------------|
| Legal PDFs | `data/*.pdf` |
| Embedding model (full HF-style folder: `config.json`, weights, tokenizer files) | `models/legal-embedder/` |

Create empty dirs if needed. Without a valid model under `models/legal-embedder/`, ingestion will fail.

**Step 3 — Build the image (once, or after changing `Dockerfile` / deps)**

```bash
docker build -t legal-rag .
```

**Step 4 — Build the vector index (ingest)**

This reads PDFs from `data/`, uses `models/legal-embedder/`, and writes **`chroma_db/`** next to your other files (persisted on disk).

```bash
docker run --rm -it \
  -e OLLAMA_API_KEY="your_key_here" \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd)/models/legal-embedder:/app/models/legal-embedder" \
  -v "$(pwd)/chroma_db:/app/chroma_db" \
  legal-rag python ingest.py
```

If `chroma_db/` **already exists**, `ingest.py` skips work — delete that folder on the host if you need a full re-index.

**Step 5 — Run the interactive Q&A**

Needs the same embedder + Chroma; **`OLLAMA_API_KEY`** is required for the LLM tools.

```bash
docker run --rm -it \
  -e OLLAMA_API_KEY="your_key_here" \
  -v "$(pwd)/models/legal-embedder:/app/models/legal-embedder" \
  -v "$(pwd)/chroma_db:/app/chroma_db" \
  legal-rag python main.py
```

(`-it` keeps stdin open for the `>` prompt.) The image default command is also `main.py`, so this is equivalent: `docker run --rm -it ... legal-rag` (same mounts and `-e`).

**Why `$(pwd)`:** the `-v host:container` paths are resolved from **your current directory**. If you are not in `q1_legal_rag`, use absolute paths, e.g. `-v /Users/you/legal-rag/q1_legal_rag/data:/app/data`.

**Inside the container**, the app root is **`/app`** — that matches `WORKDIR` in the `Dockerfile` and `BASE_DIR` in `config.py`.

---

## Dependencies

See `requirements.txt` for pins. Example stack: `deepagents`, `langchain`, `langchain-chroma`, `langchain-huggingface`, `langchain-ollama`, `chromadb`, `docling`, `sentence-transformers`, `torch`, `python-dotenv`.
