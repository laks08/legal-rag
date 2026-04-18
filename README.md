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

### Docker (`Dockerfile`)

The image is **Python 3.11**, installs Docling system deps + `requirements.txt`, sets `WORKDIR /app`, and defaults to `python main.py`. You still need **`OLLAMA_API_KEY`** at runtime. PDFs, the embedding model, and Chroma are **not** baked into a typical build — mount host folders so ingest and queries read/write real data.

**1. Build** (from `q1_legal_rag/`, where `Dockerfile` lives):

```bash
docker build -t legal-rag .
```

**2. Ingest** (PDFs + embedder on the host; Chroma written to a host folder so it persists):

```bash
docker run --rm -it \
  -e OLLAMA_API_KEY="your_key_here" \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd)/models/legal-embedder:/app/models/legal-embedder" \
  -v "$(pwd)/chroma_db:/app/chroma_db" \
  legal-rag python ingest.py
```

If `chroma_db` already exists, `ingest.py` exits without re-indexing — delete the host `chroma_db/` first if you need a full rebuild.

**3. CLI** (same mounts so the embedder and index are visible; interactive TTY required):

```bash
docker run --rm -it \
  -e OLLAMA_API_KEY="your_key_here" \
  -v "$(pwd)/models/legal-embedder:/app/models/legal-embedder" \
  -v "$(pwd)/chroma_db:/app/chroma_db" \
  legal-rag python main.py
```

The image `CMD` is `main.py`, so you can omit `python main.py` and run `docker run ... legal-rag` with the same `-e` and `-v` flags as above.

**Notes**

- Paths inside the container are under **`/app`** (`data`, `models/legal-embedder`, `chroma_db` match `config.py`).
- Without `-v`, the container only sees what was `COPY`’d at **build** time; for normal use, always mount `data`, `models/legal-embedder`, and `chroma_db` as shown.

---

## Dependencies

See `requirements.txt` for pins. Example stack: `deepagents`, `langchain`, `langchain-chroma`, `langchain-huggingface`, `langchain-ollama`, `chromadb`, `docling`, `sentence-transformers`, `torch`, `python-dotenv`.
