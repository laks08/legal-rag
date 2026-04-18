"""Interactive CLI for the legal multi-agent RAG system."""

import os
import sys
import time
from pathlib import Path

from agents.orchestrator import build_orchestrator
from config import CONFIG

# Ollama Cloud occasionally drops connections (e.g. status -1); retry before surfacing.
_INVOKE_MAX_ATTEMPTS = 3
_INVOKE_RETRY_DELAY_S = 5


def _invoke_agent_with_retry(agent, query: str) -> dict | None:
    """Run ``agent.invoke`` with retries for transient API/network failures."""
    result = None
    for attempt in range(_INVOKE_MAX_ATTEMPTS):
        try:
            result = agent.invoke(
                {"messages": [{"role": "user", "content": query}]},
            )
            break
        except Exception as e:
            if attempt < _INVOKE_MAX_ATTEMPTS - 1:
                print(
                    f"\nTransient error (often API/network). Retrying in "
                    f"{_INVOKE_RETRY_DELAY_S}s... ({attempt + 1}/{_INVOKE_MAX_ATTEMPTS})\n"
                )
                time.sleep(_INVOKE_RETRY_DELAY_S)
            else:
                print(f"\nError after {_INVOKE_MAX_ATTEMPTS} attempts: {e}\n")
    return result


def check_prerequisites() -> None:
    """Verify ChromaDB, embedding model, and API key are available before running."""
    if not Path(CONFIG["chroma_db_path"]).exists():
        print("ChromaDB not found. Run ingest.py first:")
        print("  python ingest.py")
        sys.exit(1)
    if not Path(CONFIG["embedding_model_path"]).exists():
        print(
            "Embedding model not found. Place the legal-embedder model in models/legal-embedder/"
        )
        sys.exit(1)
    if not os.environ.get("OLLAMA_API_KEY"):
        print("OLLAMA_API_KEY environment variable not set.")
        print("Set it with: export OLLAMA_API_KEY=your_key_here")
        sys.exit(1)


def run() -> None:
    """Start the CLI loop: build the agent, then answer questions until exit."""
    print("Checking prerequisites (ChromaDB, embedding model, OLLAMA_API_KEY)...")
    check_prerequisites()
    print("Prerequisites OK.")
    print("\nBuilding Legal RAG agents...")
    agent = build_orchestrator()
    print("Legal RAG System ready.")
    print("Ask any question about US federal securities law.")
    print("Type 'exit' to quit.\n")

    while True:
        try:
            query = input("> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if not query:
            continue
        if query.lower() in ("exit", "quit"):
            print("Exiting.")
            break

        print("\n[Processing: planning, retrieving, grading, and synthesizing...]\n")
        result = _invoke_agent_with_retry(agent, query)

        if result is not None:
            # Extract the final text response from the result messages
            messages = result.get("messages", [])
            final = next(
                (
                    m.content
                    for m in reversed(messages)
                    if hasattr(m, "content") and m.content
                ),
                "No response generated.",
            )
            print(f"\nAnswer:\n{final}\n")
            print("-" * 72)


if __name__ == "__main__":
    run()
