"""Central configuration for the legal RAG system (paths, models, retrieval settings)."""

import os
from pathlib import Path

from dotenv import load_dotenv

# Load `.env` when present so local runs do not require manual exports.
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

CONFIG = {
    "ollama_api_key": os.environ.get("OLLAMA_API_KEY", ""),
    "ollama_base_url": "https://ollama.com",
    "ollama_model": "gpt-oss:120b",
    "embedding_model_path": str(BASE_DIR / "models" / "legal-embedder"),
    "chroma_db_path": str(BASE_DIR / "chroma_db"),
    "data_dir": str(BASE_DIR / "data"),
    "top_k_retrieval": 5,
    "max_rewrite_attempts": 2,
}
