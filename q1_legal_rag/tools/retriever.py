"""Vector retrieval tool backed by ChromaDB and the legal embedding model."""

import json

from langchain_chroma import Chroma
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings

from config import CONFIG

embeddings = HuggingFaceEmbeddings(
    model_name=CONFIG["embedding_model_path"],
)

vectorstore = Chroma(
    persist_directory=CONFIG["chroma_db_path"],
    embedding_function=embeddings,
)


@tool
def retrieve_chunks(query: str) -> str:
    """Retrieve the most relevant legal document chunks for a given query.

    Returns top-k chunks with their source document names.
    """
    results = vectorstore.similarity_search(query, k=CONFIG["top_k_retrieval"])
    output = []
    for i, doc in enumerate(results):
        output.append(
            {
                "rank": i + 1,
                "source": doc.metadata.get("source", "unknown"),
                "text": doc.page_content,
            }
        )
    return json.dumps(output, indent=2)
