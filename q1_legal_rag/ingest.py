"""One-shot ingestion: PDFs -> cleaned markdown -> chunks -> ChromaDB (legal embedder)."""

from __future__ import annotations

import re
from pathlib import Path

from docling.document_converter import DocumentConverter
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from config import CONFIG

# Docling converter is stateful; one instance per process is enough.
converter = DocumentConverter()


def load_pdf(pdf_path: str) -> str:
    """Load a PDF file and return its content as markdown via Docling."""
    result = converter.convert(pdf_path)
    return result.document.export_to_markdown()


def _word_count(text: str) -> int:
    """Return the number of whitespace-separated words in ``text``."""
    return len(text.split())


def clean_markdown(markdown: str) -> str:
    """Strip markdown headers, docket lines, page-only lines; collapse blank lines."""
    lines_out: list[str] = []
    # Typical federal docket formats (e.g., 1:23-cv-00456).
    docket_re = re.compile(
        r"^\s*Case:\s*.+-\s*cv-\s*\d+",
        re.IGNORECASE,
    )
    # Lines that are only a page reference (not mixed with substantive text).
    page_only_re = re.compile(
        r"^\s*(?:Page|Pages|Pg\.|Pp?\.)\s*\d+(?:\s*[-–]\s*\d+)?\s*$",
        re.IGNORECASE,
    )

    for raw_line in markdown.splitlines():
        line = raw_line.rstrip()
        if not line.strip():
            continue
        if line.lstrip().startswith("#"):
            continue
        if docket_re.search(line):
            continue
        if page_only_re.match(line):
            continue
        lines_out.append(line)

    joined = "\n".join(lines_out)
    # Collapse runs of blank lines introduced by removals.
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def _split_sentences(text: str) -> list[str]:
    """Split ``text`` into sentences using simple punctuation heuristics (``.?!``)."""
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def split_oversized_chunk(text: str, max_words: int = 250) -> list[str]:
    """If ``text`` exceeds ``max_words``, split it on sentence boundaries."""
    if _word_count(text) <= max_words:
        return [text]

    sentences = _split_sentences(text)
    chunks: list[str] = []
    buf: list[str] = []
    buf_words = 0

    for sentence in sentences:
        sw = _word_count(sentence)
        # If a single sentence is huge, hard-split by words to guarantee progress.
        if sw > max_words:
            if buf:
                chunks.append(" ".join(buf))
                buf = []
                buf_words = 0
            words = sentence.split()
            start = 0
            while start < len(words):
                piece = words[start : start + max_words]
                chunks.append(" ".join(piece))
                start += max_words
            continue

        if buf_words + sw > max_words and buf:
            chunks.append(" ".join(buf))
            buf = [sentence]
            buf_words = sw
        else:
            buf.append(sentence)
            buf_words += sw

    if buf:
        chunks.append(" ".join(buf))
    return chunks


def merge_short_paragraphs(paragraphs: list[str], min_words: int = 50) -> list[str]:
    """Merge consecutive short paragraphs until each has at least ``min_words`` (or is last)."""
    merged: list[str] = []
    i = 0
    n = len(paragraphs)

    while i < n:
        current = paragraphs[i].strip()
        if not current:
            i += 1
            continue

        j = i + 1
        while _word_count(current) < min_words and j < n:
            nxt = paragraphs[j].strip()
            j += 1
            if nxt:
                current = f"{current}\n\n{nxt}"

        merged.append(current)
        i = j

    return merged


def chunk_text(cleaned: str, source_name: str) -> list[dict[str, str]]:
    """Split cleaned text into paragraph-based chunks with optional sentence splitting."""
    raw_paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    paragraphs = merge_short_paragraphs(raw_paragraphs)

    out: list[dict[str, str]] = []
    for para in paragraphs:
        for piece in split_oversized_chunk(para, max_words=250):
            out.append({"text": piece, "source": source_name})
    return out


def ingest_all_pdfs() -> tuple[int, int]:
    """Load all PDFs under ``CONFIG['data_dir']``, chunk, embed, and persist to ChromaDB.

    Returns:
        Tuple of (number of PDF files processed, number of chunks indexed).
    """
    data_dir = Path(CONFIG["data_dir"])
    data_dir.mkdir(parents=True, exist_ok=True)

    pdf_paths = sorted(data_dir.glob("*.pdf"))
    if not pdf_paths:
        print(f"No PDF files found in {data_dir}. Add PDFs and re-run.")
        return 0, 0

    all_chunks: list[dict[str, str]] = []
    for pdf_path in pdf_paths:
        md = load_pdf(str(pdf_path))
        cleaned = clean_markdown(md)
        all_chunks.extend(chunk_text(cleaned, source_name=pdf_path.name))

    embeddings = HuggingFaceEmbeddings(
        model_name=CONFIG["embedding_model_path"],
    )

    docs = [
        Document(
            page_content=chunk["text"],
            metadata={"source": chunk["source"]},
        )
        for chunk in all_chunks
    ]

    chroma_path = Path(CONFIG["chroma_db_path"])
    chroma_path.parent.mkdir(parents=True, exist_ok=True)

    Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=CONFIG["chroma_db_path"],
    )

    return len(pdf_paths), len(all_chunks)


def main() -> None:
    """Entry point: guard against duplicate ingest, then run ingestion and print a summary."""
    chroma_path = Path(CONFIG["chroma_db_path"])
    if chroma_path.exists():
        print("ChromaDB already exists. Delete chroma_db/ to re-ingest.")
        raise SystemExit(0)

    embed_path = Path(CONFIG["embedding_model_path"])
    if not embed_path.exists():
        print(
            f"Embedding model not found at {embed_path}. "
            "Place the legal-embedder model in models/legal-embedder/ before ingesting."
        )
        raise SystemExit(1)

    print("Starting ingestion: loading PDFs, chunking, embedding, and indexing...")
    pdfs, chunks = ingest_all_pdfs()

    if pdfs == 0:
        raise SystemExit(1)

    print(f"Total PDF documents loaded: {pdfs}")
    print(f"Total chunks created: {chunks}")
    print(f"ChromaDB saved successfully at: {chroma_path.resolve()}")


if __name__ == "__main__":
    main()
