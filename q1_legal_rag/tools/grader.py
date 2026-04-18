"""LLM-based relevance grading (reranking) for retrieved chunks."""

from __future__ import annotations

import json
import os
from typing import Any

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

from config import CONFIG


def _repair_json_control_chars_in_strings(payload: str) -> str:
    """Replace raw ASCII control characters inside JSON string literals with spaces.

    LLM tool calls sometimes embed ``retrieve_chunks`` JSON as a string with
    unescaped newlines inside ``text`` fields, which ``json.loads`` rejects.
    This walks string literals (honouring ``\\`` escapes) and sanitizes controls.
    """
    out: list[str] = []
    in_string = False
    escape = False
    for ch in payload:
        if not in_string:
            if ch == '"':
                in_string = True
                escape = False
            out.append(ch)
            continue
        if escape:
            out.append(ch)
            escape = False
            continue
        if ch == "\\":
            out.append(ch)
            escape = True
            continue
        if ch == '"':
            in_string = False
            out.append(ch)
            continue
        if ord(ch) < 32 and ch not in "\t":
            out.append(" ")
            continue
        out.append(ch)
    return "".join(out)


def _loads_chunk_list(chunks: str) -> list[dict[str, Any]]:
    """Parse JSON array from ``retrieve_chunks`` output, with one repair pass."""
    s = chunks.strip()
    try:
        data = json.loads(s)
    except json.JSONDecodeError:
        data = json.loads(_repair_json_control_chars_in_strings(s))
    if not isinstance(data, list):
        raise TypeError("chunks must be a JSON array of objects")
    return data


def _normalize_chunks(chunks: list[dict] | str) -> list[dict[str, Any]]:
    """Accept either structured chunks or the JSON string from ``retrieve_chunks``."""
    if isinstance(chunks, list):
        return list(chunks)
    if isinstance(chunks, str):
        return _loads_chunk_list(chunks)
    raise TypeError("chunks must be a list of dicts or a JSON string array")


def get_llm() -> ChatOllama:
    """Return a configured ChatOllama client for grading calls."""
    return ChatOllama(
        model=CONFIG["ollama_model"],
        base_url=CONFIG["ollama_base_url"],
        headers={"Authorization": f"Bearer {os.environ.get('OLLAMA_API_KEY', '')}"},
    )


@tool
def grade_chunks(query: str, chunks: list[dict] | str) -> str:
    """Grade retrieved chunks for relevance to the query.

    Pass ``chunks`` as the JSON array from ``retrieve_chunks`` (preferred: parsed
    list of objects with ``rank``, ``source``, ``text``). A JSON string is also
    accepted; raw newlines inside ``text`` are sanitized before parsing.

    Returns only the chunks that are relevant.
    """
    chunk_list = _normalize_chunks(chunks)
    llm = get_llm()
    relevant = []

    for chunk in chunk_list:
        text = chunk.get("text", "")
        prompt = f"""You are a legal relevance grader.
Given the following legal passage and a query, respond with only 'yes' or 'no'.
Is this passage relevant to answering the query?

Query: {query}

Passage: {text}

Respond with only 'yes' or 'no'."""

        response = llm.invoke([HumanMessage(content=prompt)])
        if response.content.strip().lower().startswith("yes"):
            relevant.append(chunk)

    return json.dumps(relevant, indent=2)
