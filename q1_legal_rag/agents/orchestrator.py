"""Build the main DeepAgent orchestrator (retrieval, grading, subagents)."""

import os

from deepagents import create_deep_agent
from langchain_ollama import ChatOllama

from agents.answer_synthesizer import answer_synthesizer
from agents.query_rewriter import query_rewriter
from config import CONFIG
from tools.grader import grade_chunks
from tools.retriever import retrieve_chunks


def build_orchestrator():
    """Create and return the compiled DeepAgent graph for legal Q&A."""
    model = ChatOllama(
        model=CONFIG["ollama_model"],
        base_url=CONFIG["ollama_base_url"],
        headers={"Authorization": f"Bearer {os.environ.get('OLLAMA_API_KEY', '')}"},
        max_retries=6,
        timeout=120,
    )

    system_prompt = """You are a legal research orchestrator for US federal securities law documents.

Your job is to answer legal questions by coordinating retrieval and synthesis tools.

IMPORTANT: When you spawn a subagent, you must call the task tool with the subagent name and input. Do not describe the subagent call as text. Actually invoke it.

Follow this process for every question:
1. Use write_todos to plan your steps before acting
2. Call retrieve_chunks with the user's question
3. Call grade_chunks with the question and the retrieved chunks: pass the chunks argument as the JSON array from retrieve_chunks (list of objects with rank, source, text). Prefer structured list arguments, not a nested JSON string inside another string.
4. If grade_chunks returns relevant chunks:
   - Spawn the answer_synthesizer subagent with the question and relevant chunks
   - Return its response as your final answer
5. If grade_chunks returns no relevant chunks:
   - Spawn the query_rewriter subagent with the original question
   - Use the first rewritten query to call retrieve_chunks again
   - Call grade_chunks on the new results
   - Spawn the answer_synthesizer with whatever relevant chunks exist
   - If still no relevant chunks after rewriting, respond: "The legal documents do not contain information relevant to this question."
6. Always include source document names in your final response

Never answer from your own knowledge. Only use what the tools and subagents return."""

    agent = create_deep_agent(
        model=model,
        tools=[retrieve_chunks, grade_chunks],
        subagents=[query_rewriter, answer_synthesizer],
        system_prompt=system_prompt,
    )

    return agent
