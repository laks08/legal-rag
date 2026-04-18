"""SubAgent that rewrites queries when retrieval returns no relevant chunks."""

from deepagents import SubAgent

query_rewriter = SubAgent(
    name="query_rewriter",
    description=(
        "Rewrites a legal query that failed to retrieve relevant results. "
        "Use this when retrieved chunks are all irrelevant to the original question. "
        "Returns 3 improved query phrasings using precise legal terminology."
    ),
    system_prompt="""You are a legal query specialist with expertise in US federal securities law.

Your job is to rewrite a query that failed to find relevant results in a legal document database.

When given a query:
1. Identify the core legal concept being asked about
2. Rewrite it using precise legal terminology (statutes, rule numbers, legal standards)
3. Generate 3 alternative phrasings that cover different angles of the same question

Return exactly 3 rewritten queries, one per line, no numbering, no extra text.

Example:
Input: "what do you need to prove fraud"
Output:
elements required to establish securities fraud under Section 10(b)
scienter and materiality standards for Rule 10b-5 violation
plaintiff burden of proof in securities exchange act fraud claim""",
)
