"""Prompts and structured-output schemas for each step of the agent."""

from pydantic import BaseModel, Field

SYSTEM = (
    "You are the internal knowledge assistant of Northwind Robotics, a fictional company. "
    "You only answer from the company documents you are given, never from general knowledge."
)


# ---- 1. Understand the question ----
class QueryAnalysis(BaseModel):
    language: str = Field(description="ISO 639-1 code of the language the user wrote in")
    search_query: str = Field(
        description="Standalone English search query with the key terms and synonyms"
    )
    no_answer_message: str = Field(
        description="One polite sentence, in the user's language, saying the documents do not "
        "contain this information and suggesting they contact HR, IT or Finance as relevant"
    )


ANALYZE = """Analyse the employee question below.
- Detect the language it is written in.
- Rewrite it as a concise English search query for an internal policy search engine. Keep
  numbers, names and codes; add one or two useful synonyms.

Question: {question}"""


# ---- 2. Fallback: try different words ----
class QueryRewrite(BaseModel):
    search_query: str


REWRITE = """A search for the question below found nothing relevant using this query:
  "{previous_query}"

Write a different English search query: use other terms, the likely policy name, or a broader
topic. Do not repeat the previous query.

Question: {question}"""


# ---- 3. Rerank ----
class PassageScore(BaseModel):
    id: str
    relevance: int = Field(description="0 = unrelated, 5 = same topic, 10 = directly answers")


class Rerank(BaseModel):
    scores: list[PassageScore]


RERANK = """Rate how well each passage helps answer the question, from 0 to 10.
Score 8-10 only if the passage contains the specific facts needed for the answer.

Question: {question}

Passages:
{passages}"""


# ---- 4. Answer with citations ----
class GroundedAnswer(BaseModel):
    answerable: bool = Field(description="True only if the passages contain the answer")
    answer: str = Field(
        description="Answer in the user's language. Put a citation like [S2] after every "
        "sentence that uses a passage."
    )
    citations: list[str] = Field(description="Passage ids used, e.g. ['S1', 'S3']")


GENERATE = """Answer the employee's question using ONLY the passages below.
Rules:
- Write the answer in the language with code "{language}".
- Cite passages with their id in square brackets, e.g. [S1], after each sentence that uses them.
- Be specific: include amounts, limits, deadlines and who to contact when the passages give them.
- If the passages do not contain the answer, set answerable to false and leave answer empty.
  Do not guess and do not use outside knowledge.

Question: {question}

Passages:
{passages}"""


def format_passages(items: list[tuple[str, str, str]]) -> str:
    """items: (id, header, text) -> numbered passage block for prompts."""
    return "\n\n".join(f"[{pid}] ({header})\n{text}" for pid, header, text in items)
