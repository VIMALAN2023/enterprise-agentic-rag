"""Prompts and structured-output schemas for each step of the agent."""

from pydantic import BaseModel, Field

SYSTEM = (
    "You are the internal knowledge assistant of Northwind Robotics, a fictional company. "
    "You only answer from the company documents you are given, never from general knowledge."
)


# ---- 1. Understand the question ----
class QueryAnalysis(BaseModel):
    language: str = Field(description="ISO 639-1 code of the language the user wrote in")
    standalone_question: str = Field(
        default="",
        description="The question rewritten to be understood without the conversation, in "
        "the user's language. Identical to the question if it already stands alone",
    )
    search_query: str = Field(
        description="Standalone English search query with the key terms and synonyms"
    )
    no_answer_message: str = Field(
        description="One polite sentence, in the user's language, saying the documents do not "
        "contain this information and suggesting they contact HR, IT or Finance as relevant"
    )


ANALYZE = """Analyse the employee question below.
- Detect the language it is written in.
- If it is a follow-up to the conversation (e.g. "and for Paris?", "what about contractors?",
  "who approves it?"), rewrite it as a standalone question that keeps the topic, names and
  numbers it refers to. Otherwise keep it as it is.
- Turn the standalone question into a concise English search query for an internal policy
  search engine. Keep numbers, names and codes; add one or two useful synonyms.
{history}
Question: {question}"""


def format_history(turns: list[tuple[str, str]]) -> str:
    """Earlier (question, answer) pairs as a prompt block; empty when there are none."""
    if not turns:
        return ""
    lines = [f"Q: {q}\nA: {a}" for q, a in turns]
    return "\nConversation so far (oldest first):\n" + "\n\n".join(lines) + "\n"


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
- Write the whole answer in {language}, even when the passages are in another language:
  translate what you use from them.
- Cite passages with their id in square brackets, e.g. [S1], after each sentence that uses them.
- Be specific: include amounts, limits, deadlines and who to contact when the passages give them.
- Answer completely: also state the conditions the passages attach to the answer, even if the
  question doesn't ask for them. For example, with "who approves X", also give the number of
  quotes or documents required; with "how many days", also give the approval needed. If the
  answer comes from a table row, include every column of that row.
- If the passages do not contain the answer, set answerable to false and leave answer empty.
  Do not guess and do not use outside knowledge.

Question: {question}

Passages:
{passages}"""


_LANGUAGE_NAMES = {
    "en": "English",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "it": "Italian",
    "nl": "Dutch",
    "pt": "Portuguese",
    "pl": "Polish",
    "hi": "Hindi",
    "ta": "Tamil",
}


def language_name(code: str) -> str:
    """'de' -> 'German (de)'. Models follow a named language more reliably than a bare code."""
    name = _LANGUAGE_NAMES.get(code.lower())
    return f"{name} ({code})" if name else f'the language with ISO code "{code}"'


def format_passages(items: list[tuple[str, str, str]]) -> str:
    """items: (id, header, text) -> numbered passage block for prompts."""
    return "\n\n".join(f"[{pid}] ({header})\n{text}" for pid, header, text in items)
