"""The assistant's entry point, as specified in the brief:

    from app.answer import answer
    answer("My account got locked. How long until it unlocks by itself?")
    # -> {"answer": str, "citations": list[str], "abstained": bool}

The pipeline (database pool, model clients) is built once, on first use, from the
environment, and reused by every call.
"""

from functools import lru_cache
from typing import Any

from app.core.config import get_settings
from app.rag.pipeline import RagPipeline, build_pipeline


@lru_cache(maxsize=1)
def get_pipeline() -> RagPipeline:
    return build_pipeline(get_settings())


def answer(question: str) -> dict[str, Any]:
    """Answer an employee's IT question from the knowledge base only.

    Returns {"answer": str, "citations": list[str], "abstained": bool}. Raises
    InvalidQuestionError for an empty or overlong question; any other failure returns a safe
    "temporarily unavailable" answer with abstained=True.
    """
    return get_pipeline().answer_question(question)
