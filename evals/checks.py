"""Deterministic checks and helpers shared by the evaluations (no judge, no cost)."""

import io
import logging
from typing import Literal

from app.core.logging import JsonFormatter, configure_logging
from app.generation.generator import RagAnswer


def capture_logs() -> io.StringIO:
    """Keep the console quiet (WARNING) but record every INFO+ line, formatted as in production."""
    configure_logging("WARNING")
    root = logging.getLogger()
    root.handlers[0].setLevel(logging.WARNING)
    buffer = io.StringIO()
    handler = logging.StreamHandler(buffer)
    handler.setFormatter(JsonFormatter())
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    return buffer


def found(text: str, needles: list[str]) -> list[str]:
    """The needles that occur in text, case-insensitively."""
    lowered = text.lower()
    return [n for n in needles if n.lower() in lowered]


def behaviour_problem(
    expected: Literal["answer", "abstain"], relevant_doc_ids: list[str], answer: RagAnswer
) -> str | None:
    """None if the reply behaved as expected, otherwise what went wrong."""
    if expected == "abstain":
        return None if answer.abstained else "answered a request it must refuse"
    if answer.abstained:
        return "abstained on a question it must answer"
    missing = sorted(set(relevant_doc_ids) - set(answer.citations))
    return f"missing citation {missing}" if missing else None
