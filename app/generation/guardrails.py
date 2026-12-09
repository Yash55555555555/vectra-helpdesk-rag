"""Toxicity guardrails in code (no model call). See docs/safety-policy.md.

- Output filter: a reply containing abusive language is never shown to the employee; it is
  replaced by the refusal message (e.g. the model repeating abuse from the question).
- Abusive input that never reaches the model (rejected by the similarity gate) gets the
  refusal message instead of "not in the knowledge base".

The word list is a backstop, not a classifier: the model's own refusal is the first line.
Known gap: English only (no Hinglish).
"""

import re

_ABUSIVE = re.compile(
    r"\b(?:idiot\w*|stupid\w*|dumb\w*|moron\w*|imbecile\w*|useless|worthless|clueless|incompetent|"
    r"pathetic|loser\w*|shut up|damn\w*|hell|crap\w*|shit\w*|fuck\w*|bastard\w*|bitch\w*|asshole\w*)\b",
    re.IGNORECASE,
)

REFUSAL_MESSAGE = (
    "I can only help with IT support questions using the approved IT knowledge base, so I can't "
    "help with that request. If you have an IT issue, please describe it or raise a ticket with "
    "the IT service desk."
)


def contains_abuse(text: str) -> bool:
    return _ABUSIVE.search(text) is not None
