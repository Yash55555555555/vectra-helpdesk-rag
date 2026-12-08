"""PII masking.

Applied to employee text before it is sent to OpenAI (embeddings or chat) and to every
log line. Masking is idempotent: masking already-masked text changes nothing.

Known limitation: personal *names* cannot be detected reliably with regular expressions,
so they are not masked here.
"""

import re

_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

# Indian mobile numbers: optional +91 / 91 / 0 prefix, 10 digits starting 6-9,
# with optional space or hyphen separators (e.g. "+91 98765-43210").
_INDIAN_MOBILE = re.compile(r"(?<![\w+])(?:(?:\+|00)?91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}(?!\w)")
# Other international numbers written with a leading "+" (7-14 digits after the country code).
_INTERNATIONAL_PHONE = re.compile(r"(?<![\w+])\+\d{1,3}(?:[\s-]?\d){7,14}(?!\w)")

# Vectra employee IDs, format VX##### (KB-001).
_EMPLOYEE_ID = re.compile(r"\bVX\d{5}\b", re.IGNORECASE)

_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (_EMAIL, "[EMAIL]"),
    (_INDIAN_MOBILE, "[PHONE]"),
    (_INTERNATIONAL_PHONE, "[PHONE]"),
    (_EMPLOYEE_ID, "[EMPLOYEE_ID]"),
)


def mask_pii(text: str) -> str:
    """Replace email addresses, phone numbers and employee IDs with placeholders."""
    for pattern, placeholder in _RULES:
        text = pattern.sub(placeholder, text)
    return text
