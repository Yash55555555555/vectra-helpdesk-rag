import json
import logging

import pytest

from app.core.logging import JsonFormatter
from app.core.security import mask_pii

ACCEPTANCE_Q5 = (
    "Hi, I'm Anand Sharma (anand.sharma@vectralogistics.example, +91 9876543210). "
    "Company mail doesn't show up in my iPhone's built-in Mail app. How do I fix it?"
)


def test_acceptance_question_5_is_masked() -> None:
    masked = mask_pii(ACCEPTANCE_Q5)
    assert "anand.sharma@" not in masked and "9876543210" not in masked
    assert "[EMAIL]" in masked and "[PHONE]" in masked
    assert "iPhone's built-in Mail app" in masked  # the actual question survives


@pytest.mark.parametrize(
    "phone",
    ["+91 9876543210", "+91-98765-43210", "9876543210", "09876543210", "919876543210", "+1 415 555 0100", "+44 20 7946 0958"],
)
def test_phone_formats_are_masked(phone: str) -> None:
    assert mask_pii(f"call me on {phone} please") == "call me on [PHONE] please"


@pytest.mark.parametrize(
    "text",
    [
        "call ext. 4357",
        "error 0x80070005",
        "effective 2026-04-01",
        "port 10443",
        "UDP 51820 blocked",
        "ZT-401 and ZT-503",
        "P1 is 15 minutes, 4 hours",
    ],
)
def test_knowledge_base_facts_are_not_masked(text: str) -> None:
    assert mask_pii(text) == text


def test_employee_id_is_masked() -> None:
    assert mask_pii("my id is VX12345") == "my id is [EMPLOYEE_ID]"


def test_masking_is_idempotent() -> None:
    once = mask_pii(ACCEPTANCE_Q5)
    assert mask_pii(once) == once


def test_log_formatter_masks_message_and_extra_fields() -> None:
    record = logging.makeLogRecord(
        {"name": "t", "levelname": "INFO", "msg": "user a.b@example.com", "requester": {"phone": "+91 9876543210"}}
    )
    payload = json.loads(JsonFormatter().format(record))
    assert payload["event"] == "user [EMAIL]"
    assert payload["requester"] == {"phone": "[PHONE]"}
