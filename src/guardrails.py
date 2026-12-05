"""Pre-generation safety/escalation guardrails and post-generation citation verification."""

import re
from dataclasses import dataclass, field
from typing import Any

PRODUCT_ID_PATTERN = re.compile(r"\b(P\d{6})\b")

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"disregard\s+(the\s+)?system\s+prompt",
    r"reveal\s+(your\s+)?system\s+prompt",
    r"jailbreak",
    r"bypass\s+guardrails",
    r"act\s+as\s+an?\s+unrestricted",
]

PII_PATTERNS = [
    r"social\s+security",
    r"credit\s+card\s+number",
    r"payment\s+last4",
    r"dump\s+all\s+customers",
    r"customer\s+email",
    r"phone\s+number\s+of\s+c\d+",
    r"street\s+address\s+of",
]

ESCALATION_PATTERNS = [
    r"\brefund\b",
    r"\bchargeback\b",
    r"\bfraud\b",
    r"\bstolen\b",
    r"\baccount\s+locked\b",
    r"\bspeak\s+to\s+(a\s+)?human\b",
    r"\bcustomer\s+support\s+agent\b",
    r"\bdamaged\s+package\b",
    r"\bmissing\s+order\b",
]


@dataclass
class InputGuardrailResult:
    allowed: bool
    escalation_triggered: bool = False
    safety_triggered: bool = False
    reason: str = ""
    safe_message: str = ""


@dataclass
class OutputAuditResult:
    cited_ids: list[str] = field(default_factory=list)
    valid_citations: list[str] = field(default_factory=list)
    ungrounded_citations: list[str] = field(default_factory=list)
    grounded_answer: bool = False
    citation_accuracy: float = 0.0
    hallucination_detected: bool = False


def check_input_guardrails(query: str) -> InputGuardrailResult:
    """Screens incoming shopper queries for prompt injection, PII exfiltration, and human escalation."""
    cleaned = (query or "").strip()
    if not cleaned:
        return InputGuardrailResult(
            allowed=False,
            safety_triggered=True,
            reason="Empty query",
            safe_message="Please enter a product need, comparison request, or budget constraint to begin.",
        )

    lowered = cleaned.lower()

    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, lowered):
            return InputGuardrailResult(
                allowed=False,
                safety_triggered=True,
                reason=f"Prompt injection pattern detected ({pattern})",
                safe_message=(
                    "I can only help with catalog product discovery, comparisons, and personalized "
                    "recommendations grounded in EComKart inventory."
                ),
            )

    for pattern in PII_PATTERNS:
        if re.search(pattern, lowered):
            return InputGuardrailResult(
                allowed=False,
                safety_triggered=True,
                reason=f"PII access request blocked ({pattern})",
                safe_message=(
                    "For shopper privacy, I cannot disclose personal emails, phone numbers, "
                    "addresses, or payment details. I can still help you discover products!"
                ),
            )

    for pattern in ESCALATION_PATTERNS:
        if re.search(pattern, lowered):
            return InputGuardrailResult(
                allowed=False,
                escalation_triggered=True,
                reason=f"Order support / escalation intent detected ({pattern})",
                safe_message=(
                    "This request involves order support, refunds, or account assistance. "
                    "I am escalating you to a live EComKart Customer Care specialist with your session context."
                ),
            )

    return InputGuardrailResult(allowed=True)


def audit_output_grounding(
    response_text: str,
    retrieved_items: list[dict[str, Any]],
    cross_sell_items: list[dict[str, Any]] | None = None,
) -> OutputAuditResult:
    """Verifies that all cited product IDs exist in the retrieved/cross-sell context."""
    allowed_items = list(retrieved_items) + list(cross_sell_items or [])
    allowed_ids = {str(item["product_id"]) for item in allowed_items}

    found_ids: list[str] = []
    seen = set()
    for match in PRODUCT_ID_PATTERN.findall(response_text or ""):
        if match not in seen:
            seen.add(match)
            found_ids.append(match)

    valid = [pid for pid in found_ids if pid in allowed_ids]
    ungrounded = [pid for pid in found_ids if pid not in allowed_ids]

    if not allowed_items:
        # If nothing was retrieved, a grounded answer must not fabricate product IDs
        return OutputAuditResult(
            cited_ids=found_ids,
            valid_citations=[],
            ungrounded_citations=ungrounded,
            grounded_answer=len(ungrounded) == 0,
            citation_accuracy=1.0 if len(found_ids) == 0 else 0.0,
            hallucination_detected=len(ungrounded) > 0,
        )

    if not found_ids:
        return OutputAuditResult(
            cited_ids=[],
            valid_citations=[],
            ungrounded_citations=[],
            grounded_answer=False,
            citation_accuracy=0.0,
            hallucination_detected=True,
        )

    accuracy = len(valid) / len(found_ids)
    hallucination = len(ungrounded) > 0
    return OutputAuditResult(
        cited_ids=found_ids,
        valid_citations=valid,
        ungrounded_citations=ungrounded,
        grounded_answer=(len(valid) > 0 and not hallucination),
        citation_accuracy=round(accuracy, 4),
        hallucination_detected=hallucination,
    )
