"""Deterministic risk scoring and human-review recommendations."""

from __future__ import annotations

import math
import re
from typing import Any

_SENSITIVE_KEYWORDS = (
    "medical",
    "patient",
    "clinical",
    "safety",
    "payment",
    "privacy",
    "security",
    "personal data",
)


def score_risk(record: dict[str, Any]) -> dict[str, Any]:
    """Score operational risk using explicit criticality and transparent factors."""
    criticality = str(record["criticality"])
    score = {"low": 20, "medium": 50, "high": 80}[criticality]
    factors = [f"{criticality.title()} criticality baseline"]
    searchable_text = " ".join(str(value) for value in record.values()).lower()

    amount = _read_amount(record.get("amount"))
    if amount is not None and amount >= 10_000:
        score += 15
        factors.append("High-value amount (10,000 or more)")
    elif amount is not None and amount >= 1_000:
        score += 10
        factors.append("Elevated amount (1,000 or more)")

    if any(term in searchable_text for term in _SENSITIVE_KEYWORDS):
        score += 10
        factors.append("Sensitive or safety-related terms detected")

    score = min(score, 100)
    severity = "low" if score < 35 else "medium" if score < 70 else "high"
    review_required = score >= 70
    mitigations = [
        "Validate the source data and keep an audit trail of the generated analysis."
    ]
    if review_required:
        mitigations.append(
            "Require a qualified human to review and approve any consequential action."
        )
    else:
        mitigations.append(
            "Escalate exceptions or low-confidence outputs to a human reviewer."
        )

    return {
        "score": score,
        "severity": severity,
        "factors": factors,
        "human_review_required": review_required,
        "mitigations": mitigations,
    }


def _read_amount(value: Any) -> float | None:
    if value in (None, ""):
        return None
    normalized = re.sub(r"[$,\s]", "", str(value))
    try:
        amount = float(normalized)
    except ValueError as exc:
        raise ValueError("The amount field must contain a valid number.") from exc
    if not math.isfinite(amount) or amount < 0:
        raise ValueError("The amount field must be a finite, non-negative number.")
    return amount
