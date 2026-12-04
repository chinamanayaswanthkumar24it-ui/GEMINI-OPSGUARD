"""Normalize and validate records before classification and analysis."""

from __future__ import annotations

import math
import re
from typing import Any

from modules.task_classifier import detect_criticality

_WHITESPACE_RUN = re.compile(r"\s+")


def prepare_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Trim flat records, assign stable per-batch IDs, and classify each task."""
    processed: list[dict[str, Any]] = []
    for index, raw_record in enumerate(records, start=1):
        if not isinstance(raw_record, dict):
            raise ValueError(f"Record {index} must be an object.")

        normalized: dict[str, Any] = {}
        for raw_key, value in raw_record.items():
            if not isinstance(raw_key, str) or not raw_key.strip():
                raise ValueError(f"Record {index} contains an empty field name.")
            key = _WHITESPACE_RUN.sub("_", raw_key.strip().lower())
            if key in normalized:
                raise ValueError(f"Record {index} has duplicate field '{key}'.")
            if isinstance(value, (dict, list)):
                raise ValueError(
                    f"Record {index}, field '{key}' must contain a scalar value."
                )
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"Record {index}, field '{key}' is not a finite number.")
            normalized[key] = value.strip() if isinstance(value, str) else value

        if not any(value not in (None, "") for value in normalized.values()):
            continue

        record_id = next(
            (
                str(normalized[field]).strip()
                for field in ("record_id", "id", "order_id")
                if normalized.get(field) not in (None, "")
            ),
            f"record-{index:04d}",
        )
        normalized["record_id"] = record_id
        criticality, classification_source = detect_criticality(normalized)
        normalized["criticality"] = criticality
        normalized["classification_source"] = classification_source
        processed.append(normalized)

    if not processed:
        raise ValueError("No non-empty records were found.")
    return processed
