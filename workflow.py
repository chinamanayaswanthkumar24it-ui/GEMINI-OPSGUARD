"""Sequential dataset processing workflow with optional stream simulation."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, Protocol

from modules.data_processor import prepare_records
from modules.risk_analyzer import score_risk


class TriageBackend(Protocol):
    def analyze(self, record: dict[str, object]) -> dict[str, object]: ...


def run_pipeline(
    records: list[dict[str, Any]],
    analyzer: TriageBackend,
    *,
    pause_seconds: float = 0,
    on_result: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Preprocess, analyze, score, and optionally pace a batch of incoming records."""
    if pause_seconds < 0:
        raise ValueError("pause_seconds must be zero or greater.")

    clean_records = prepare_records(records)
    risk_scores = [score_risk(record) for record in clean_records]
    results: list[dict[str, Any]] = []
    for index, (record, risk) in enumerate(zip(clean_records, risk_scores)):
        result = {
            **record,
            "risk": risk,
            "analysis": analyzer.analyze(record),
        }
        results.append(result)
        if on_result is not None:
            on_result(result)
        if pause_seconds and index < len(clean_records) - 1:
            time.sleep(pause_seconds)
    return results
