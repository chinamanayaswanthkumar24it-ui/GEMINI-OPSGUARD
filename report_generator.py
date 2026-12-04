"""Render and persist workflow results in JSON, CSV, and Markdown formats."""

from __future__ import annotations

import csv
import io
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_CSV_COLUMNS = (
    "record_id",
    "criticality",
    "classification_source",
    "risk_score",
    "risk_severity",
    "human_review_required",
    "summary",
    "recommendation",
    "pros",
    "cons",
    "risks",
    "mitigations",
)


def build_json_report(results: list[dict[str, Any]]) -> str:
    return json.dumps({"results": results}, ensure_ascii=False, indent=2)


def build_csv_report(results: list[dict[str, Any]]) -> str:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=_CSV_COLUMNS, extrasaction="ignore")
    writer.writeheader()
    for result in results:
        risk = result["risk"]
        analysis = result["analysis"]
        row = {
            "record_id": result["record_id"],
            "criticality": result["criticality"],
            "classification_source": result["classification_source"],
            "risk_score": risk["score"],
            "risk_severity": risk["severity"],
            "human_review_required": risk["human_review_required"],
            "summary": analysis["summary"],
            "recommendation": analysis["recommendation"],
            "pros": " | ".join(analysis["pros"]),
            "cons": " | ".join(analysis["cons"]),
            "risks": " | ".join(analysis["risks"]),
            "mitigations": " | ".join(analysis["mitigations"]),
        }
        writer.writerow({key: _spreadsheet_safe(value) for key, value in row.items()})
    return output.getvalue()


def build_markdown_report(results: list[dict[str, Any]]) -> str:
    lines = [
        "# OpsGuard Triage: Workflow Criticality and Risk Report",
        "",
        f"Records analyzed: {len(results)}",
        "",
        "> Gemini outputs are advisory. High-risk or consequential decisions require "
        "human review; no actions are executed by this workflow.",
        "",
    ]
    for result in results:
        risk = result["risk"]
        analysis = result["analysis"]
        lines.extend(
            [
                f"## {result['record_id']}",
                "",
                f"- **Criticality:** {result['criticality']} "
                f"({result['classification_source']})",
                f"- **Risk:** {risk['severity']} ({risk['score']}/100)",
                f"- **Human review required:** {risk['human_review_required']}",
                f"- **Summary:** {analysis['summary']}",
                f"- **Recommendation:** {analysis['recommendation']}",
                "",
            ]
        )
        for title, key in (
            ("Pros", "pros"),
            ("Cons", "cons"),
            ("AI-identified risks", "risks"),
            ("Mitigations", "mitigations"),
        ):
            lines.append(f"### {title}")
            lines.extend(f"- {item}" for item in analysis[key])
            lines.append("")
        lines.append("### Deterministic risk factors")
        lines.extend(f"- {factor}" for factor in risk["factors"])
        lines.extend(["", "---", ""])
    return "\n".join(lines)


def export_reports(
    results: list[dict[str, Any]],
    output_directory: Path | None = None,
) -> dict[str, Path]:
    """Write all report formats beneath the requested directory."""
    directory = output_directory or Path(__file__).resolve().parents[1] / "reports"
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_id = uuid.uuid4().hex[:8]
    stem = f"opsguard-report-{timestamp}-{report_id}"
    contents = {
        "json": build_json_report(results),
        "csv": build_csv_report(results),
        "markdown": build_markdown_report(results),
    }
    paths: dict[str, Path] = {}
    for extension, content in contents.items():
        path = directory / f"{stem}.{extension if extension != 'markdown' else 'md'}"
        temporary_path = path.with_suffix(path.suffix + ".tmp")
        temporary_path.write_text(content, encoding="utf-8", newline="")
        temporary_path.replace(path)
        paths[extension] = path
    return paths


def _spreadsheet_safe(value: Any) -> Any:
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value
