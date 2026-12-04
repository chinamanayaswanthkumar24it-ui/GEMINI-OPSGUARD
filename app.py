"""Streamlit front end for OpsGuard Triage."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import streamlit as st

from modules.data_loader import RECORD_LIMIT, read_dataset
from modules.data_processor import prepare_records
from modules.gemini_engine import GeminiTriageAnalyst
from modules.report_generator import (
    build_csv_report,
    build_json_report,
    build_markdown_report,
    export_reports,
)
from modules.workflow import run_pipeline

APP_ROOT = Path(__file__).resolve().parent
DEMO_DATASETS = {
    "E-commerce orders (CSV)": APP_ROOT / "data" / "ecommerce.csv",
    "Monitoring events (JSON)": APP_ROOT / "data" / "monitoring.json",
    "Automation tasks (CSV)": APP_ROOT / "data" / "automation_tasks.csv",
}

st.set_page_config(page_title="OpsGuard Triage", page_icon="⚙️", layout="wide")
st.title("OpsGuard Triage — Gemini Workflow Criticality & Risk Scoring")
st.caption("CSV/JSON intake · LangChain + Gemini · rule-based risk scoring · exportable reports")
st.warning(
    "Use synthetic or de-identified data only. Gemini output is advisory; "
    "this app does not execute actions or make professional decisions."
)

source_mode = st.radio("Data source", ("Bundled demo data", "Upload CSV or JSON"), horizontal=True)
if source_mode == "Bundled demo data":
    sample_label = st.selectbox("Choose a demo dataset", list(DEMO_DATASETS))
    sample_path = DEMO_DATASETS[sample_label]
    file_name = sample_path.name
    file_content = sample_path.read_bytes()
else:
    uploaded_file = st.file_uploader("Upload a UTF-8 CSV or JSON file", type=("csv", "json"))
    if uploaded_file is None:
        st.info("Upload a file or switch to a sample dataset to preview and process records.")
        st.stop()
    file_name = uploaded_file.name
    file_content = uploaded_file.getvalue()

try:
    records = read_dataset(file_name, file_content)
    ready_records = prepare_records(records)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

dataset_hash = hashlib.sha256(
    file_name.encode("utf-8") + b"\0" + file_content
).hexdigest()
st.subheader("Dataset preview")
st.write(f"{len(ready_records)} records (maximum {RECORD_LIMIT})")
st.dataframe(ready_records, width="stretch", hide_index=True)

replay_mode = st.checkbox("Replay records one at a time", value=False)
pause_seconds = (
    st.slider("Delay between records (seconds)", min_value=0.0, max_value=5.0, value=1.0, step=0.5)
    if replay_mode
    else 0.0
)

if st.button("Run OpsGuard triage", type="primary"):
    progress = st.progress(0)
    status = st.empty()
    completed: list[dict[str, Any]] = []

    def advance_progress(result: dict[str, Any]) -> None:
        completed.append(result)
        progress.progress(len(completed) / len(ready_records))
        status.write(f"Analyzed {result['record_id']} ({result['risk']['severity']} risk)")

    try:
        results = run_pipeline(
            records,
            GeminiTriageAnalyst(),
            pause_seconds=pause_seconds,
            on_result=advance_progress,
        )
        saved_reports = export_reports(results)
    except (RuntimeError, ValueError, OSError) as exc:
        st.error(str(exc))
    else:
        st.session_state["results"] = results
        st.session_state["report_source"] = dataset_hash
        st.session_state["report_paths"] = {
            key: str(path) for key, path in saved_reports.items()
        }
        st.success(f"Analysis complete. Reports also saved to {saved_reports['json'].parent}.")

if (
    st.session_state.get("report_source") == dataset_hash
    and st.session_state.get("results")
):
    results = st.session_state["results"]
    st.subheader("Triage results")
    st.dataframe(
        [
            {
                "Record": result["record_id"],
                "Criticality": result["criticality"],
                "Risk score": result["risk"]["score"],
                "Severity": result["risk"]["severity"],
                "Human review required": result["risk"]["human_review_required"],
                "Summary": result["analysis"]["summary"],
            }
            for result in results
        ],
        width="stretch",
        hide_index=True,
    )
    report_contents = {
        "JSON": (build_json_report(results), "application/json", "json"),
        "CSV": (build_csv_report(results), "text/csv", "csv"),
        "Markdown": (build_markdown_report(results), "text/markdown", "md"),
    }
    columns = st.columns(len(report_contents))
    for column, (label, (content, mime_type, extension)) in zip(
        columns, report_contents.items()
    ):
        column.download_button(
            f"Download {label}",
            data=content,
            file_name=f"opsguard-report.{extension}",
            mime=mime_type,
            width="stretch",
        )
