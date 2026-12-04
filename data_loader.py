"""Read bounded CSV and JSON datasets into record dictionaries."""

from __future__ import annotations

import csv
import io
import json
from typing import Any

INPUT_BYTE_LIMIT = 5_000_000
RECORD_LIMIT = 500
ALLOWED_EXTENSIONS = {".csv", ".json"}


def read_dataset(file_name: str, content: bytes) -> list[dict[str, Any]]:
    """Parse a UTF-8 CSV or JSON file and reject unsupported or oversized input."""
    suffix = file_name.lower().rsplit(".", maxsplit=1)
    extension = f".{suffix[-1]}" if len(suffix) == 2 else ""
    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError("Choose a CSV or JSON file.")
    if len(content) > INPUT_BYTE_LIMIT:
        raise ValueError("Input file exceeds the 5 MB limit.")

    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Input must be encoded as UTF-8.") from exc

    if extension == ".csv":
        records = _read_csv(text)
    else:
        records = _read_json(text)

    if not records:
        raise ValueError("The input file contains no records.")
    if len(records) > RECORD_LIMIT:
        raise ValueError(f"Input may contain at most {RECORD_LIMIT} records.")
    return records


def _read_csv(text: str) -> list[dict[str, Any]]:
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames or any(not name.strip() for name in reader.fieldnames):
        raise ValueError("CSV must have a header row with non-empty column names.")
    normalized_headers = [name.strip().lower() for name in reader.fieldnames]
    if len(normalized_headers) != len(set(normalized_headers)):
        raise ValueError("CSV column names must be unique, ignoring case and whitespace.")

    records: list[dict[str, Any]] = []
    for row_number, row in enumerate(reader, start=2):
        if None in row:
            raise ValueError(f"CSV row {row_number} has more values than the header.")
        records.append(dict(row))
        if len(records) > RECORD_LIMIT:
            raise ValueError(f"Input may contain at most {RECORD_LIMIT} records.")
    return records


def _read_json(text: str) -> list[dict[str, Any]]:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON: {exc.msg}.") from exc

    if isinstance(payload, dict) and isinstance(payload.get("records"), list):
        rows = payload["records"]
    elif isinstance(payload, list):
        rows = payload
    elif isinstance(payload, dict):
        rows = [payload]
    else:
        raise ValueError("JSON must contain an object or an array of record objects.")

    if len(rows) > RECORD_LIMIT:
        raise ValueError(f"Input may contain at most {RECORD_LIMIT} records.")
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError("Every JSON record must be an object.")
    return rows
