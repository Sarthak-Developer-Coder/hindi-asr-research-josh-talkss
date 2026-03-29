from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional


@dataclass(frozen=True)
class DatasetRow:
    user_id: str
    recording_id: str
    language: Optional[str]
    duration: Optional[str]
    rec_url_gcp: str
    transcription_url_gcp: str
    metadata_url_gcp: str


REQUIRED_COLUMNS = {
    "user_id",
    "recording_id",
}

URL_COLUMN_ALIASES = {
    "rec_url_gcp": ["rec_url_gcp", "rec_url"],
    "transcription_url_gcp": ["transcription_url_gcp", "transcription_url"],
    "metadata_url_gcp": ["metadata_url_gcp", "metadata_url"],
}


def _pick_first_present(row: dict[str, str], aliases: list[str]) -> str:
    for key in aliases:
        if key in row and row.get(key):
            return (row.get(key) or "").strip()
    return ""


def _sniff_dialect(sample: str) -> csv.Dialect:
    sniffer = csv.Sniffer()
    try:
        return sniffer.sniff(sample, delimiters=["\t", ",", ";", "|"])
    except Exception:  # noqa: BLE001
        return csv.excel_tab


def read_dataset_sheet(path: Path, *, encoding: str = "utf-8") -> Iterable[DatasetRow]:
    text = path.read_text(encoding=encoding, errors="replace")
    sample = text[: 64 * 1024]
    dialect = _sniff_dialect(sample)

    reader = csv.DictReader(text.splitlines(), dialect=dialect)
    if reader.fieldnames is None:
        raise ValueError("No header found in dataset sheet")

    # Handle common export artifacts like BOM and stray whitespace in headers.
    normalized_fieldnames = [f.strip().lstrip("\ufeff") for f in reader.fieldnames]
    reader.fieldnames = normalized_fieldnames

    missing_required = REQUIRED_COLUMNS.difference(set(normalized_fieldnames))
    if missing_required:
        raise ValueError(f"Missing required columns: {sorted(missing_required)}")

    missing_url_groups = []
    for canonical_name, aliases in URL_COLUMN_ALIASES.items():
        if not any(alias in normalized_fieldnames for alias in aliases):
            missing_url_groups.append(f"{canonical_name} (aliases: {aliases})")

    if missing_url_groups:
        raise ValueError(f"Missing required URL columns: {missing_url_groups}")

    for row in reader:
        normalized_row = {k.strip().lstrip("\ufeff"): v for k, v in row.items() if k is not None}
        yield DatasetRow(
            user_id=(normalized_row.get("user_id") or "").strip(),
            recording_id=(normalized_row.get("recording_id") or "").strip(),
            language=(normalized_row.get("language") or "").strip() or None,
            duration=(normalized_row.get("duration") or "").strip() or None,
            rec_url_gcp=_pick_first_present(normalized_row, URL_COLUMN_ALIASES["rec_url_gcp"]),
            transcription_url_gcp=_pick_first_present(
                normalized_row, URL_COLUMN_ALIASES["transcription_url_gcp"]
            ),
            metadata_url_gcp=_pick_first_present(normalized_row, URL_COLUMN_ALIASES["metadata_url_gcp"]),
        )
