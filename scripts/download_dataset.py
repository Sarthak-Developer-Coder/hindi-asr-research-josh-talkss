from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset_sheet import DatasetRow, read_dataset_sheet
from src.utils.download import DownloadResult, download_file


OLD_URL_PREFIX = "https://storage.googleapis.com/joshtalks-data-collection/hq_data/hi/"
NEW_URL_PREFIX = "https://storage.googleapis.com/upload_goai/"


MANIFEST_FIELDNAMES: List[str] = [
    "user_id",
    "recording_id",
    "language",
    "duration",
    "audio_path",
    "transcription_path",
    "metadata_path",
    "audio_url",
    "transcription_url",
    "metadata_url",
    "audio_bytes",
    "transcription_bytes",
    "metadata_bytes",
    "audio_sha256",
    "transcription_sha256",
    "metadata_sha256",
]


def _make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": "joshtalks-asr-downloader/0.1"})
    return s


def _rewrite_to_upload_goai(url: str) -> str:
    u = url.strip()
    if not u:
        return u
    if u.startswith(OLD_URL_PREFIX):
        suffix = u[len(OLD_URL_PREFIX) :]
        return NEW_URL_PREFIX + suffix
    # Backward-compatible fallback for slight path variations.
    m = re.match(r"^https://storage\.googleapis\.com/joshtalks-data-collection/hq_data/hi/(.+)$", u)
    if m:
        return NEW_URL_PREFIX + m.group(1)
    return u


def _download_one(
    row: DatasetRow,
    raw_dir: Path,
    compute_sha256: bool,
    timeout_s: float,
    retries: int,
    rewrite_urls: bool,
) -> Tuple[DatasetRow, Dict[str, DownloadResult]]:
    session = _make_session()

    audio_path = raw_dir / "audio" / f"{row.recording_id}.wav"
    tr_path = raw_dir / "transcriptions" / f"{row.recording_id}.json"
    md_path = raw_dir / "metadata" / f"{row.recording_id}.json"

    audio_url = _rewrite_to_upload_goai(row.rec_url_gcp) if rewrite_urls else row.rec_url_gcp
    tr_url = _rewrite_to_upload_goai(row.transcription_url_gcp) if rewrite_urls else row.transcription_url_gcp
    md_url = _rewrite_to_upload_goai(row.metadata_url_gcp) if rewrite_urls else row.metadata_url_gcp

    results = {
        "audio": download_file(
            url=audio_url,
            out_path=audio_path,
            session=session,
            timeout_s=timeout_s,
            retries=retries,
            compute_sha256=compute_sha256,
            skip_if_exists=True,
        ),
        "transcription": download_file(
            url=tr_url,
            out_path=tr_path,
            session=session,
            timeout_s=timeout_s,
            retries=retries,
            compute_sha256=compute_sha256,
            skip_if_exists=True,
        ),
        "metadata": download_file(
            url=md_url,
            out_path=md_path,
            session=session,
            timeout_s=timeout_s,
            retries=retries,
            compute_sha256=compute_sha256,
            skip_if_exists=True,
        ),
    }

    session.close()
    return row, results


def _write_manifest(out_path: Path, rows: List[Dict[str, str]], fieldnames: List[str]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description="Download Josh Talks dataset assets and build a local manifest")
    p.add_argument("--input", type=Path, required=True, help="Path to exported dataset TSV/CSV")
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw"), help="Where to store downloaded files")
    p.add_argument("--out", type=Path, default=Path("data/processed/manifest.csv"), help="Manifest CSV output")
    p.add_argument("--errors", type=Path, default=Path("reports/download_errors.jsonl"), help="Error log output")
    p.add_argument("--max-rows", type=int, default=0, help="If >0, only process first N rows")
    p.add_argument("--workers", type=int, default=16, help="Parallel download workers")
    p.add_argument("--timeout-s", type=float, default=60.0, help="Per-request timeout")
    p.add_argument("--retries", type=int, default=3, help="Retries per file")
    p.add_argument("--sha256", action="store_true", help="Compute sha256 for downloaded files")
    p.add_argument(
        "--no-rewrite-upload-goai",
        action="store_true",
        help="Disable legacy URL rewrite to upload_goai format",
    )

    args = p.parse_args()

    rows_iter = read_dataset_sheet(args.input)
    rows: List[DatasetRow] = []
    for i, r in enumerate(rows_iter):
        if args.max_rows and i >= args.max_rows:
            break
        if not r.recording_id:
            continue
        rows.append(r)

    args.raw_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.errors.parent.mkdir(parents=True, exist_ok=True)

    manifest_rows: List[Dict[str, str]] = []
    error_count = 0
    first_error_payload: Optional[Dict[str, object]] = None

    with args.errors.open("w", encoding="utf-8") as err_f:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            future_to_row = {
                ex.submit(
                    _download_one,
                    r,
                    args.raw_dir,
                    args.sha256,
                    args.timeout_s,
                    args.retries,
                    not args.no_rewrite_upload_goai,
                ): r
                for r in rows
            }

            for fut in tqdm(as_completed(future_to_row), total=len(future_to_row), desc="Downloading"):
                row = future_to_row[fut]
                try:
                    row, res = fut.result()
                except Exception as e:
                    error_count += 1
                    payload = {
                        "user_id": row.user_id,
                        "recording_id": row.recording_id,
                        "errors": {"worker": {"error": repr(e)}},
                    }
                    if first_error_payload is None:
                        first_error_payload = payload
                    err_f.write(json.dumps(payload, ensure_ascii=False) + "\n")
                    continue

                ok_all = all(v.ok for v in res.values())
                if not ok_all:
                    error_count += 1
                    payload = {
                        "user_id": row.user_id,
                        "recording_id": row.recording_id,
                        "errors": {
                            k: {
                                "url": v.url,
                                "error": v.error,
                                "status_code": v.status_code,
                                "path": str(v.path),
                            }
                            for k, v in res.items()
                            if not v.ok
                        },
                    }
                    if first_error_payload is None:
                        first_error_payload = payload
                    err_f.write(json.dumps(payload, ensure_ascii=False) + "\n")
                    continue

                audio = res["audio"].path
                tr = res["transcription"].path
                md = res["metadata"].path

                manifest_rows.append(
                    {
                        "user_id": row.user_id,
                        "recording_id": row.recording_id,
                        "language": row.language or "",
                        "duration": row.duration or "",
                        "audio_path": str(audio.as_posix()),
                        "transcription_path": str(tr.as_posix()),
                        "metadata_path": str(md.as_posix()),
                        "audio_url": res["audio"].url,
                        "transcription_url": res["transcription"].url,
                        "metadata_url": res["metadata"].url,
                        "audio_bytes": str(res["audio"].bytes_written),
                        "transcription_bytes": str(res["transcription"].bytes_written),
                        "metadata_bytes": str(res["metadata"].bytes_written),
                        "audio_sha256": res["audio"].sha256 or "",
                        "transcription_sha256": res["transcription"].sha256 or "",
                        "metadata_sha256": res["metadata"].sha256 or "",
                    }
                )

    manifest_rows.sort(key=lambda d: d["recording_id"])
    _write_manifest(args.out, manifest_rows, MANIFEST_FIELDNAMES)

    print(f"Done. Downloaded {len(manifest_rows)}/{len(rows)} rows.")
    if error_count:
        print(f"Errors: {error_count} (see {args.errors})")
    if len(rows) > 0 and len(manifest_rows) == 0:
        print("No successful downloads. This usually means the input URLs are invalid/expired or require access.")
        if first_error_payload is not None:
            print("First error (from log):")
            print(json.dumps(first_error_payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
