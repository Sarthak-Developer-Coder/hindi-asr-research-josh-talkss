from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import requests


@dataclass(frozen=True)
class DownloadResult:
    ok: bool
    path: Path
    url: str
    bytes_written: int
    sha256: Optional[str]
    error: Optional[str]
    status_code: Optional[int]


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(
    *,
    url: str,
    out_path: Path,
    session: requests.Session,
    timeout_s: float = 60.0,
    retries: int = 3,
    backoff_s: float = 1.0,
    compute_sha256: bool = False,
    skip_if_exists: bool = True,
) -> DownloadResult:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if skip_if_exists and out_path.exists() and out_path.stat().st_size > 0:
        return DownloadResult(
            ok=True,
            path=out_path,
            url=url,
            bytes_written=out_path.stat().st_size,
            sha256=_sha256_file(out_path) if compute_sha256 else None,
            error=None,
            status_code=None,
        )

    tmp_path = out_path.with_suffix(out_path.suffix + ".partial")

    last_err: Optional[str] = None
    last_status: Optional[int] = None

    for attempt in range(retries + 1):
        try:
            with session.get(url, stream=True, timeout=timeout_s) as r:
                last_status = r.status_code
                r.raise_for_status()

                bytes_written = 0
                with tmp_path.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 256):
                        if not chunk:
                            continue
                        f.write(chunk)
                        bytes_written += len(chunk)

                if bytes_written <= 0:
                    raise RuntimeError("Downloaded 0 bytes")

                os.replace(tmp_path, out_path)
                sha = _sha256_file(out_path) if compute_sha256 else None

                return DownloadResult(
                    ok=True,
                    path=out_path,
                    url=url,
                    bytes_written=bytes_written,
                    sha256=sha,
                    error=None,
                    status_code=r.status_code,
                )
        except Exception as e:  # noqa: BLE001
            last_err = str(e)
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass

            if attempt < retries:
                time.sleep(backoff_s * (2**attempt))
                continue

            return DownloadResult(
                ok=False,
                path=out_path,
                url=url,
                bytes_written=0,
                sha256=None,
                error=last_err,
                status_code=last_status,
            )

    return DownloadResult(
        ok=False,
        path=out_path,
        url=url,
        bytes_written=0,
        sha256=None,
        error=last_err or "Unknown error",
        status_code=last_status,
    )
