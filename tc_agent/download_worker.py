"""Background-safe wrapper for on-demand meteorological downloads."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from .api_downloader import ExternalDataDownloader, SupplementalDownloadRequest


def main() -> int:
    if len(sys.argv) < 3:
        print("usage: python -m tc_agent.download_worker REQUEST_JSON CACHE_DIR", file=sys.stderr)
        return 2
    request_path = Path(sys.argv[1])
    cache_dir = Path(sys.argv[2])
    job_dir = request_path.parent
    status_path = job_dir / "job_status.json"
    raw = json.loads(request_path.read_text(encoding="utf-8"))
    request = SupplementalDownloadRequest(**raw)
    write_status(status_path, {"status": "running", "pid": os.getpid(), "request": raw})
    try:
        result = ExternalDataDownloader(cache_dir=cache_dir).ensure_supplemental_sync(request)
        status = "completed" if result.get("processed_paths") or result.get("paths") else "completed_no_data"
        write_status(status_path, {"status": status, "pid": os.getpid(), "request": raw, "result": result})
        return 0
    except Exception as exc:
        write_status(status_path, {"status": "failed", "pid": os.getpid(), "request": raw, "error": str(exc)})
        return 1


def write_status(path: Path, payload: dict) -> None:
    payload = {**payload, "updated_at": time.time()}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
