"""Download the Last.fm 1K user dataset (real listening records).

Sources
-------
1. Convenience parquet release used here:
   https://github.com/eifuentes/lastfm-dataset-1K/releases/download/v1.0/lastfm-dataset-1k.snappy.parquet
   (877.4 MB; 19,098,853 rows)

2. Original archive published by Òscar Celma:
   http://ocelma.net/MusicRecommendationDataset/lastfm-1K.html
   and Zenodo record 6090214:
   https://zenodo.org/records/6090214
   lastfm-dataset-1K.tar.gz (672.7 MB, MD5 a79a6808f54f73354789a9fb02cb1e41)

License
-------
The data is distributed with permission of Last.fm. Keep the original
dataset untouched and store processed data separately.

Usage:
    .venv/Scripts/python.exe tools/download_dataset.py
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "dataset" / "raw"
DEST = RAW_DIR / "lastfm-dataset-1k.snappy.parquet"

PARQUET_URL = (
    "https://github.com/eifuentes/lastfm-dataset-1K/releases/download/v1.0/"
    "lastfm-dataset-1k.snappy.parquet"
)
EXPECTED_ROWS = 19_098_853


def download(url: str, destination: Path, force: bool = False) -> None:
    if destination.exists() and not force:
        print(f"Already exists: {destination} ({destination.stat().st_size / 1e6:.1f} MB)")
        print("Re-download with --force if you need a fresh copy.")
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}")
    started = time.perf_counter()

    # Streamed download with simple progress reporting
    with urllib.request.urlopen(url) as response, destination.open("wb") as handle:
        total = int(response.headers.get("Content-Length", 0))
        downloaded = 0
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
            downloaded += len(chunk)
            if total and (downloaded % (50 * 1024 * 1024) < 1024 * 1024):
                print(f"  {downloaded / 1e6:.1f} / {total / 1e6:.1f} MB", flush=True)

    print(f"Finished in {time.perf_counter() - started:.1f}s -> {destination}")


def verify(path: Path) -> bool:
    try:
        import pyarrow.parquet as pq
    except ImportError:
        print("pyarrow is not installed; skipping row-count verification.")
        return True

    metadata = pq.ParquetFile(path).metadata
    rows = metadata.num_rows
    print(f"Rows: {rows:,} (row groups: {metadata.num_row_groups})")
    if rows != EXPECTED_ROWS:
        print(
            f"WARNING: expected {EXPECTED_ROWS:,} rows for the 1K dataset; "
            "found a different extract. Inspect before use.",
            flush=True,
        )
        return False
    print("Row count matches the Last.fm 1K dataset.")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Download the Last.fm 1K dataset.")
    parser.add_argument("--force", action="store_true", help="Re-download even if the file exists")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    download(PARQUET_URL, DEST, force=args.force)
    ok = verify(DEST)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())