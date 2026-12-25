"""End-to-end pipeline: preprocess -> mine -> validate.

Run from the project root:

    .venv/Scripts/python.exe tools/run_pipeline.py

Steps:
  1. Clean the raw Last.fm extract and build 30-minute listening sessions.
  2. Mine artist- and track-level frequent itemsets/rules with FP-Growth.
  3. Run the unit/integration test suite (including the mlxtend cross-check).

Use --skip-preprocessing when dataset/processed/sessions.parquet is already
current, and --skip-mining when outputs/*.csv are already generated.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "dataset" / "processed" / "sessions.parquet"
RAW = ROOT / "dataset" / "raw" / "lastfm-dataset-1k.snappy.parquet"


def run(command: list[str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True, cwd=ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full project pipeline.")
    parser.add_argument("--skip-preprocessing", action="store_true")
    parser.add_argument("--skip-mining", action="store_true")
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()

    python = sys.executable

    if not args.skip_preprocessing:
        if not RAW.exists():
            raise FileNotFoundError(
                f"Raw dataset not found: {RAW}. Run tools/download_dataset.py first."
            )
        run(
            [
                python, "-c",
                "from preprocessing.data_preprocessing import prepare_dataset; "
                f"prepare_dataset(r'{RAW}', r'{PROCESSED.parent}', gap_minutes=30)",
            ]
        )

    if not args.skip_mining:
        run(
            [
                python, "tools/run_mining.py",
                "--min-support", "0.001",
                "--min-confidence", "0.25",
                "--min-lift", "1.0",
                "--max-len", "4",
            ]
        )

    if not args.skip_tests:
        run([python, "-m", "pytest", "tests", "-q"])


if __name__ == "__main__":
    main()