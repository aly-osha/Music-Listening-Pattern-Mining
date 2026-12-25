"""Compare the from-scratch FP-Growth and Apriori implementations.

Both algorithms are run on the same deterministic transaction sample and must
return identical frequent itemsets. The table records runtime and peak Python
memory for each, which makes the scalability difference explicit: Apriori's
candidate generation grows with the number of frequent items, while FP-Growth
only builds conditional pattern bases.

Example:
    .venv/Scripts/python.exe tools/compare_algorithms.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import tracemalloc
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from algorithms.apriori import apriori  # noqa: E402
from algorithms.fp_growth import fp_growth  # noqa: E402
from preprocessing.data_preprocessing import build_transactions, load_sessions  # noqa: E402


def _run(label: str, func, transactions, min_support: int) -> dict:
    tracemalloc.start()
    started = time.perf_counter()
    result = func(transactions, min_support)
    # fp_growth returns an FPGrowthResult; apriori returns a plain dict.
    itemsets = result.itemsets if hasattr(result, "itemsets") else result
    elapsed = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "algorithm": label,
        "min_support_count": min_support,
        "num_itemsets": len(itemsets),
        "elapsed_seconds": round(elapsed, 3),
        "peak_memory_mb": round(peak / (1024 * 1024), 2),
        "itemsets": itemsets,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare FP-Growth and Apriori.")
    parser.add_argument("--sessions", default=str(ROOT / "dataset" / "processed" / "sessions.parquet"))
    parser.add_argument("--outputs", default=str(ROOT / "outputs"))
    parser.add_argument("--level", default="artist", choices=["artist", "track"])
    parser.add_argument("--sample", type=int, default=10000, help="Transactions to use (0 = all)")
    parser.add_argument(
        "--thresholds",
        nargs="+",
        type=float,
        default=[0.005, 0.01, 0.02],
        help="Minimum support fractions to compare",
    )
    args = parser.parse_args()

    sessions = load_sessions(args.sessions)
    if args.sample and args.sample < len(sessions):
        sessions = sessions.sample(n=args.sample, random_state=42)
    transactions = build_transactions(sessions, item_level=args.level)["items"].tolist()
    num_transactions = len(transactions)

    rows = []
    for fraction in args.thresholds:
        min_support = max(1, int(round(fraction * num_transactions)))
        print(
            f"support={fraction:.3%} ({min_support} transactions), N={num_transactions}",
            flush=True,
        )

        fp_result = _run("FP-Growth", fp_growth, transactions, min_support)
        ap_result = _run("Apriori", apriori, transactions, min_support)

        identical = fp_result["itemsets"] == ap_result["itemsets"]
        print(
            f"  FP-Growth: {fp_result['num_itemsets']:,} itemsets, "
            f"{fp_result['elapsed_seconds']:.2f}s, "
            f"{fp_result['peak_memory_mb']:.1f} MB",
            flush=True,
        )
        print(
            f"  Apriori:  {ap_result['num_itemsets']:,} itemsets, "
            f"{ap_result['elapsed_seconds']:.2f}s, "
            f"{ap_result['peak_memory_mb']:.1f} MB",
            flush=True,
        )
        print(f"  identical itemsets: {identical}", flush=True)

        for result in (fp_result, ap_result):
            rows.append(
                {
                    "item_level": args.level,
                    "num_transactions": num_transactions,
                    "min_support_fraction": fraction,
                    "min_support_count": min_support,
                    "algorithm": result["algorithm"],
                    "num_itemsets": result["num_itemsets"],
                    "elapsed_seconds": result["elapsed_seconds"],
                    "peak_memory_mb": result["peak_memory_mb"],
                    "identical_itemsets": identical,
                }
            )

    frame = pd.DataFrame(rows)
    # Apriori is the slower baseline; report the observed speedup per threshold.
    speedups = []
    for fraction in args.thresholds:
        fp_row = frame[
            (frame["min_support_fraction"] == fraction)
            & (frame["algorithm"] == "FP-Growth")
        ].iloc[0]
        ap_row = frame[
            (frame["min_support_fraction"] == fraction)
            & (frame["algorithm"] == "Apriori")
        ].iloc[0]
        speedups.append(
            {
                "min_support_fraction": fraction,
                "apriori_to_fpgrowth_time_ratio": round(
                    ap_row["elapsed_seconds"] / fp_row["elapsed_seconds"], 2
                ),
            }
        )
    frame["apriori_to_fpgrowth_time_ratio"] = frame["min_support_fraction"].map(
        {s["min_support_fraction"]: s["apriori_to_fpgrowth_time_ratio"] for s in speedups}
    )

    outputs_dir = Path(args.outputs)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    csv_path = outputs_dir / "algorithm_comparison.csv"
    frame.to_csv(csv_path, index=False)

    summary = {
        "item_level": args.level,
        "num_transactions": num_transactions,
        "sample": args.sample or "all",
        "thresholds": args.thresholds,
        "all_itemsets_identical": bool(frame["identical_itemsets"].all()),
        "results": frame.to_dict(orient="records"),
    }
    (outputs_dir / "algorithm_comparison.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"\nWrote {csv_path}", flush=True)


if __name__ == "__main__":
    main()