"""Run the full mining pipeline and persist results.

Examples
--------
Mine both levels on the full session table with the project defaults:

    .venv/Scripts/python.exe tools/run_mining.py

Mine a 200k-session sample at 0.5% support (fast exploration):

    .venv/Scripts/python.exe tools/run_mining.py --limit 200000 --min-support 0.005

Outputs
-------
outputs/frequent_itemsets_artist.csv
outputs/association_rules_artist.csv
outputs/frequent_itemsets_track.csv
outputs/association_rules_track.csv
outputs/mining_summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import tracemalloc
from pathlib import Path

import pandas as pd

# Allow running as ``python tools/run_mining.py`` from the project root.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from algorithms.association_rules import generate_rules  # noqa: E402
from algorithms.fp_growth import fp_growth  # noqa: E402
from preprocessing.data_preprocessing import build_transactions, load_sessions  # noqa: E402


def mine_level(
    sessions: pd.DataFrame,
    item_level: str,
    min_support_fraction: float,
    min_confidence: float,
    min_lift: float,
    max_itemset_len: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Mine one item level and return (itemsets_df, rules_df, metrics)."""
    transactions_df = build_transactions(sessions, item_level=item_level)
    transactions = transactions_df["items"].tolist()
    num_transactions = len(transactions)
    min_support_count = max(1, int(round(min_support_fraction * num_transactions)))

    tracemalloc.start()
    started = time.perf_counter()
    result = fp_growth(
        transactions,
        min_support=min_support_count,
        max_itemset_len=max_itemset_len,
    )
    elapsed = time.perf_counter() - started
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    rules = generate_rules(
        result.itemsets,
        num_transactions=result.num_transactions,
        min_confidence=min_confidence,
        min_lift=min_lift,
    )

    itemsets_rows = []
    for itemset, support in result.itemsets.items():
        itemsets_rows.append(
            {
                "items": " + ".join(sorted(itemset)),
                "items_json": json.dumps(sorted(itemset)),
                "item_count": len(itemset),
                "support_count": support,
                "support_pct": support / result.num_transactions if result.num_transactions else 0.0,
            }
        )
    itemsets_df = pd.DataFrame(itemsets_rows)
    if not itemsets_df.empty:
        itemsets_df = itemsets_df.sort_values(
            ["support_count", "item_count"], ascending=[False, True]
        ).reset_index(drop=True)

    rules_rows = []
    for rule in rules:
        rules_rows.append(
            {
                "antecedent": " + ".join(rule.antecedent),
                "consequent": " + ".join(rule.consequent),
                "antecedent_json": json.dumps(list(rule.antecedent)),
                "consequent_json": json.dumps(list(rule.consequent)),
                "antecedent_support": rule.antecedent_support,
                "consequent_support": rule.consequent_support,
                "support_count": rule.support_count,
                "support": rule.support,
                "confidence": rule.confidence,
                "lift": rule.lift,
                "leverage": rule.leverage,
                "conviction": rule.conviction,
                "rule_length": rule.rule_length,
            }
        )
    rules_df = pd.DataFrame(rules_rows)
    if not rules_df.empty:
        rules_df = rules_df.sort_values(
            ["lift", "confidence", "support_count"], ascending=[False, False, False]
        ).reset_index(drop=True)

    metrics = {
        "item_level": item_level,
        "num_transactions": int(result.num_transactions),
        "min_support_fraction": float(min_support_fraction),
        "min_support_count": int(min_support_count),
        "min_confidence": float(min_confidence),
        "min_lift": float(min_lift),
        "max_itemset_len": int(max_itemset_len),
        "num_frequent_itemsets": int(len(result.itemsets)),
        "num_rules": int(len(rules)),
        "elapsed_seconds": round(elapsed, 3),
        "peak_memory_mb": round(peak / (1024 * 1024), 2),
        "empty_transactions": int(result.empty_transactions),
        "duplicate_transactions_kept": int(result.duplicate_transactions_kept),
        "max_itemset_size_mined": int(
            max((len(itemset) for itemset in result.itemsets), default=0)
        ),
    }
    return itemsets_df, rules_df, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FP-Growth on the Last.fm sessions.")
    parser.add_argument("--sessions", default=str(ROOT / "dataset" / "processed" / "sessions.parquet"))
    parser.add_argument("--outputs", default=str(ROOT / "outputs"))
    parser.add_argument("--levels", nargs="+", default=["artist", "track"])
    parser.add_argument("--min-support", type=float, default=0.001, help="Minimum support fraction (0.001 = 0.1%%)")
    parser.add_argument("--min-confidence", type=float, default=0.25)
    parser.add_argument("--min-lift", type=float, default=1.0)
    parser.add_argument("--max-len", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="Use at most N sessions (0 = all)")
    args = parser.parse_args()

    sessions = load_sessions(args.sessions)
    if args.limit and args.limit < len(sessions):
        # Deterministic sample so repeated runs are reproducible.
        sessions = sessions.sample(n=args.limit, random_state=42)

    outputs_dir = Path(args.outputs)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "source_sessions_file": str(args.sessions),
        "sessions_used": int(len(sessions)),
        "config": {
            "min_support_fraction": args.min_support,
            "min_confidence": args.min_confidence,
            "min_lift": args.min_lift,
            "max_itemset_len": args.max_len,
        },
        "levels": {},
    }

    for level in args.levels:
        print(f"Mining {level} transactions...", flush=True)
        itemsets_df, rules_df, metrics = mine_level(
            sessions=sessions,
            item_level=level,
            min_support_fraction=args.min_support,
            min_confidence=args.min_confidence,
            min_lift=args.min_lift,
            max_itemset_len=args.max_len,
        )
        summary["levels"][level] = metrics

        itemsets_path = outputs_dir / f"frequent_itemsets_{level}.csv"
        rules_path = outputs_dir / f"association_rules_{level}.csv"
        itemsets_df.to_csv(itemsets_path, index=False)
        rules_df.to_csv(rules_path, index=False)
        metrics["itemsets_file"] = str(itemsets_path)
        metrics["rules_file"] = str(rules_path)
        print(
            f"  {metrics['num_frequent_itemsets']:,} itemsets, "
            f"{metrics['num_rules']:,} rules in {metrics['elapsed_seconds']:.1f}s "
            f"(peak {metrics['peak_memory_mb']:.1f} MB)",
            flush=True,
        )

    summary_path = outputs_dir / "mining_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()