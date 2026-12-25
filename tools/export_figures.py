"""Export static PNG figures for the README using Matplotlib.

The Streamlit app uses Plotly for interactive charts; this script produces a
few static images for documentation and for environments without a browser.

Usage:
    .venv/Scripts/python.exe tools/export_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"


def main() -> None:
    itemsets = pd.read_csv(OUTPUTS / "frequent_itemsets_artist.csv")
    rules = pd.read_csv(OUTPUTS / "association_rules_artist.csv")
    FIGURES.mkdir(parents=True, exist_ok=True)

    singles = itemsets[itemsets["item_count"] == 1].nlargest(15, "support_count")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(singles["items"][::-1], singles["support_count"][::-1], color="#6c5ce7")
    ax.set_xlabel("Sessions containing the artist")
    ax.set_ylabel("")
    ax.set_title("Top 15 artists by session support (Last.fm 1K)")
    fig.tight_layout()
    fig.savefig(FIGURES / "top_artists.png", dpi=150)
    plt.close(fig)

    pairs = itemsets[itemsets["item_count"] == 2].nlargest(15, "support_count")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(pairs["items"][::-1], pairs["support_count"][::-1], color="#00b894")
    ax.set_xlabel("Sessions containing the pair")
    ax.set_ylabel("")
    ax.set_title("Top 15 artist pairs by session support")
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "top_pairs.png", dpi=150)
    plt.close(fig)

    lifts = rules["lift"].clip(upper=rules["lift"].quantile(0.99))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(lifts, bins=40, color="#e17055", edgecolor="white")
    ax.set_xlabel("Rule lift (clipped at p99)")
    ax.set_ylabel("Rules")
    ax.set_title("Distribution of association-rule lift")
    fig.tight_layout()
    fig.savefig(FIGURES / "lift_distribution.png", dpi=150)
    plt.close(fig)

    sample = rules.sample(min(2000, len(rules)), random_state=7)
    fig, ax = plt.subplots(figsize=(8, 5))
    sc = ax.scatter(
        sample["support"] * 100,
        sample["confidence"] * 100,
        c=sample["lift"],
        cmap="viridis",
        s=12,
        alpha=0.7,
    )
    ax.set_xlabel("Support (%)")
    ax.set_ylabel("Confidence (%)")
    ax.set_title("Support vs confidence (coloured by lift)")
    fig.colorbar(sc, ax=ax, label="Lift")
    fig.tight_layout()
    fig.savefig(FIGURES / "support_confidence.png", dpi=150)
    plt.close(fig)

    for path in sorted(FIGURES.glob("*.png")):
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    sys.exit(main())