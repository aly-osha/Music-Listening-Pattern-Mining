"""Validation suite for the from-scratch FP-Growth / Apriori implementation.

Run from the project root with:

    .venv/Scripts/python.exe -m pytest tests -v

The suite checks:
  * agreement with an independent brute-force enumerator,
  * agreement with Apriori,
  * agreement with the trusted mlxtend implementation (when installed),
  * empty/duplicate transaction handling,
  * support/confidence/lift/leverage formula correctness,
  * threshold filtering and edge cases.
"""

from __future__ import annotations

from itertools import combinations

import pytest

from algorithms.association_rules import generate_rules
from algorithms.apriori import apriori
from algorithms.fp_growth import fp_growth, support_count_to_fraction


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def brute_force(transactions, min_support: int) -> dict[frozenset, int]:
    """Enumerate every itemset and count it directly (O(3^n) reference)."""
    txns = [frozenset(t) for t in transactions if t]
    items = sorted({item for txn in txns for item in txn})
    found: dict[frozenset, int] = {}
    for size in range(1, len(items) + 1):
        for combo in combinations(items, size):
            itemset = frozenset(combo)
            count = sum(1 for txn in txns if itemset <= txn)
            if count >= min_support:
                found[itemset] = count
    return found


def random_transactions(seed: int, num_transactions: int = 40, num_items: int = 12,
                        max_len: int = 5) -> list[list[str]]:
    import random

    rng = random.Random(seed)
    items = [f"item{i}" for i in range(num_items)]
    transactions = []
    for _ in range(num_transactions):
        length = rng.randint(1, max_len)
        transactions.append(rng.sample(items, length))
    return transactions


CLASSIC = [
    {"M", "O", "N", "K", "E", "Y"},
    {"O", "N", "K", "E", "Y"},
    {"M", "O", "N", "K", "E", "Y"},
    {"M", "O", "N", "K", "E", "Y"},
    {"O", "N", "K", "E", "Y"},
]


# ---------------------------------------------------------------------------
# Agreement with brute force and Apriori
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("min_support", [1, 2, 3, 5])
def test_fp_growth_matches_brute_force(min_support):
    result = fp_growth(CLASSIC, min_support)
    assert result.itemsets == brute_force(CLASSIC, min_support)


@pytest.mark.parametrize("seed", [1, 2, 3, 7, 42])
@pytest.mark.parametrize("min_support", [2, 5, 10])
def test_fp_growth_matches_brute_force_random(seed, min_support):
    transactions = random_transactions(seed)
    result = fp_growth(transactions, min_support)
    assert result.itemsets == brute_force(transactions, min_support)


@pytest.mark.parametrize("min_support", [1, 2, 3, 5])
def test_fp_growth_matches_apriori(min_support):
    assert fp_growth(CLASSIC, min_support).itemsets == apriori(CLASSIC, min_support)


def test_fp_growth_matches_apriori_random():
    transactions = random_transactions(99, num_transactions=60, num_items=15)
    for min_support in (3, 8, 15):
        assert fp_growth(transactions, min_support).itemsets == apriori(
            transactions, min_support
        )


def test_fp_growth_accepts_generator():
    transactions = (txn for txn in CLASSIC)
    assert fp_growth(transactions, 2).itemsets == brute_force(CLASSIC, 2)


# ---------------------------------------------------------------------------
# mlxtend cross-check (independent trusted implementation)
# ---------------------------------------------------------------------------

def test_matches_mlxtend_fpgrowth():
    pd = pytest.importorskip("pandas")
    fpgrowth_mlxtend = pytest.importorskip("mlxtend.frequent_patterns").fpgrowth

    transactions = random_transactions(5, num_transactions=50, num_items=18, max_len=6)
    min_support_count = 10
    min_support_fraction = min_support_count / len(transactions)

    ours = fp_growth(transactions, min_support_count).itemsets

    one_hot = pd.DataFrame(
        [[item in txn for item in sorted({i for t in transactions for i in t})]
         for txn in transactions],
        columns=sorted({i for t in transactions for i in t}),
    )
    mlxtend_frame = fpgrowth_mlxtend(one_hot, min_support=min_support_fraction, use_colnames=True)

    if "itemsets" in mlxtend_frame.columns:
        pairs = zip(mlxtend_frame["itemsets"], mlxtend_frame["support"])
    else:
        # Older mlxtend versions index rows by the itemset frozenset.
        pairs = ((itemset, row["support"]) for itemset, row in mlxtend_frame.iterrows())

    mlxtend_itemsets = {
        frozenset(itemset): int(round(support * len(transactions)))
        for itemset, support in pairs
    }
    assert ours == mlxtend_itemsets


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_empty_transactions_are_ignored_and_excluded_from_denominator():
    transactions = [["a", "b"], [], ["a", "c"]]
    result = fp_growth(transactions, 2)
    assert result.empty_transactions == 1
    assert result.num_transactions == 2
    assert result.itemsets[frozenset({"a"})] == 2
    assert frozenset({"a", "b"}) not in result.itemsets


def test_duplicate_baskets_are_kept_as_separate_transactions():
    transactions = [["a", "b"], ["a", "b"], ["a"]]
    result = fp_growth(transactions, 2)
    assert result.duplicate_transactions_kept == 1
    assert result.itemsets[frozenset({"a"})] == 3
    assert result.itemsets[frozenset({"a", "b"})] == 2


def test_min_support_above_maximum_returns_empty():
    result = fp_growth([["a", "b"], ["a", "c"]], 5)
    assert result.itemsets == {}
    assert result.num_transactions == 2


def test_single_transaction():
    result = fp_growth([["x", "y", "z"]], 1)
    assert result.itemsets == {
        frozenset({"x"}): 1,
        frozenset({"y"}): 1,
        frozenset({"z"}): 1,
        frozenset({"x", "y"}): 1,
        frozenset({"x", "z"}): 1,
        frozenset({"y", "z"}): 1,
        frozenset({"x", "y", "z"}): 1,
    }


def test_all_transactions_identical():
    transactions = [["a", "b"], ["a", "b"], ["a", "b"]]
    result = fp_growth(transactions, 3)
    assert result.itemsets[frozenset({"a", "b"})] == 3
    assert result.itemsets[frozenset({"a"})] == 3


def test_empty_input():
    result = fp_growth([], 1)
    assert result.itemsets == {}
    assert result.num_transactions == 0


def test_invalid_min_support_raises():
    with pytest.raises(ValueError):
        fp_growth([["a"]], 0)


def test_support_count_to_fraction():
    assert support_count_to_fraction(1, 4) == 0.25
    assert support_count_to_fraction(0, 0) == 0.0


# ---------------------------------------------------------------------------
# Association-rule metrics and filtering
# ---------------------------------------------------------------------------

def test_rule_metrics_match_formulas():
    transactions = CLASSIC
    result = fp_growth(transactions, 2)
    rules = generate_rules(
        result.itemsets, len(transactions), min_confidence=0.0, min_lift=0.0
    )
    assert rules

    for rule in rules:
        union = frozenset(rule.antecedent) | frozenset(rule.consequent)
        antecedent = frozenset(rule.antecedent)
        consequent = frozenset(rule.consequent)

        assert rule.support_count == result.itemsets[union]
        assert rule.support == pytest.approx(rule.support_count / len(transactions))
        assert rule.antecedent_support == result.itemsets[antecedent]
        assert rule.consequent_support == result.itemsets[consequent]
        assert rule.confidence == pytest.approx(
            rule.support_count / result.itemsets[antecedent]
        )
        expected_lift = rule.confidence / (
            result.itemsets[consequent] / len(transactions)
        )
        assert rule.lift == pytest.approx(expected_lift)
        expected_leverage = rule.support - (
            result.itemsets[antecedent] / len(transactions)
        ) * (result.itemsets[consequent] / len(transactions))
        assert rule.leverage == pytest.approx(expected_leverage)


def test_rule_thresholds_are_respected():
    result = fp_growth(CLASSIC, 2)
    strict = generate_rules(result.itemsets, len(CLASSIC), min_confidence=0.9, min_lift=2.0)
    loose = generate_rules(result.itemsets, len(CLASSIC), min_confidence=0.1, min_lift=1.0)

    assert all(r.confidence >= 0.9 and r.lift >= 2.0 for r in strict)
    assert len(strict) <= len(loose)
    assert loose


def test_rules_are_downward_consistent_counts():
    """Every rule's support must equal the support of its union itemset."""
    result = fp_growth(CLASSIC, 2)
    rules = generate_rules(result.itemsets, len(CLASSIC), min_confidence=0.0, min_lift=0.0)
    for rule in rules:
        union = frozenset(rule.antecedent) | frozenset(rule.consequent)
        assert rule.support_count == result.itemsets[union]


def test_rules_to_dataframe_columns():
    import pandas as pd

    result = fp_growth(CLASSIC, 2)
    rules = generate_rules(result.itemsets, len(CLASSIC), min_confidence=0.5, min_lift=1.0)
    frame = pd.DataFrame([r.to_dict() for r in rules])
    assert {"antecedent", "consequent", "support", "confidence", "lift"}.issubset(frame.columns)
    assert (frame["confidence"] >= 0.5).all()
    assert (frame["lift"] >= 1.0).all()