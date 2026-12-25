"""
Apriori (Agrawal & Srikant, 1994) implemented from scratch, used as a
comparator for the FP-Growth implementation.

Level-wise search:
  1. Count single items and keep those meeting the minimum support.
  2. Join frequent (k-1)-itemsets that share their first k-2 items to form
     candidate k-itemsets.
  3. Prune candidates whose (k-1)-subsets are not all frequent.
  4. Count supports by scanning the transaction list and keep candidates that
     meet the minimum support.

Apriori is intentionally kept simple and readable: its purpose here is an
independent, trusted-style baseline for comparing runtime and the number of
frequent itemsets, not production performance.
"""

from __future__ import annotations

import itertools
import time
from collections import Counter
from typing import Iterable, Mapping


def _clean_transactions(transactions: Iterable[Iterable[str]]) -> list[frozenset]:
    """Drop empty baskets and materialise transactions as frozensets."""
    cleaned: list[frozenset] = []
    for txn in transactions:
        items = frozenset(txn)
        if items:
            cleaned.append(items)
    return cleaned


def _generate_candidates(prev_level: Mapping[tuple, int], k: int) -> set[tuple]:
    """Join and prune candidates of size k from a frequent (k-1)-level."""
    prev_items = sorted(prev_level)
    candidates: set[tuple] = set()

    for i in range(len(prev_items)):
        for j in range(i + 1, len(prev_items)):
            left, right = prev_items[i], prev_items[j]
            # Join only when the first k-2 items are identical.
            if left[: k - 2] != right[: k - 2]:
                continue
            candidate = tuple(sorted(set(left) | set(right)))
            if len(candidate) != k:
                continue
            # Apriori pruning: every (k-1)-subset must be frequent.
            if all(tuple(sorted(sub)) in prev_level for sub in itertools.combinations(candidate, k - 1)):
                candidates.add(candidate)

    return candidates


def apriori(
    transactions: Iterable[Iterable[str]],
    min_support: int,
) -> dict[frozenset, int]:
    """Mine frequent itemsets with the Apriori algorithm.

    ``min_support`` is an absolute transaction count. Empty baskets are
    ignored; duplicate baskets are kept as separate observations, matching the
    FP-Growth implementation.
    """
    if min_support < 1:
        raise ValueError("min_support must be a positive integer (transaction count)")

    txns = _clean_transactions(transactions)
    num_transactions = len(txns)
    if num_transactions == 0:
        return {}

    item_counts: Counter = Counter()
    for txn in txns:
        item_counts.update(txn)

    frequent = {
        (item,): count
        for item, count in item_counts.items()
        if count >= min_support
    }
    if not frequent:
        return {}

    all_frequent: dict[frozenset, int] = {
        frozenset(itemset): count for itemset, count in frequent.items()
    }

    k = 2
    level: dict[tuple, int] = dict(frequent)
    while level:
        candidates = _generate_candidates(level, k)
        if not candidates:
            break

        counts: Counter = Counter()
        for txn in txns:
            for candidate in candidates:
                if frozenset(candidate) <= txn:
                    counts[candidate] += 1

        next_level = {
            candidate: count
            for candidate, count in counts.items()
            if count >= min_support
        }
        if not next_level:
            break

        all_frequent.update({frozenset(c): n for c, n in next_level.items()})
        level = next_level
        k += 1

    return all_frequent


def apriori_with_report(
    transactions: Iterable[Iterable[str]],
    min_support: int,
) -> tuple[dict[frozenset, int], float]:
    """Run Apriori and return (itemsets, elapsed_seconds)."""
    started = time.perf_counter()
    itemsets = apriori(transactions, min_support)
    return itemsets, time.perf_counter() - started