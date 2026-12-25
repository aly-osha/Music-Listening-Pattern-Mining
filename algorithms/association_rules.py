"""
Association-rule generation from frequent itemsets.

Formulas (N = number of transactions):
    support(X -> Y)   = count(X ∪ Y) / N
    confidence(X -> Y)= count(X ∪ Y) / count(X)
    lift(X -> Y)     = confidence(X -> Y) / support(Y)
                     = count(X ∪ Y) * N / (count(X) * count(Y))

A lift greater than 1 means the antecedent and consequent co-occur more
often than expected if they were independent. Lift is not a measure of
rule quality in isolation: a rule with tiny support can still have a huge
lift, which is why the app lets users filter on all three metrics.

All subset supports are looked up in the frequent-itemsets map. Because
FP-Growth/Apriori output is downward-closed, every subset of a frequent
itemset is present, so no support lookup fails.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from itertools import combinations
from typing import Iterable, Mapping


@dataclass(frozen=True)
class AssociationRule:
    antecedent: tuple[str, ...]
    consequent: tuple[str, ...]
    support_count: int
    support: float
    confidence: float
    lift: float
    leverage: float
    conviction: float | None
    antecedent_support: int
    consequent_support: int

    @property
    def rule_length(self) -> int:
        return len(self.antecedent) + len(self.consequent)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["antecedent"] = " + ".join(self.antecedent)
        data["consequent"] = " + ".join(self.consequent)
        data["rule_length"] = self.rule_length
        return data


def _safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def generate_rules(
    frequent_itemsets: Mapping[frozenset, int],
    num_transactions: int,
    min_confidence: float = 0.3,
    min_lift: float = 1.0,
    max_itemset_len: int | None = None,
) -> list[AssociationRule]:
    """Generate association rules satisfying the confidence/lift thresholds.

    Parameters
    ----------
    frequent_itemsets:
        Mapping frozenset(itemset) -> support count (must be downward closed).
    num_transactions:
        Total number of transactions used for support (N).
    min_confidence:
        Minimum confidence in 0..1.
    min_lift:
        Minimum lift. 1.0 means "more co-occurrence than chance".
    max_itemset_len:
        Optional cap on the size of the source itemset.
    """
    if num_transactions <= 0:
        return []
    if not 0.0 <= min_confidence <= 1.0:
        raise ValueError("min_confidence must be between 0 and 1")
    if min_lift < 0:
        raise ValueError("min_lift must be non-negative (0 disables the lift filter)")

    rules: list[AssociationRule] = []

    for itemset, itemset_support in frequent_itemsets.items():
        if len(itemset) < 2:
            continue
        if max_itemset_len is not None and len(itemset) > max_itemset_len:
            continue

        items = sorted(itemset)
        # Every non-empty proper subset can be an antecedent.
        for size in range(1, len(items)):
            for combo in combinations(items, size):
                antecedent = frozenset(combo)
                consequent = itemset - antecedent
                antecedent_support = frequent_itemsets.get(antecedent)
                consequent_support = frequent_itemsets.get(consequent)
                if antecedent_support is None or consequent_support is None:
                    # Should not happen for downward-closed frequent itemsets.
                    continue

                confidence = itemset_support / antecedent_support
                if confidence < min_confidence:
                    continue

                lift = (itemset_support * num_transactions) / (
                    antecedent_support * consequent_support
                )
                if lift < min_lift:
                    continue

                support = itemset_support / num_transactions
                antecedent_rate = antecedent_support / num_transactions
                consequent_rate = consequent_support / num_transactions
                leverage = support - antecedent_rate * consequent_rate

                # Conviction is undefined/infinite when confidence == 1.
                if confidence >= 1.0:
                    conviction: float | None = math.inf
                else:
                    denominator = 1.0 - consequent_rate
                    conviction = (
                        (1.0 - consequent_rate) / (1.0 - confidence)
                        if denominator > 0
                        else math.inf
                    )

                rules.append(
                    AssociationRule(
                        antecedent=tuple(sorted(antecedent)),
                        consequent=tuple(sorted(consequent)),
                        support_count=itemset_support,
                        support=support,
                        confidence=confidence,
                        lift=lift,
                        leverage=leverage,
                        conviction=conviction,
                        antecedent_support=antecedent_support,
                        consequent_support=consequent_support,
                    )
                )

    rules.sort(
        key=lambda r: (
            -r.lift,
            -r.confidence,
            -r.support_count,
            r.antecedent,
            r.consequent,
        )
    )
    return rules


def rules_to_dataframe(rules: Iterable[AssociationRule]):
    """Convert rules to a pandas DataFrame (pandas imported lazily so the
    algorithm module stays free of UI dependencies at import time)."""
    import pandas as pd

    return pd.DataFrame([rule.to_dict() for rule in rules])