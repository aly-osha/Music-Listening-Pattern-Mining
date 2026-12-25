"""
FP-Growth implemented from scratch (Han, Pei & Yin, 2000).

The implementation follows the original algorithm's five stages:

1. Count item frequencies and discard items below the minimum support.
2. Order the remaining items by decreasing frequency.
3. Build an FP-tree with a header table and linked node list.
4. Recursively extract conditional pattern bases and build conditional FP-trees.
5. Mine frequent itemsets recursively, including singletons.

No external mining library is used. The code is deliberately dependency-free
(standard library only) so it can be audited and tested independently.

Transactions are iterables of iterables of hashable items. Duplicates inside a
single transaction are collapsed (basket semantics). Support values are counts
of transactions, not fractions; convert with ``support_count_to_fraction``.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Iterator, Mapping, Sequence


# ---------------------------------------------------------------------------
# FP-tree nodes
# ---------------------------------------------------------------------------

class FPTreeNode:
    """A node in the FP-tree.

    ``item`` is None for the root. ``node_link`` points to the next node with
    the same item (the header-table linked list), and ``parent`` allows climbing
    a path back to the root when building conditional pattern bases.
    """

    __slots__ = ("item", "count", "parent", "children", "node_link")

    def __init__(self, item: str | None = None, count: int = 0, parent: "FPTreeNode | None" = None):
        self.item = item
        self.count = count
        self.parent = parent
        self.children: dict[str, "FPTreeNode"] = {}
        self.node_link: "FPTreeNode | None" = None

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"FPTreeNode(item={self.item!r}, count={self.count})"


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class FPGrowthResult:
    """Outcome of an FP-Growth run."""

    itemsets: dict[frozenset, int] = field(default_factory=dict)
    num_transactions: int = 0
    min_support_count: int = 0
    elapsed_seconds: float = 0.0
    root: FPTreeNode | None = None
    header: dict[str, list] = field(default_factory=dict)
    empty_transactions: int = 0
    duplicate_transactions_kept: int = 0

    def frequent_itemsets(self) -> list[tuple[frozenset, int]]:
        """Return (itemset, support_count) pairs sorted by support desc."""
        return sorted(self.itemsets.items(), key=lambda kv: (-kv[1], len(kv[0]), sorted(kv[0])))

    def __len__(self) -> int:
        return len(self.itemsets)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def support_count_to_fraction(support_count: int, num_transactions: int) -> float:
    """Convert a support count to a support fraction (0..1)."""
    if num_transactions <= 0:
        return 0.0
    return support_count / num_transactions


def _normalise_transactions(
    transactions: Iterable[Iterable[str]],
) -> tuple[list[tuple[str, ...]], int, int]:
    """Drop empty baskets and count duplicate baskets.

    Empty baskets contain no items and cannot support any itemset, so they are
    removed from the denominator. Duplicate baskets are *kept*: in transaction
    data each row is a separate observation, and collapsing them would
    artificially deflate support. The count is reported so callers can audit it.
    """
    cleaned: list[tuple[str, ...]] = []
    empty = 0
    seen: Counter = Counter()
    duplicates = 0

    for txn in transactions:
        items = frozenset(txn)
        if not items:
            empty += 1
            continue
        if seen[items] > 0:
            duplicates += 1
        seen[items] += 1
        cleaned.append(tuple(items))

    return cleaned, empty, duplicates


# ---------------------------------------------------------------------------
# Stage 1-3: counting, ordering, FP-tree construction
# ---------------------------------------------------------------------------

def count_item_frequencies(transactions: Iterable[Iterable[str]]) -> Counter:
    """Count how many transactions contain each item (basket semantics)."""
    counts: Counter = Counter()
    for txn in transactions:
        counts.update(set(txn))
    return counts


def _order_items(freq: Mapping[str, int]) -> list[str]:
    """Decreasing frequency, alphabetical ties for deterministic output."""
    return sorted(freq, key=lambda item: (-freq[item], item))


def _build_fp_tree(
    records: Iterable[tuple[tuple[str, ...], int]],
    min_support: int,
) -> tuple[FPTreeNode, dict[str, list]]:
    """Build an FP-tree from (items, count) records.

    ``records`` may be conditional pattern bases (with counts inherited from
    parent nodes) or ordinary transactions with a count of one. Items below
    ``min_support`` are removed and the remaining items are ordered by
    decreasing global frequency.
    """
    weighted: Counter = Counter()
    for items, count in records:
        for item in set(items):
            weighted[item] += count

    frequent = {item: count for item, count in weighted.items() if count >= min_support}
    if not frequent:
        return FPTreeNode(), {}

    order = _order_items(frequent)
    rank = {item: idx for idx, item in enumerate(order)}

    root = FPTreeNode()
    # header[item] = [support_count, first_node_with_this_item]
    # Counts start at zero and are filled while inserting transactions; the
    # ``frequent`` map above is only used for filtering and ordering.
    header: dict[str, list] = {item: [0, None] for item in order}

    for items, count in records:
        path = [item for item in items if item in frequent]
        if not path:
            continue
        path.sort(key=lambda item: rank[item])

        node = root
        for item in path:
            branch = node.children.get(item)
            if branch is None:
                branch = FPTreeNode(item, 0, node)
                node.children[item] = branch
                # Insert at the head of the header's linked list.
                next_node = header[item][1]
                branch.node_link = next_node
                header[item][1] = branch
            header[item][0] += count
            branch.count += count
            node = branch

    return root, header


def build_fp_tree(
    transactions: Iterable[Iterable[str]],
    min_support: int,
) -> tuple[FPTreeNode, dict[str, list]]:
    """Public helper: build an FP-tree and return (root, header table).

    ``min_support`` is an absolute transaction count.
    """
    cleaned, _, _ = _normalise_transactions(transactions)
    records = [(txn, 1) for txn in cleaned]
    return _build_fp_tree(records, min_support)


# ---------------------------------------------------------------------------
# Stages 4-5: conditional pattern bases and recursive mining
# ---------------------------------------------------------------------------

def get_conditional_pattern_base(
    tree: FPTreeNode,
    header: Mapping[str, list],
    item: str,
) -> list[tuple[tuple[str, ...], int]]:
    """Collect the conditional pattern base for ``item``.

    Each entry is (path of items above the node, node count). The path excludes
    the item itself, matching the original algorithm.
    """
    base: list[tuple[tuple[str, ...], int]] = []
    node = header[item][1]
    while node is not None:
        path: list[str] = []
        parent = node.parent
        while parent is not None and parent.item is not None:
            path.append(parent.item)
            parent = parent.parent
        if path:
            base.append((tuple(path), node.count))
        node = node.node_link
    return base


def _mine_tree(
    root: FPTreeNode,
    header: Mapping[str, list],
    min_support: int,
    prefix: list[str],
    itemsets: dict[frozenset, int],
    max_itemset_len: int | None = None,
) -> None:
    """Recursively mine an FP-tree (or conditional FP-tree).

    ``max_itemset_len`` prunes extensions once the prefix reaches the configured
    length; the itemset itself is still reported.
    """
    # Process items in descending support order; either order yields the same
    # frequent itemsets, and the fixed order makes output deterministic.
    for item in sorted(header, key=lambda i: (-header[i][0], i)):
        new_prefix = prefix + [item]
        itemsets[frozenset(new_prefix)] = header[item][0]

        if max_itemset_len is not None and len(new_prefix) >= max_itemset_len:
            continue

        base = get_conditional_pattern_base(root, header, item)
        if not base:
            continue

        cond_root, cond_header = _build_fp_tree(base, min_support)
        if cond_header:
            _mine_tree(
                cond_root, cond_header, min_support, new_prefix, itemsets,
                max_itemset_len,
            )


def fp_growth(
    transactions: Iterable[Iterable[str]],
    min_support: int,
    max_itemset_len: int | None = None,
) -> FPGrowthResult:
    """Mine frequent itemsets with FP-Growth.

    Parameters
    ----------
    transactions:
        Iterable of baskets. Each basket is an iterable of hashable items.
        Empty baskets are ignored and excluded from the support denominator.
        Duplicate baskets are kept as separate transactions (each row is an
        observation) and counted in ``duplicate_transactions_kept``.
    min_support:
        Absolute minimum number of transactions an itemset must appear in.
    max_itemset_len:
        Optional cap on the size of mined itemsets. Extensions beyond this
        length are not generated (the itemset at the cap is still returned).

    Returns
    -------
    FPGrowthResult
        Contains the frequent itemset -> support-count map plus the tree root,
        header table and timing information.
    """
    started = time.perf_counter()

    cleaned, empty, duplicates = _normalise_transactions(transactions)
    num_transactions = len(cleaned)

    if min_support < 1:
        raise ValueError("min_support must be a positive integer (transaction count)")
    if num_transactions == 0:
        return FPGrowthResult(
            itemsets={},
            num_transactions=0,
            min_support_count=min_support,
            elapsed_seconds=time.perf_counter() - started,
            empty_transactions=empty,
            duplicate_transactions_kept=duplicates,
        )

    records = [(txn, 1) for txn in cleaned]
    root, header = _build_fp_tree(records, min_support)

    itemsets: dict[frozenset, int] = {}
    if header:
        _mine_tree(
            root, header, min_support, [], itemsets, max_itemset_len
        )

    # Singletons that appear in the header but were pruned are already absent;
    # every item in the header is frequent by construction.
    result = FPGrowthResult(
        itemsets=itemsets,
        num_transactions=num_transactions,
        min_support_count=min_support,
        elapsed_seconds=time.perf_counter() - started,
        root=root,
        header=header,
        empty_transactions=empty,
        duplicate_transactions_kept=duplicates,
    )
    return result


def mine_frequent_itemsets(
    transactions: Iterable[Iterable[str]],
    min_support: int,
) -> dict[frozenset, int]:
    """Convenience wrapper returning only the {frozenset: support_count} map."""
    return fp_growth(transactions, min_support).itemsets


# ---------------------------------------------------------------------------
# FP-tree visualisation helper (used by the Streamlit app)
# ---------------------------------------------------------------------------

def iter_tree_paths(node: FPTreeNode, prefix: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], int]]:
    """Yield (path_from_root, count) for every node in the tree.

    Useful for rendering small FP-trees; skip this on full-sized trees.
    """
    path = prefix + ((node.item,) if node.item is not None else ())
    if node.item is not None:
        yield path, node.count
    for child in node.children.values():
        yield from iter_tree_paths(child, path)