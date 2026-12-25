"""Plotly visualisations used by the Music Pattern Explorer app.

All functions return a Plotly figure (or a small pandas table) so the Streamlit
app stays declarative and the charts are consistent in style.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import json
import math

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go

COLOR = "#6c5ce7"
COLOR_ALT = "#00b894"
COLOR_WARN = "#e17055"
GRID_COLOR = "#e9e9e9"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _base_layout(title: str, x_title: str = "", y_title: str = "") -> go.Layout:
    return go.Layout(
        title=dict(text=title, x=0.01, xanchor="left"),
        template="plotly_white",
        xaxis=dict(title=x_title, showgrid=True, gridcolor=GRID_COLOR),
        yaxis=dict(title=y_title, showgrid=True, gridcolor=GRID_COLOR),
        margin=dict(l=50, r=20, t=60, b=50),
        hovermode="closest",
    )


def _format_itemset(items: Iterable[str]) -> str:
    return " + ".join(sorted(items))


# ---------------------------------------------------------------------------
# Distribution and top-N charts
# ---------------------------------------------------------------------------

def top_items_bar(counts: pd.Series, n: int = 15, title: str = "",
                  item_label: str = "Item", value_label: str = "Transactions") -> go.Figure:
    """Horizontal bar chart of the most frequent items."""
    top = counts.dropna().astype(int).head(n).sort_values()
    fig = go.Figure(
        go.Bar(
            x=top.values,
            y=[str(i) for i in top.index],
            orientation="h",
            marker_color=COLOR,
            hovertemplate="%{y}<br>%{x:,} transactions<extra></extra>",
        )
    )
    fig.update_layout(
        _base_layout(title or f"Top {n} {item_label}s", item_label, value_label),
        yaxis=dict(autorange="reversed"),
    )
    return fig


def histogram(values: pd.Series, title: str, x_title: str, bins: int = 40,
              color: str = COLOR) -> go.Figure:
    clean = pd.Series(values).dropna()
    fig = go.Figure(
        go.Histogram(
            x=clean,
            nbinsx=bins,
            marker_color=color,
            hovertemplate="%{x}<br>%{count} sessions<extra></extra>",
        )
    )
    fig.update_layout(_base_layout(title, x_title, "Sessions"))
    return fig


def itemsets_size_distribution(itemsets: pd.DataFrame) -> go.Figure:
    """Bar chart of how many frequent itemsets exist per itemset size."""
    sizes = itemsets["itemset_size"].value_counts().sort_index()
    fig = go.Figure(
        go.Bar(
            x=[str(int(i)) for i in sizes.index],
            y=sizes.values,
            marker_color=COLOR_ALT,
            hovertemplate="Size %{x}<br>%{y} itemsets<extra></extra>",
        )
    )
    fig.update_layout(_base_layout("Frequent itemsets by size", "Itemset size", "Itemsets"))
    return fig


def lift_distribution(rules: pd.DataFrame, max_points_note: bool = True) -> go.Figure:
    """Histogram of rule lift, clipped at the 99th percentile for readability."""
    if rules.empty:
        return go.Figure()
    lifts = rules["lift"].astype(float)
    clip = lifts.quantile(0.99)
    plot = lifts.clip(upper=clip)
    fig = go.Figure(
        go.Histogram(
            x=plot,
            nbinsx=40,
            marker_color=COLOR_WARN,
            hovertemplate="Lift %{x}<br>%{count} rules<extra></extra>",
        )
    )
    title = "Distribution of rule lift"
    if max_points_note and clip < lifts.max():
        title += f" (clipped at p99 = {clip:.2f})"
    fig.update_layout(_base_layout(title, "Lift", "Rules"))
    return fig


def support_confidence_scatter(rules: pd.DataFrame, max_points: int = 3000) -> go.Figure:
    """Support vs confidence scatter, coloured by lift."""
    if rules.empty:
        return go.Figure()
    frame = rules.copy()
    if len(frame) > max_points:
        # Keep the most interesting (highest lift) points when there are many.
        frame = frame.nlargest(max_points, "lift")
    sizes = 6 + 6 * (frame["lift"].rank(pct=True).fillna(0.5))
    fig = go.Figure(
        go.Scatter(
            x=frame["support"] * 100,
            y=frame["confidence"] * 100,
            mode="markers",
            marker=dict(
                size=sizes,
                color=frame["lift"],
                colorscale="Viridis",
                colorbar=dict(title="Lift"),
                opacity=0.8,
            ),
            text=[
                f"{r.antecedent} → {r.consequent}<br>Lift: {r.lift:.2f}<br>Conf: {r.confidence:.1%}"
                for r in frame.itertuples()
            ],
            hoverinfo="text",
        )
    )
    fig.update_layout(
        _base_layout("Support vs confidence (coloured by lift)", "Support (%)", "Confidence (%)")
    )
    return fig


# ---------------------------------------------------------------------------
# Rule network
# ---------------------------------------------------------------------------

def rule_network(rules: pd.DataFrame, max_rules: int = 40) -> go.Figure:
    """Item-item association network from the top rules by lift."""
    if rules.empty:
        return go.Figure()

    graph = nx.DiGraph()
    top = rules.head(max_rules)
    for rule in top.itertuples():
        antecedent = str(rule.antecedent)
        consequent = str(rule.consequent)
        # Connect every antecedent item with every consequent item; the edge
        # weight is the rule lift so strong associations stand out.
        ant_items = [a.strip() for a in antecedent.split("+")]
        con_items = [c.strip() for c in consequent.split("+")]
        for a in ant_items:
            for c in con_items:
                if a == c:
                    continue
                if graph.has_edge(a, c):
                    graph[a][c]["lift"] = max(graph[a][c]["lift"], float(rule.lift))
                    graph[a][c]["confidence"] = max(
                        graph[a][c]["confidence"], float(rule.confidence)
                    )
                else:
                    graph.add_edge(
                        a, c,
                        lift=float(rule.lift),
                        confidence=float(rule.confidence),
                    )

    if graph.number_of_nodes() == 0:
        return go.Figure()

    positions = nx.spring_layout(graph, seed=7, k=1.1, iterations=80)
    lifts = [d["lift"] for _, _, d in graph.edges(data=True)]
    min_lift, max_lift = min(lifts), max(lifts)

    edge_x, edge_y, edge_text = [], [], []
    for a, b, data in graph.edges(data=True):
        x0, y0 = positions[a]
        x1, y1 = positions[b]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
        edge_text.append(
            f"lift {data['lift']:.2f}<br>confidence {data['confidence']:.1%}"
        )

    node_x = [positions[n][0] for n in graph.nodes]
    node_y = [positions[n][1] for n in graph.nodes]
    degrees = dict(graph.degree)
    node_size = [12 + 10 * min(degrees[n] / max(1, max(degrees.values())), 1) for n in graph.nodes]

    fig = go.Figure(
        data=[
            go.Scatter(
                x=edge_x, y=edge_y, mode="lines",
                line=dict(color="#b0b0b0", width=1),
                hoverinfo="none", showlegend=False,
            ),
            go.Scatter(
                x=node_x, y=node_y, mode="markers+text",
                text=list(graph.nodes),
                textposition="top center",
                textfont=dict(size=9),
                marker=dict(
                    size=node_size,
                    color=[graph.degree(n) for n in graph.nodes],
                    colorscale="Blues",
                    showscale=True,
                    colorbar=dict(title="Connections"),
                ),
                hovertext=[
                    f"{n}<br>{degrees[n]} connections"
                    for n in graph.nodes
                ],
                hoverinfo="text",
            ),
        ]
    )
    fig.update_layout(
        _base_layout(f"Association rule network (top {len(top)} rules)", "", ""),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=620,
    )
    return fig


# ---------------------------------------------------------------------------
# FP-tree rendering
# ---------------------------------------------------------------------------

def fptree_figure(root, max_nodes: int = 90) -> go.Figure:
    """Draw a small FP-tree as a layered graph.

    ``root`` is the root node returned by :func:`algorithms.fp_growth.build_fp_tree`.
    Large trees are truncated by node count for readability.
    """
    from algorithms.fp_growth import iter_tree_paths

    nodes: list[tuple[tuple[str, ...], int]] = []
    edges: list[tuple[tuple[str, ...], tuple[str, ...]]] = []

    def walk(node, path: tuple[str, ...]) -> None:
        if len(nodes) >= max_nodes:
            return
        if node.item is not None:
            nodes.append((path, node.count))
        for child in node.children.values():
            child_path = path + (child.item,)
            edges.append((path, child_path))
            walk(child, child_path)

    walk(root, ())

    if not nodes:
        return go.Figure()

    by_depth: dict[int, list[tuple[tuple[str, ...], int]]] = {}
    for path, count in nodes:
        by_depth.setdefault(len(path) - 1, []).append((path, count))

    positions: dict[tuple[str, ...], tuple[float, float]] = {}
    for depth, items in by_depth.items():
        offset = (len(items) - 1) / 2
        for index, (path, _) in enumerate(items):
            positions[path] = (float(depth), float(index - offset))

    edge_x, edge_y = [], []
    for parent, child in edges:
        if parent in positions and child in positions:
            x0, y0 = positions[parent]
            x1, y1 = positions[child]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])

    counts = [count for _, count in nodes]
    size_min, size_max = 14, 34
    if max(counts) > min(counts):
        sizes = [
            size_min + (size_max - size_min) * (math.log(c) - math.log(min(counts)))
            / (math.log(max(counts)) - math.log(min(counts)))
            for c in counts
        ]
    else:
        sizes = [size_max] * len(counts)

    fig = go.Figure(
        data=[
            go.Scatter(
                x=edge_x, y=edge_y, mode="lines",
                line=dict(color="#c9c9c9", width=1),
                hoverinfo="none", showlegend=False,
            ),
            go.Scatter(
                x=[positions[p][0] for p, _ in nodes],
                y=[positions[p][1] for p, _ in nodes],
                mode="markers+text",
                marker=dict(
                    size=sizes,
                    color=counts,
                    colorscale="Blues",
                    line=dict(color="#33415c", width=1),
                    colorbar=dict(title="Node count"),
                ),
                text=[" + ".join(p) if p else "root" for p, _ in nodes],
                textposition="middle center",
                textfont=dict(size=8, color="white"),
                hovertemplate=[
                    f"{' + '.join(p) if p else 'root'}<br>count: {c}<extra></extra>"
                    for p, c in nodes
                ],
                hoverinfo="text",
            ),
        ]
    )
    fig.update_layout(
        _base_layout(f"FP-tree (first {len(nodes)} nodes)", "Depth (item rank)", "Sibling position"),
        xaxis=dict(showgrid=False, zeroline=False),
        yaxis=dict(showgrid=False, zeroline=False, autorange="reversed"),
        height=620,
    )
    return fig


# ---------------------------------------------------------------------------
# Data-table helpers for the explorers
# ---------------------------------------------------------------------------

def itemsets_frame(itemsets: Mapping[frozenset, int], num_transactions: int) -> pd.DataFrame:
    """Convert a {frozenset: support_count} map into a displayable DataFrame."""
    rows = []
    for itemset, support in itemsets.items():
        items = sorted(itemset)
        rows.append(
            {
                # Human-readable label plus an unambiguous machine-readable
                # list: artist/track names themselves can contain " + ".
                "items": " + ".join(items),
                "items_json": json.dumps(items),
                "item_count": len(items),
                "support_count": support,
                "support_pct": support / num_transactions if num_transactions else 0.0,
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.sort_values(["support_count", "item_count"], ascending=[False, True]).reset_index(drop=True)


def rules_frame(rules: Iterable) -> pd.DataFrame:
    """Convert association-rule objects into a displayable DataFrame."""
    rows = []
    for rule in rules:
        rows.append(
            {
                "antecedent": " + ".join(rule.antecedent),
                "consequent": " + ".join(rule.consequent),
                "antecedent_json": json.dumps(list(rule.antecedent)),
                "consequent_json": json.dumps(list(rule.consequent)),
                "support_count": rule.support_count,
                "support": rule.support,
                "confidence": rule.confidence,
                "lift": rule.lift,
                "leverage": rule.leverage,
                "conviction": rule.conviction,
                "rule_length": rule.rule_length,
                "antecedent_support": rule.antecedent_support,
                "consequent_support": rule.consequent_support,
            }
        )
    return pd.DataFrame(rows)