"""Music Pattern Explorer — Streamlit application.

Sections
--------
A. Dashboard
B. Dataset Explorer
C. Mining Configuration
D. Frequent Itemsets Explorer
E. Association Rules Explorer
F. Music Pattern Explorer
G. Visual Analytics

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import difflib
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import utils.visualizations as viz
from algorithms.association_rules import generate_rules
from algorithms.fp_growth import build_fp_tree, fp_growth
from preprocessing.data_preprocessing import build_transactions, load_sessions

ROOT = Path(__file__).resolve().parent
RAW_PATH = ROOT / "dataset" / "raw" / "lastfm-dataset-1k.snappy.parquet"
CLEANED_PATH = ROOT / "dataset" / "processed" / "lastfm_cleaned.parquet"
SESSIONS_PATH = ROOT / "dataset" / "processed" / "sessions.parquet"
OUTPUTS = ROOT / "outputs"

DEFAULT_LEVEL = "artist"
DEFAULT_MIN_SUPPORT = 0.001
DEFAULT_MIN_CONFIDENCE = 0.25
DEFAULT_MIN_LIFT = 1.0
DEFAULT_MAX_LEN = 4


# ---------------------------------------------------------------------------
# Cached data loading
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_metadata() -> dict[str, Any]:
    path = OUTPUTS / "preprocessing_metadata.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_summary() -> dict[str, Any]:
    path = OUTPUTS / "mining_summary.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_sessions_cached() -> pd.DataFrame:
    return load_sessions(ROOT / "dataset" / "processed")


@st.cache_data(show_spinner=False)
def load_precomputed(level: str) -> tuple[pd.DataFrame, pd.DataFrame, dict] | None:
    itemsets_path = OUTPUTS / f"frequent_itemsets_{level}.csv"
    rules_path = OUTPUTS / f"association_rules_{level}.csv"
    if not itemsets_path.exists() or not rules_path.exists():
        return None
    itemsets = pd.read_csv(itemsets_path)
    rules = pd.read_csv(rules_path)
    summary = load_summary()
    metrics = summary.get("levels", {}).get(level, {})
    return itemsets, rules, metrics


@st.cache_data(show_spinner=False)
def raw_sample(n: int = 300) -> pd.DataFrame:
    """Read a small sample of the untouched raw parquet file."""
    import pyarrow.dataset as ds

    dataset = ds.dataset(RAW_PATH, format="parquet")
    return dataset.head(n).to_pandas()


@st.cache_data(show_spinner=False)
def cleaned_sample(n: int = 300) -> pd.DataFrame:
    import pyarrow.dataset as ds

    dataset = ds.dataset(CLEANED_PATH, format="parquet")
    return dataset.head(n).to_pandas()


@st.cache_data(show_spinner=False)
def artist_counts() -> pd.Series:
    sessions = load_sessions_cached()
    return sessions["items_artist"].explode().value_counts()


@st.cache_data(show_spinner=False)
def track_counts() -> pd.Series:
    sessions = load_sessions_cached()
    return sessions["items_track"].explode().value_counts()


@st.cache_data(show_spinner=False)
def user_event_counts() -> pd.Series:
    sessions = load_sessions_cached()
    return sessions.groupby("user_id")["event_count"].sum().sort_values(ascending=False)


# ---------------------------------------------------------------------------
# Mining (cached by configuration)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False, max_entries=16)
def mine_transactions(
    item_level: str,
    min_support_fraction: float,
    min_confidence: float,
    min_lift: float,
    max_itemset_len: int,
    limit: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    sessions = load_sessions_cached()
    total_sessions = len(sessions)
    if limit and limit < total_sessions:
        sessions = sessions.sample(n=limit, random_state=42)

    transactions = build_transactions(sessions, item_level=item_level)["items"].tolist()
    num_transactions = len(transactions)
    min_support_count = max(1, int(round(min_support_fraction * num_transactions)))

    started = time.perf_counter()
    result = fp_growth(
        transactions,
        min_support=min_support_count,
        max_itemset_len=max_itemset_len,
    )
    rules = generate_rules(
        result.itemsets,
        num_transactions=result.num_transactions,
        min_confidence=min_confidence,
        min_lift=min_lift,
    )
    elapsed = time.perf_counter() - started

    itemsets_df = viz.itemsets_frame(result.itemsets, result.num_transactions)
    rules_df = viz.rules_frame(rules)

    metrics = {
        "item_level": item_level,
        "num_transactions": int(result.num_transactions),
        "min_support_count": int(min_support_count),
        "min_support_fraction": float(min_support_fraction),
        "min_confidence": float(min_confidence),
        "min_lift": float(min_lift),
        "max_itemset_len": int(max_itemset_len),
        "num_frequent_itemsets": int(len(result.itemsets)),
        "num_rules": int(len(rules)),
        "elapsed_seconds": round(elapsed, 3),
        "peak_memory_mb": None,
        "sampled": bool(limit and limit < total_sessions),
        "requested_sessions": int(total_sessions),
        "empty_transactions": int(result.empty_transactions),
        "duplicate_transactions_kept": int(result.duplicate_transactions_kept),
    }
    return itemsets_df, rules_df, metrics


# ---------------------------------------------------------------------------
# Result state helpers
# ---------------------------------------------------------------------------

def init_state() -> None:
    if "itemsets" not in st.session_state:
        st.session_state.itemsets = None
        st.session_state.rules = None
        st.session_state.metrics = None
        st.session_state.result_source = "none"
        st.session_state.result_level = DEFAULT_LEVEL


def load_precomputed_into_state(level: str = DEFAULT_LEVEL) -> None:
    loaded = load_precomputed(level)
    if loaded is None:
        return
    itemsets, rules, metrics = loaded
    st.session_state.itemsets = itemsets
    st.session_state.rules = rules
    st.session_state.metrics = metrics
    st.session_state.result_source = "precomputed full run"
    st.session_state.result_level = level


def current_results() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    if (
        st.session_state.itemsets is not None
        and st.session_state.rules is not None
        and st.session_state.metrics is not None
    ):
        return (
            st.session_state.itemsets,
            st.session_state.rules,
            st.session_state.metrics,
        )
    empty_itemsets = pd.DataFrame(
        columns=["items", "item_count", "support_count", "support_pct"]
    )
    empty_rules = pd.DataFrame(
        columns=[
            "antecedent", "consequent", "antecedent_support", "consequent_support",
            "support_count", "support", "confidence", "lift", "leverage",
            "conviction", "rule_length",
        ]
    )
    return empty_itemsets, empty_rules, {}


def mining_metrics(metrics: dict) -> None:
    if not metrics:
        return
    cols = st.columns(4)
    cols[0].metric("Frequent itemsets", f"{metrics.get('num_frequent_itemsets', 0):,}")
    cols[1].metric("Association rules", f"{metrics.get('num_rules', 0):,}")
    cols[2].metric("Transactions", f"{metrics.get('num_transactions', 0):,}")
    elapsed = metrics.get("elapsed_seconds")
    cols[3].metric(
        "Mining time",
        f"{elapsed:.1f}s" if isinstance(elapsed, (int, float)) else "—",
    )


def config_line(metrics: dict) -> str:
    if not metrics:
        return ""
    return (
        f"support ≥ {metrics.get('min_support_fraction', 0):.3%} "
        f"({metrics.get('min_support_count', 0):,} transactions) · "
        f"confidence ≥ {metrics.get('min_confidence', 0):.0%} · "
        f"lift ≥ {metrics.get('min_lift', 0):.1f} · "
        f"max itemset length {metrics.get('max_itemset_len', '—')}"
    )


# ---------------------------------------------------------------------------
# A. Dashboard
# ---------------------------------------------------------------------------

def render_dashboard() -> None:
    st.title("Music Pattern Explorer")
    st.markdown(
        """
        Association-rule mining over real Last.fm listening sessions.
        FP-Growth discovers frequent artist/track co-occurrence; association rules
        describe how likely one set of artists is to be followed by another.

        This is **not** a recommendation system: a rule describes historical
        co-occurrence in the dataset, not a prediction about any user.
        """
    )

    metadata = load_metadata()
    itemsets, rules, metrics = current_results()

    st.subheader("Dataset at a glance")
    cleaning = metadata.get("cleaning", {})
    sessionization = metadata.get("sessionization", {})
    identity = metadata.get("identity_resolution", {})

    kpi_cols = st.columns(6)
    kpi_cols[0].metric("Raw listening records", f"{metadata.get('source_rows', cleaning.get('raw_rows', 0)):,}")
    kpi_cols[1].metric("Cleaned records", f"{metadata.get('cleaned_rows', cleaning.get('cleaned_rows', 0)):,}")
    kpi_cols[2].metric("Unique users", f"{metadata.get('unique_users', 0):,}")
    kpi_cols[3].metric("Unique artists", f"{metadata.get('unique_artists', 0):,}")
    kpi_cols[4].metric("Unique tracks", f"{metadata.get('unique_tracks', 0):,}")
    kpi_cols[5].metric("Listening sessions", f"{sessionization.get('sessions', 0):,}")

    st.caption(
        f"Transactions used for mining: **{metrics.get('num_transactions', 0):,}** · "
        f"source: {st.session_state.result_source}"
    )

    if metrics:
        st.subheader("Mining results")
        mining_metrics(metrics)
        st.caption(config_line(metrics))
        if metrics.get("sampled"):
            st.warning(
                "These results come from a **sampled** transaction set. "
                "Support and rule counts are relative to that sample, not the full history."
            )
    else:
        st.info("No mining results loaded yet. Open **Mining Configuration** to run the pipeline.")

    st.subheader("Listening activity")
    col1, col2 = st.columns([1, 1])
    with col1:
        counts = artist_counts().head(15)
        st.plotly_chart(viz.top_items_bar(counts, 15, "Top 15 artists by sessions"), width="stretch")
    with col2:
        tracks = track_counts().head(15)
        st.plotly_chart(viz.top_items_bar(tracks, 15, "Top 15 tracks by sessions"), width="stretch")

    sessions_df = load_sessions_cached()
    per_year = (
        sessions_df.assign(year=sessions_df["session_start"].dt.year)
        .groupby("year")
        .size()
    )
    fig = go.Figure(
        go.Bar(x=per_year.index.astype(str), y=per_year.values, marker_color=viz.COLOR)
    )
    fig.update_layout(
        viz._base_layout("Sessions per year", "Year", "Sessions"),
        margin=dict(l=50, r=20, t=60, b=50),
    )
    st.plotly_chart(fig, width="stretch")

    st.markdown(
        f"""
        **Session definition:** one transaction per listening session; a new session
        starts after **{sessionization.get('inactivity_gap_minutes', 30)} minutes** of
        inactivity. A transaction is the set of distinct artists (or tracks) heard
        in that session, so repeated plays do not inflate support.

        **Identity resolution:** {identity.get('artist', {}).get('ids_resolved', 0):,}
        artist IDs and {identity.get('track', {}).get('ids_resolved', 0):,}
        track IDs were normalized to their most frequent recorded name
        ({identity.get('artist', {}).get('rows_renamed', 0):,}
        artist rows and {identity.get('track', {}).get('rows_renamed', 0):,}
        track rows renamed).
        """
    )


# ---------------------------------------------------------------------------
# B. Dataset Explorer
# ---------------------------------------------------------------------------

def render_dataset_explorer() -> None:
    st.title("Dataset Explorer")
    metadata = load_metadata()
    cleaning = metadata.get("cleaning", {})
    sessionization = metadata.get("sessionization", {})

    tab_raw, tab_clean, tab_quality, tab_dist = st.tabs(
        ["Original sample", "Cleaned sample", "Quality & preprocessing", "Distributions"]
    )

    with tab_raw:
        st.subheader("Raw Last.fm 1K extract (first rows)")
        st.caption(f"File: `{RAW_PATH.name}` — preserved untouched.")
        raw = raw_sample(300)
        st.dataframe(raw, hide_index=True, width="stretch")
        st.caption(f"{len(raw):,} rows shown. The full raw extract has "
                   f"{metadata.get('source_rows', 0):,} records.")

    with tab_clean:
        st.subheader("Cleaned listening events (first rows)")
        st.caption(f"File: `dataset/processed/lastfm_cleaned.parquet`")
        clean = cleaned_sample(300)
        st.dataframe(clean, hide_index=True, width="stretch")
        st.caption(
            f"{metadata.get('cleaned_rows', 0):,} cleaned records · "
            f"{metadata.get('unique_users', 0):,} users · "
            f"{metadata.get('unique_artists', 0):,} artists · "
            f"{metadata.get('unique_tracks', 0):,} tracks."
        )

    with tab_quality:
        st.subheader("Cleaning and identity resolution")
        quality = pd.DataFrame(
            [
                {"step": "Raw rows", "records": cleaning.get("raw_rows", 0), "removed": 0},
                {"step": "Missing user/artist/track", "records": 0, "removed": cleaning.get("missing_user", 0) + cleaning.get("missing_artist", 0) + cleaning.get("missing_track", 0)},
                {"step": "Invalid timestamps", "records": 0, "removed": cleaning.get("invalid_timestamp", 0)},
                {"step": "Exact duplicate records", "records": 0, "removed": cleaning.get("duplicate_rows", 0)},
                {"step": "Cleaned rows", "records": cleaning.get("cleaned_rows", 0), "removed": 0},
            ]
        )
        st.dataframe(quality, hide_index=True, width="stretch")

        identity = metadata.get("identity_resolution", {})
        st.markdown("**Name-variant resolution by MusicBrainz ID**")
        identity_df = pd.DataFrame(
            [
                {
                    "entity": "artist",
                    "ids_resolved": identity.get("artist", {}).get("ids_resolved", 0),
                    "rows_renamed": identity.get("artist", {}).get("rows_renamed", 0),
                },
                {
                    "entity": "track",
                    "ids_resolved": identity.get("track", {}).get("ids_resolved", 0),
                    "rows_renamed": identity.get("track", {}).get("rows_renamed", 0),
                },
            ]
        )
        st.dataframe(identity_df, hide_index=True, width="stretch")
        st.caption(identity.get("method", ""))

        st.subheader("Sessionization")
        session_df = pd.DataFrame(
            [
                {"metric": "Inactivity gap", "value": f"{sessionization.get('inactivity_gap_minutes', 30)} minutes"},
                {"metric": "Sessions", "value": f"{sessionization.get('sessions', 0):,}"},
                {"metric": "Events inside sessions", "value": f"{sessionization.get('events_in_sessions', 0):,}"},
                {"metric": "Average events per session", "value": f"{sessionization.get('avg_events_per_session', 0):.2f}"},
                {"metric": "Average artists per session", "value": f"{sessionization.get('avg_items_per_artist_session', 0):.2f}"},
                {"metric": "Average tracks per session", "value": f"{sessionization.get('avg_items_per_track_session', 0):.2f}"},
                {"metric": "Median session length (minutes)", "value": f"{sessionization.get('median_session_minutes', 0):.2f}"},
            ]
        )
        st.dataframe(session_df, hide_index=True, width="stretch")

        st.markdown("**Transaction definition**")
        st.info(metadata.get("transaction_definition", ""))
        st.warning(
            "The dataset has no genre column. Genre-level mining would require an "
            "external genre mapping, so this project does not invent one."
        )

    with tab_dist:
        st.subheader("Top users by listening events")
        users = user_event_counts().head(20).rename_axis("user_id").reset_index(name="events")
        st.dataframe(users, hide_index=True, width="stretch")

        st.subheader("Top artists by number of sessions")
        artists = artist_counts().head(20).rename_axis("artist").reset_index(name="sessions")
        st.dataframe(artists, hide_index=True, width="stretch")

        st.subheader("Top tracks by number of sessions")
        tracks = track_counts().head(20).rename_axis("track").reset_index(name="sessions")
        st.dataframe(tracks, hide_index=True, width="stretch")

        st.markdown("**Session length distribution**")
        sessions_df = load_sessions_cached()
        minutes = (
            (sessions_df["session_end"] - sessions_df["session_start"])
            .dt.total_seconds() / 60
        )
        st.plotly_chart(
            viz.histogram(minutes, "Session length (clipped at p99)", "Minutes", bins=50),
            width="stretch",
        )


# ---------------------------------------------------------------------------
# C. Mining Configuration
# ---------------------------------------------------------------------------

def render_mining_config() -> None:
    st.title("Mining Configuration")
    st.markdown(
        """
        FP-Growth is re-run with the selected settings. The full 908,877-session
        table takes roughly 1–2 minutes at low support; use a transaction limit
        for a faster, clearly-labelled sample.
        """
    )

    with st.form("mining_form"):
        col1, col2 = st.columns(2)
        item_level = col1.selectbox(
            "Transaction type", ["artist", "track"], index=0,
            help="Artist-level baskets have more support; track-level baskets are sparser.",
        )
        # Sliders use percent units so the labels read naturally; the
        # fractions are restored before passing them to the miner.
        min_support_pct = col2.slider(
            "Minimum support (%)", 0.05, 5.0, DEFAULT_MIN_SUPPORT * 100, 0.05,
            format="%.3f%%",
        )
        col3, col4 = st.columns(2)
        min_confidence_pct = col3.slider(
            "Minimum confidence (%)", 5, 100, int(DEFAULT_MIN_CONFIDENCE * 100), 1,
            format="%.0f%%",
        )
        min_support = float(min_support_pct) / 100
        min_confidence = float(min_confidence_pct) / 100
        min_lift = col4.slider("Minimum lift", 1.0, 5.0, DEFAULT_MIN_LIFT, 0.1)

        col5, col6 = st.columns(2)
        max_len = col5.selectbox("Maximum itemset length", [2, 3, 4, 5, 6], index=DEFAULT_MAX_LEN - 2)
        limit = col6.number_input(
            "Transaction limit (0 = all sessions)", min_value=0, max_value=1_000_000,
            value=0, step=1000,
        )

        run = st.form_submit_button("Run mining", type="primary")

    if run:
        with st.spinner("Running FP-Growth… this can take a minute on full data"):
            itemsets, rules, metrics = mine_transactions(
                item_level,
                float(min_support),
                float(min_confidence),
                float(min_lift),
                int(max_len),
                int(limit),
            )
        st.session_state.itemsets = itemsets
        st.session_state.rules = rules
        st.session_state.metrics = metrics
        st.session_state.result_source = "live run"
        st.session_state.result_level = item_level
        st.rerun()

    st.subheader("Current results")
    metrics = st.session_state.metrics or {}
    if metrics:
        st.markdown(f"**Source:** {st.session_state.result_source} · **Level:** {st.session_state.result_level}")
        st.caption(config_line(metrics))
        mining_metrics(metrics)
        if metrics.get("sampled"):
            st.warning("Sampled transaction set: results are not full-dataset results.")
        if metrics.get("peak_memory_mb"):
            st.caption(f"Peak process memory during mining: {metrics['peak_memory_mb']:.1f} MB")
    else:
        st.info("No results yet. Configure the mining run above, or load the precomputed full results.")

    st.markdown("**Load precomputed full results**")
    load_level = st.selectbox("Level", ["artist", "track"], key="preload_level")
    if st.button("Load precomputed results"):
        load_precomputed_into_state(load_level)
        st.rerun()


# ---------------------------------------------------------------------------
# D. Frequent Itemsets Explorer
# ---------------------------------------------------------------------------

def render_itemsets() -> None:
    st.title("Frequent Itemsets")
    itemsets, _, metrics = current_results()
    if itemsets.empty:
        st.info("No frequent itemsets available. Run mining first.")
        return

    st.caption(config_line(metrics))

    with st.expander("Metrics", expanded=False):
        st.dataframe(
            pd.DataFrame(
                [
                    {"metric": "Frequent itemsets", "value": f"{len(itemsets):,}"},
                    {"metric": "Single items", "value": f"{(itemsets['item_count'] == 1).sum():,}"},
                    {"metric": "Pairs", "value": f"{(itemsets['item_count'] == 2).sum():,}"},
                    {"metric": "Longer itemsets", "value": f"{(itemsets['item_count'] >= 3).sum():,}"},
                ]
            ),
            hide_index=True,
            width="stretch",
        )

    col1, col2, col3 = st.columns([2, 1, 1])
    search = col1.text_input("Search items (substring)", placeholder="e.g. led zeppelin")
    min_support = col2.slider(
        "Minimum support count", 0, int(max(1, itemsets["support_count"].max())),
        value=int(min(1000, max(1, itemsets["support_count"].min()))),
    )
    max_length = col3.selectbox("Max item count", [1, 2, 3, 4, 5, 10], index=4)

    filtered = itemsets.copy()
    if search:
        mask = filtered["items"].str.contains(search, case=False, na=False, regex=False)
        filtered = filtered[mask]
    filtered = filtered[filtered["support_count"] >= min_support]
    filtered = filtered[filtered["item_count"] <= max_length]

    sort_col, sort_dir = st.columns([1, 1])
    sort_by = sort_col.selectbox(
        "Sort by", ["support_count", "item_count", "items"], index=0
    )
    descending = sort_dir.checkbox("Descending", value=True)

    if not filtered.empty:
        filtered = filtered.sort_values(sort_by, ascending=not descending)
        show = filtered.head(2000).copy()
        show["support_pct"] = show["support_pct"].map(lambda x: f"{x:.4%}")
        st.dataframe(show, hide_index=True, width="stretch")
        st.caption(f"Showing {len(show):,} of {len(filtered):,} matching itemsets.")
    else:
        st.info("No itemsets match the current filters.")
        return

    st.download_button(
        "Download filtered itemsets (CSV)",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="frequent_itemsets_filtered.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# E. Association Rules Explorer
# ---------------------------------------------------------------------------

def render_rules() -> None:
    st.title("Association Rules")
    _, rules, metrics = current_results()
    if rules.empty:
        st.info("No association rules available. Run mining first.")
        return

    st.caption(config_line(metrics))
    st.markdown(
        "Confidence is P(consequent | antecedent); lift compares co-occurrence "
        "with independence. High lift on rare items can look impressive while "
        "support remains tiny — check all three."
    )

    col1, col2, col3 = st.columns(3)
    min_sup = col1.slider(
        "Minimum support", 0.0, float(max(0.01, rules["support"].max())),
        value=float(min(0.001, rules["support"].max())), format="%.4f",
    )
    min_conf = col2.slider("Minimum confidence", 0.0, 1.0, float(min(0.5, rules["confidence"].max())), format="%.2f")
    min_lift = col3.slider("Minimum lift", 1.0, float(max(2.0, rules["lift"].max())), value=1.0, step=0.1)

    search = st.text_input("Search antecedent or consequent", placeholder="e.g. zeppelin")
    sort_by = st.selectbox("Sort by", ["lift", "confidence", "support", "support_count"], index=0)
    ascending = st.checkbox("Ascending", value=False)

    filtered = rules[
        (rules["support"] >= min_sup)
        & (rules["confidence"] >= min_conf)
        & (rules["lift"] >= min_lift)
    ].copy()
    if search:
        mask = filtered.apply(
            lambda row: search.lower() in row["antecedent"].lower()
            or search.lower() in row["consequent"].lower(),
            axis=1,
        )
        filtered = filtered[mask]
    filtered = filtered.sort_values(sort_by, ascending=ascending)

    show = filtered.head(1000).copy()
    for column in ("support", "confidence", "lift", "leverage", "conviction"):
        if column in show:
            show[column] = show[column].map(lambda x: f"{x:.4f}" if pd.notna(x) else "")
    st.dataframe(show, hide_index=True, width="stretch")
    st.caption(f"Showing {len(show):,} of {len(filtered):,} matching rules.")

    st.download_button(
        "Download filtered rules (CSV)",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="association_rules_filtered.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# F. Music Pattern Explorer
# ---------------------------------------------------------------------------

def _as_items(value) -> list[str]:
    """Return the item list from a JSON column, with a safe fallback."""
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return [part.strip() for part in value.split("+")]
        if isinstance(parsed, list):
            return [str(v) for v in parsed]
    return []


def _contains_item(items_value, item: str) -> bool:
    return item in _as_items(items_value)


def resolve_item(query: str, candidates: list[str]) -> str | None:
    query = query.strip()
    if not query:
        return None
    if query in candidates:
        return query
    matches = difflib.get_close_matches(query, candidates, n=3, cutoff=0.6)
    return matches[0] if matches else None


def render_pattern_explorer() -> None:
    st.title("Music Pattern Explorer")
    st.markdown(
        "Select an artist or track to see the frequent itemsets and rules it "
        "appears in, plus the strength of each association. This inspects "
        "historical co-occurrence — it does not recommend music to a user."
    )

    itemsets, rules, metrics = current_results()
    if itemsets.empty:
        st.info("No mining results available. Run mining first.")
        return

    singles = itemsets[itemsets["item_count"] == 1].copy()
    candidates = (
        singles.sort_values("support_count", ascending=False)["items"].head(400).tolist()
    )
    if not candidates:
        st.info("No singleton itemsets available.")
        return

    col1, col2 = st.columns([2, 1])
    chosen = col1.selectbox("Choose a frequent item", ["(type a name below)"] + candidates[:200])
    custom = col2.text_input("…or type an artist/track", placeholder="e.g. Radiohead")

    item = None
    if chosen and chosen != "(type a name below)":
        item = chosen
    elif custom:
        item = resolve_item(custom, candidates)
        if item is None:
            st.warning("No close match among the top frequent items. Try a different spelling.")

    if not item:
        st.info("Select an item or type a name to explore its patterns.")
        return

    items_json_col = "items_json" if "items_json" in itemsets.columns else "items"
    item_rows = itemsets[itemsets[items_json_col].apply(lambda v: _as_items(v) == [item])]
    if item_rows.empty:
        st.info(f"'{item}' is not in the current frequent-itemset result (below the support threshold).")
        return
    item_support = int(item_rows.iloc[0]["support_count"])
    item_pct = float(item_rows.iloc[0]["support_pct"])

    st.subheader(item)
    m1, m2, m3 = st.columns(3)
    m1.metric("Sessions containing item", f"{item_support:,}")
    m2.metric("Support", f"{item_pct:.3%}")
    rules_ante_col = "antecedent_json" if "antecedent_json" in rules.columns else "antecedent"
    rules_conseq_col = "consequent_json" if "consequent_json" in rules.columns else "consequent"
    m3.metric(
        "Rules containing item",
        f"{int(rules.apply(lambda r: _contains_item(r[rules_ante_col], item) or _contains_item(r[rules_conseq_col], item), axis=1).sum()):,}",
    )

    containing = itemsets[itemsets[items_json_col].apply(lambda v: _contains_item(v, item))].copy()
    containing = containing[containing["item_count"] >= 2].copy()

    if not containing.empty:
        # Lift of each itemset relative to the single item:
        # support(itemset) * N / (support(item) * support(other items)).
        totals = max(1, int(metrics.get("num_transactions", 0)))
        support_lookup = {
            tuple(_as_items(v)): int(count)
            for v, count in zip(itemsets[items_json_col], itemsets["support_count"])
        }
        lifts = []
        for _, row in containing.iterrows():
            others = [p for p in _as_items(row[items_json_col]) if p != item]
            other_key = tuple(sorted(others))
            other_support = int(support_lookup.get(other_key, 0))
            if item_support and other_support:
                lifts.append(row["support_count"] * totals / (item_support * other_support))
            else:
                lifts.append(float("nan"))
        containing["lift_vs_item"] = lifts
        containing = containing.sort_values("support_count", ascending=False)
        show = containing[["items", "item_count", "support_count", "support_pct", "lift_vs_item"]].head(100)
        show["support_pct"] = show["support_pct"].map(lambda x: f"{x:.4%}")
        show["lift_vs_item"] = show["lift_vs_item"].map(lambda x: f"{x:.2f}" if pd.notna(x) else "")
        st.markdown("**Frequent itemsets containing the item**")
        st.dataframe(show, hide_index=True, width="stretch")

    if not rules.empty:
        mask = rules.apply(
            lambda r: _contains_item(r[rules_ante_col], item)
            or _contains_item(r[rules_conseq_col], item),
            axis=1,
        )
        rule_subset = rules[mask].copy()
        if not rule_subset.empty:
            st.markdown("**Association rules containing the item**")
            show_rules = rule_subset.head(100)[
                ["antecedent", "consequent", "support", "confidence", "lift"]
            ].copy()
            for column in ("support", "confidence", "lift"):
                show_rules[column] = show_rules[column].map(lambda x: f"{x:.4f}")
            st.dataframe(show_rules, hide_index=True, width="stretch")

    st.markdown("**Underlying transaction counts**")
    st.caption(
        "A sample of sessions containing the item at the selected transaction level. "
        "Counts reflect the mined session table."
    )
    sessions_df = load_sessions_cached()
    column = "items_artist" if st.session_state.result_level == "artist" else "items_track"
    mask = sessions_df[column].apply(lambda items: item in set(items))
    sample = sessions_df.loc[mask, ["user_id", "session_start", "event_count", column]].head(20)
    if sample.empty:
        st.info("No sessions found for this item in the session table.")
    else:
        st.dataframe(sample, hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# G. Visual Analytics
# ---------------------------------------------------------------------------

def render_visuals() -> None:
    st.title("Visual Analytics")
    itemsets, rules, metrics = current_results()
    if itemsets.empty:
        st.info("No mining results available. Run mining first.")
        return

    st.caption(config_line(metrics))

    st.subheader("Frequent patterns")
    col1, col2 = st.columns([1, 1])
    with col1:
        top = itemsets.head(20).iloc[::-1]
        labels = top["items"]
        fig = go.Figure(
            go.Bar(x=top["support_count"], y=labels, orientation="h", marker_color=viz.COLOR)
        )
        fig.update_layout(
            viz._base_layout("Top 20 frequent itemsets by support", "Support count", "Itemset"),
            yaxis=dict(autorange="reversed", tickfont=dict(size=9)),
        )
        st.plotly_chart(fig, width="stretch")
    with col2:
        st.plotly_chart(
            viz.itemsets_size_distribution(itemsets.assign(itemset_size=itemsets["item_count"])),
            width="stretch",
        )

    st.subheader("Association rule analytics")
    if rules.empty:
        st.info("No rules at the current thresholds.")
        return
    col1, col2 = st.columns([1, 1])
    with col1:
        st.plotly_chart(viz.lift_distribution(rules), width="stretch")
    with col2:
        st.plotly_chart(viz.support_confidence_scatter(rules), width="stretch")

    st.subheader("Association rule network")
    st.plotly_chart(viz.rule_network(rules, max_rules=40), width="stretch")

    st.subheader("FP-tree (small sample for readability)")
    sessions_df = load_sessions_cached()
    sample = sessions_df.sample(n=min(500, len(sessions_df)), random_state=7)
    transactions = build_transactions(sample, item_level=st.session_state.result_level or DEFAULT_LEVEL)["items"].tolist()
    min_support = max(2, int(0.02 * len(transactions)))
    root, header = build_fp_tree(transactions, min_support)
    st.plotly_chart(viz.fptree_figure(root, max_nodes=80), width="stretch")
    st.caption(
        f"FP-tree built from {len(transactions)} sampled sessions with min support "
        f"{min_support}; full trees are too large to render."
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(page_title="Music Pattern Explorer", page_icon="🎵", layout="wide")
    init_state()

    if st.session_state.result_source == "none":
        load_precomputed_into_state(DEFAULT_LEVEL)

    with st.sidebar:
        st.header("Music Pattern Explorer")
        section = st.radio(
            "Section",
            [
                "Dashboard",
                "Dataset Explorer",
                "Mining Configuration",
                "Frequent Itemsets",
                "Association Rules",
                "Music Pattern Explorer",
                "Visual Analytics",
            ],
        )
        st.divider()
        metadata = load_metadata()
        st.caption(
            f"Raw records: {metadata.get('source_rows', 0):,}\n\n"
            f"Users: {metadata.get('unique_users', 0):,} · "
            f"Sessions: {metadata.get('sessionization', {}).get('sessions', 0):,}"
        )
        st.caption("Dataset: Last.fm 1K users (real listening history)")

    if section == "Dashboard":
        render_dashboard()
    elif section == "Dataset Explorer":
        render_dataset_explorer()
    elif section == "Mining Configuration":
        render_mining_config()
    elif section == "Frequent Itemsets":
        render_itemsets()
    elif section == "Association Rules":
        render_rules()
    elif section == "Music Pattern Explorer":
        render_pattern_explorer()
    else:
        render_visuals()


if __name__ == "__main__":
    main()