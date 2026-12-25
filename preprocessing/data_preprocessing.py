"""
Data preprocessing for the Music Listening Pattern Mining project.

Pipeline
--------
1. Load the raw Last.fm 1K parquet file (preserved untouched in dataset/raw).
2. Clean the listening records:
   - drop rows with missing/empty user, artist or track identifiers/names,
   - drop exact duplicate records,
   - drop rows with unparseable or implausible timestamps.
3. Sessionize each user's listening history:
   - records are ordered by timestamp per user,
   - a new listening session starts whenever the gap between consecutive
     scrobbles exceeds INACTIVITY_GAP_MINUTES (30 minutes by default).
4. Build one transaction per session. A transaction is the *set* of distinct
   items heard during that session, so repeated plays of the same track do not
   inflate support. Both artist-level and track-level items are stored in the
   same pass.

Why sessions and not one transaction per user?
---------------------------------------------
Putting every song a user ever played into a single transaction would produce
one enormous basket per user, burying any real co-listening signal and making
support meaningless. Sessions keep the transaction granularity close to a real
listening episode and are a standard sessionization approach in market-basket
analysis on clickstream/log data.

The dataset has no genre column, so genre-level mining is not possible without
an external mapping; the app reports this explicitly instead of inventing
genres.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# A gap longer than this starts a new listening session.
DEFAULT_GAP_MINUTES = 30

# Plausible listening-history window for the Last.fm 1K dataset (2005-2009).
MIN_YEAR = 2004
MAX_YEAR = 2010

_WHITESPACE_RE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Loading and cleaning
# ---------------------------------------------------------------------------

def load_raw_dataset(path: str | Path) -> pd.DataFrame:
    """Load the raw Last.fm parquet file without modifying it."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {path}")
    return pd.read_parquet(path)


def resolve_identity_names(
    df: pd.DataFrame,
    id_col: str = "artist_id",
    name_col: str = "artist_name",
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Resolve name variants that share a database identifier.

    The Last.fm extract carries MusicBrainz MBIDs. The same artist or track
    can appear under several spellings ("Led Zeppelin" / "Lez Zeppelin" /
    "Dread Zeppelin"). This assigns the most frequently recorded name for
    each ID and rewrites the name column, so mining uses one canonical label
    per entity. Rows without an ID keep their recorded name.

    Returns the updated frame and counts of IDs resolved / rows renamed.
    """
    valid = df[id_col].notna() & df[name_col].notna()
    if not valid.any():
        return df, {"id_column": id_col, "name_column": name_col,
                    "ids_resolved": 0, "rows_renamed": 0}

    pairs = (
        df.loc[valid]
        .groupby([id_col, name_col], dropna=True)
        .size()
        .reset_index(name="count")
        .sort_values([id_col, "count"], ascending=[True, False], kind="mergesort")
    )
    canonical = (
        pairs.drop_duplicates(subset=[id_col], keep="first")
        .set_index(id_col)[name_col]
    )

    mapped = df[id_col].map(canonical)
    change_mask = (
        valid
        & mapped.notna()
        & (df[name_col].astype("string") != mapped.astype("string"))
    )

    out = df.copy()
    out.loc[change_mask, name_col] = mapped[change_mask]
    stats = {
        "id_column": id_col,
        "name_column": name_col,
        "ids_resolved": int(canonical.shape[0]),
        "rows_renamed": int(change_mask.sum()),
    }
    return out, stats


def _normalize_names(series: pd.Series) -> pd.Series:
    """Strip leading/trailing whitespace and collapse inner whitespace runs."""
    return series.astype("string").str.strip().str.replace(_WHITESPACE_RE, " ", regex=True)


def clean_records(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove invalid, empty and duplicate listening records.

    Returns the cleaned frame and a dictionary of counts explaining what was
    removed (used by the Streamlit dataset explorer and the README).
    """
    stats: dict[str, int] = {
        "raw_rows": int(len(df)),
        "missing_user": 0,
        "missing_artist": 0,
        "missing_track": 0,
        "invalid_timestamp": 0,
        "duplicate_rows": 0,
        "cleaned_rows": 0,
    }

    df = df.copy()

    # Normalise identifiers/names before checking for empties so that strings
    # such as "   " are treated as missing.
    for col in ("user_id", "artist_name", "track_name"):
        if col in df.columns:
            df[col] = _normalize_names(df[col])

    missing_mask = (
        df["user_id"].isna()
        | df["artist_name"].isna()
        | df["track_name"].isna()
    )
    stats["missing_user"] = int(df["user_id"].isna().sum())
    stats["missing_artist"] = int(df["artist_name"].isna().sum())
    stats["missing_track"] = int(df["track_name"].isna().sum())
    df = df.loc[~missing_mask].copy()

    # Timestamps must be parseable and inside the dataset's plausible window.
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    bad_ts = df["timestamp"].isna()
    years = df["timestamp"].dt.year
    implausible = years.lt(MIN_YEAR) | years.gt(MAX_YEAR)
    stats["invalid_timestamp"] = int((bad_ts | implausible).sum())
    df = df.loc[~(bad_ts | implausible)].copy()

    # Exact duplicate scrobbles (same user, time, artist and track).
    before = len(df)
    df = df.drop_duplicates(
        subset=["user_id", "timestamp", "artist_id", "artist_name", "track_id", "track_name"],
        keep="first",
    )
    stats["duplicate_rows"] = int(before - len(df))

    # Stable, readable ordering.
    df = df.sort_values(["user_id", "timestamp"], kind="mergesort").reset_index(drop=True)

    stats["cleaned_rows"] = int(len(df))
    return df, stats


# ---------------------------------------------------------------------------
# Sessionization and transaction construction
# ---------------------------------------------------------------------------

def sessionize(
    df: pd.DataFrame,
    gap_minutes: int = DEFAULT_GAP_MINUTES,
    progress: bool = False,
) -> pd.DataFrame:
    """Turn a cleaned, user-sorted frame into one row per listening session.

    Returns a frame with one row per session and both item views:
      items_artist : tuple of distinct artist names in the session
      items_track  : tuple of distinct track names in the session
    plus timing and cardinality columns.
    """
    gap_ms = int(gap_minutes) * 60 * 1000
    records: list[tuple] = []

    total_users = df["user_id"].nunique()
    processed_users = 0

    # groupby yields each user's rows in the frame's order (already sorted).
    for user_id, group in df.groupby("user_id", sort=False):
        processed_users += 1
        if progress and processed_users % 100 == 0:
            print(f"  sessionized {processed_users}/{total_users} users", flush=True)

        stamps = group["timestamp"].to_numpy(dtype="datetime64[ns]")
        items_artist = group["artist_name"].to_numpy(dtype=object)
        items_track = group["track_name"].to_numpy(dtype=object)

        if len(stamps) == 0:
            continue

        # A session boundary is any gap greater than the inactivity threshold.
        new_session = np.empty(len(stamps), dtype=bool)
        new_session[0] = True
        if len(stamps) > 1:
            deltas = np.diff(stamps).astype("timedelta64[ms]").astype(np.int64)
            new_session[1:] = deltas > gap_ms
        session_ids = np.cumsum(new_session) - 1

        starts = np.flatnonzero(new_session)
        ends = np.r_[starts[1:], len(stamps)]

        for start, end in zip(starts, ends):
            # np.unique gives sorted, de-duplicated items (set semantics).
            artist_items = tuple(np.unique(items_artist[start:end]).tolist())
            track_items = tuple(np.unique(items_track[start:end]).tolist())
            records.append(
                (
                    user_id,
                    int(session_ids[start]),
                    stamps[start],
                    stamps[end - 1],
                    int(end - start),
                    artist_items,
                    track_items,
                )
            )

    columns = [
        "user_id",
        "session_id",
        "session_start",
        "session_end",
        "event_count",
        "items_artist",
        "items_track",
    ]
    return pd.DataFrame.from_records(records, columns=columns)


def build_transactions(
    sessions: pd.DataFrame,
    item_level: str = "artist",
) -> pd.DataFrame:
    """Project sessions into the chosen transaction level.

    item_level is either 'artist' or 'track'. The returned frame keeps the
    session key so counts can be traced back to raw listening events.
    """
    if item_level not in ("artist", "track"):
        raise ValueError("item_level must be 'artist' or 'track'")
    col = f"items_{item_level}"
    out = pd.DataFrame(
        {
            "user_id": sessions["user_id"],
            "session_id": sessions["session_id"],
            "session_start": sessions["session_start"],
            "event_count": sessions["event_count"],
            "items": sessions[col],
        }
    )
    out["item_count"] = out["items"].apply(len)
    return out


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def prepare_dataset(
    raw_path: str | Path,
    processed_dir: str | Path,
    gap_minutes: int = DEFAULT_GAP_MINUTES,
    progress: bool = True,
    outputs_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run the full preprocessing pipeline and persist all artefacts.

    Writes:
      dataset/processed/lastfm_cleaned.parquet   (cleaned listening events)
      dataset/processed/sessions.parquet         (one row per listening session)
      outputs/preprocessing_metadata.json        (counts, timings, definitions)
    """
    raw_path = Path(raw_path)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    # Metadata belongs in the project's outputs/ folder when the processed data
    # lives in <project>/dataset/processed, alongside the raw dataset.
    if outputs_dir is None:
        outputs_dir = (
            processed_dir.parent.parent / "outputs"
            if processed_dir.name == "processed"
            else processed_dir.parent / "outputs"
        )
    outputs_dir = Path(outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    if progress:
        print(f"[1/4] Loading raw dataset: {raw_path}", flush=True)
    raw = load_raw_dataset(raw_path)
    load_seconds = time.perf_counter() - started

    if progress:
        print(f"[2/4] Cleaning {len(raw):,} raw records", flush=True)
    cleaned, clean_stats = clean_records(raw)
    del raw

    if progress:
        print("[2b/4] Resolving artist/track name variants by database ID", flush=True)
    cleaned, artist_identity = resolve_identity_names(
        cleaned, "artist_id", "artist_name"
    )
    cleaned, track_identity = resolve_identity_names(
        cleaned, "track_id", "track_name"
    )

    if progress:
        print(f"[3/4] Sessionizing with a {gap_minutes}-minute gap", flush=True)
    sessions_started = time.perf_counter()
    sessions = sessionize(cleaned, gap_minutes=gap_minutes, progress=progress)
    session_seconds = time.perf_counter() - sessions_started

    cleaned_path = processed_dir / "lastfm_cleaned.parquet"
    sessions_path = processed_dir / "sessions.parquet"
    cleaned.to_parquet(cleaned_path, index=False)
    sessions.to_parquet(sessions_path, index=False)
    del cleaned

    # Re-read the cleaned frame only for the final summary statistics.
    summary = pd.read_parquet(cleaned_path, columns=["user_id", "artist_name", "track_name"])
    metadata = {
        "source_file": str(raw_path),
        "source_rows": clean_stats["raw_rows"],
        "cleaning": clean_stats,
        "cleaned_rows": int(len(summary)),
        "unique_users": int(summary["user_id"].nunique()),
        "unique_artists": int(summary["artist_name"].nunique()),
        "unique_tracks": int(summary["track_name"].nunique()),
        "sessionization": {
            "inactivity_gap_minutes": int(gap_minutes),
            "sessions": int(len(sessions)),
            "events_in_sessions": int(sessions["event_count"].sum()),
            "avg_events_per_session": float(sessions["event_count"].mean()),
            "avg_items_per_artist_session": float(
                sessions["items_artist"].apply(len).mean()
            ),
            "avg_items_per_track_session": float(
                sessions["items_track"].apply(len).mean()
            ),
            "median_session_minutes": float(
                (sessions["session_end"] - sessions["session_start"])
                .dt.total_seconds()
                .div(60)
                .median()
            ),
        },
        "identity_resolution": {
            "artist": artist_identity,
            "track": track_identity,
            "method": (
                "Most frequently recorded name per MusicBrainz ID; rows "
                "without an ID keep their recorded name."
            ),
        },
        "transaction_definition": (
            "One transaction per listening session; the transaction is the set "
            "of distinct artists (or tracks) heard during that session. A new "
            f"session starts after {gap_minutes} minutes of inactivity."
        ),
        "note": (
            "The Last.fm 1K extract contains user, timestamp, artist and track "
            "only. Genre is not present, so no genre items are mined."
        ),
        "timing_seconds": {
            "load": round(load_seconds, 2),
            "sessionize": round(session_seconds, 2),
            "total": round(time.perf_counter() - started, 2),
        },
    }

    metadata_path = outputs_dir / "preprocessing_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")

    if progress:
        print(
            f"[4/4] Done: {len(sessions):,} sessions from "
            f"{metadata['unique_users']:,} users in {metadata['timing_seconds']['total']:.1f}s",
            flush=True,
        )

    return metadata


def load_sessions(processed_dir: str | Path) -> pd.DataFrame:
    """Load the session table produced by :func:`prepare_dataset`.

    ``processed_dir`` may be the processed-data directory or the sessions
    parquet file itself.
    """
    path = Path(processed_dir)
    if path.is_dir():
        path = path / "sessions.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run the preprocessing pipeline first."
        )
    return pd.read_parquet(path)


def load_transactions(
    processed_dir: str | Path,
    item_level: str = "artist",
) -> pd.DataFrame:
    """Return transactions for the requested item level.

    The sessions table stores both artist- and track-level baskets, so no
    re-sessionization is required when the user switches transaction type.
    """
    sessions = load_sessions(processed_dir)
    return build_transactions(sessions, item_level=item_level)