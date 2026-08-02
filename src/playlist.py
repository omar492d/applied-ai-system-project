"""
Turn an uploaded playlist CSV into catalog rows (Engine A's positives).

A playlist export can come from different sources with different columns and,
crucially, WITHOUT reliable audio features (Spotify deprecated audio-features for
new apps in Nov 2024; YouTube Music Takeout never had them). So we keep only the
one thing every source shares -- title + artist -- and recover the audio features
by fuzzy-matching each song back to the catalog. Songs not in the catalog are
dropped and reported (input/output guardrail).

Public API:
    parse_playlist_csv(source) -> DataFrame[title, artist]
    match_playlist_to_catalog(pl_df, catalog, threshold) -> (matched_df, unmatched, report)
"""
from __future__ import annotations

import io
import os
from typing import Dict, List, Tuple

import pandas as pd

import data_loader as dl


class PlaylistError(ValueError):
    """Raised when an uploaded playlist can't be understood (bad/empty file)."""


# Header keywords, most-specific first. Artist is detected before title so that a
# generic "name" hint can't grab the artist column, and "album" columns are skipped.
_ARTIST_HINTS = ["artist name", "artist(s)", "artists", "artist"]
_TITLE_HINTS = [
    "track name", "song title", "song name", "track title",
    "title", "song", "track", "name",
]


def _read_raw(source) -> pd.DataFrame:
    """Read a playlist from a DataFrame, file-like (Streamlit upload), bytes, path, or CSV text."""
    if isinstance(source, pd.DataFrame):
        return source
    if hasattr(source, "read"):  # Streamlit UploadedFile / any file object
        data = source.read()
        buf = io.BytesIO(data) if isinstance(data, (bytes, bytearray)) else io.StringIO(data)
        return pd.read_csv(buf)
    if isinstance(source, (bytes, bytearray)):
        return pd.read_csv(io.BytesIO(bytes(source)))
    if isinstance(source, str):
        if os.path.exists(source):
            return pd.read_csv(source)
        return pd.read_csv(io.StringIO(source))
    raise PlaylistError(f"Unsupported playlist source type: {type(source).__name__}")


def _find_col(columns, hints) -> str | None:
    lowered = {c: str(c).strip().lower() for c in columns}
    for hint in hints:
        for c in columns:
            if hint in lowered[c]:
                return c
    return None


def _detect_columns(df: pd.DataFrame) -> Tuple[str | None, str | None]:
    artist_col = _find_col(df.columns, _ARTIST_HINTS)
    title_col = None
    for hint in _TITLE_HINTS:
        for c in df.columns:
            low = str(c).strip().lower()
            if c == artist_col or "album" in low:
                continue
            if hint in low:
                title_col = c
                break
        if title_col:
            break
    return title_col, artist_col


def parse_playlist_csv(source) -> pd.DataFrame:
    """Parse any supported playlist source into a clean DataFrame[title, artist]."""
    try:
        df = _read_raw(source)
    except PlaylistError:
        raise
    except Exception as exc:  # noqa: BLE001 - surface a friendly message to the UI
        raise PlaylistError(f"Could not read the file as CSV: {exc}") from exc

    if df.shape[1] == 0 or len(df) == 0:
        raise PlaylistError("The playlist file is empty.")

    title_col, artist_col = _detect_columns(df)
    if title_col is None:
        title_col = df.columns[0]  # last resort: assume the first column is the title

    titles = df[title_col].astype(str).str.strip()
    if artist_col is not None:
        artists = df[artist_col].astype(str).str.strip()
    else:
        # No artist column: try to split "Title - Artist" lines; else leave blank.
        split = titles.str.split(r"\s+-\s+", n=1, expand=True)
        if split.shape[1] == 2 and split[1].notna().any():
            titles = split[0].str.strip()
            artists = split[1].fillna("").str.strip()
        else:
            artists = pd.Series([""] * len(titles), index=titles.index)

    out = pd.DataFrame({"title": titles, "artist": artists})
    out = out[out["title"].str.len() > 0]
    out = out[~out["title"].str.lower().isin({"nan", "none"})]
    out = out.drop_duplicates().reset_index(drop=True)
    if len(out) == 0:
        raise PlaylistError("No song titles found in the playlist.")
    return out


def match_playlist_to_catalog(
    pl_df: pd.DataFrame, catalog: pd.DataFrame, threshold: int = 85
) -> Tuple[pd.DataFrame, List[Dict], str]:
    """
    Fuzzy-match each playlist song to a catalog row.

    Returns:
        matched_df : catalog rows (unique) for the songs we found -> Engine A positives
        unmatched  : [{title, artist}, ...] songs not in the catalog (dropped)
        report     : human-readable summary for the UI
    """
    index = dl.build_match_index(catalog)
    matched_rows, unmatched = [], []
    for _, r in pl_df.iterrows():
        row = dl.fuzzy_match_one(r["title"], r["artist"], catalog, index, threshold)
        if row is None:
            unmatched.append({"title": r["title"], "artist": r["artist"]})
        else:
            matched_rows.append(row)

    if matched_rows:
        matched_df = (
            pd.DataFrame(matched_rows)
            .drop_duplicates(subset=["track_id"])
            .reset_index(drop=True)
        )
    else:
        matched_df = catalog.iloc[0:0].copy()

    n_total = len(pl_df)
    report = f"Matched {len(matched_df)}/{n_total} playlist songs to the catalog"
    if unmatched:
        report += f" ({len(unmatched)} not found, skipped)"
    return matched_df, unmatched, report
