"""
Catalog loading, normalization, and fuzzy-matching helpers for MoodMatch 2.0.

The catalog is the HuggingFace `maharshipandya/spotify-tracks-dataset` (114k tracks
with real audio features). This module is the single source of truth for:

  * which columns are model features (NUMERIC_FEATURES) vs text (TEXT_COLS),
  * how a (title, artist) pair is normalized into a match key, and
  * how an arbitrary song is fuzzy-matched back to a catalog row.

The same fuzzy-match is reused in two places:
  * playlist.py  -> turn an uploaded playlist into catalog rows (Engine A's positives)
  * llm_suggester.py -> ground Gemini's suggestions against real songs (Engine B guardrail)
"""
from __future__ import annotations

import os
import re
from typing import Optional, Dict

import pandas as pd
from rapidfuzz import fuzz, process

# --- Paths -----------------------------------------------------------------
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
FULL_CATALOG = os.path.join(DATA_DIR, "spotify_tracks.csv")   # gitignored, ~114k rows
SAMPLE_CATALOG = os.path.join(DATA_DIR, "sample_tracks.csv")  # committed, ~2k rows

# --- Column contract -------------------------------------------------------
# Numeric audio features used by Engine A (the trained model). Order is stable
# so coefficients line up with feature names in explain.py.
NUMERIC_FEATURES = [
    "danceability",
    "energy",
    "valence",
    "acousticness",
    "instrumentalness",
    "tempo",
    "loudness",
    "speechiness",
    "liveness",
]
CATEGORICAL_FEATURES = ["track_genre"]  # one-hot encoded in taste_model.py
TEXT_COLS = ["track_id", "track_name", "artists", "album_name", "track_genre"]
EXTRA_COLS = ["popularity", "duration_ms"]

MATCH_KEY = "_match_key"

# --- Text normalization ----------------------------------------------------
_PAREN = re.compile(r"[\(\[].*?[\)\]]")   # drop "(feat. X)", "[Remastered]"
_PUNCT = re.compile(r"[^\w\s]")
_WS = re.compile(r"\s+")


def _clean_text(value: object) -> str:
    text = str(value).lower()
    text = _PAREN.sub(" ", text)
    text = _PUNCT.sub(" ", text)
    text = _WS.sub(" ", text).strip()
    return text


def normalize_key(name: object, artist: object) -> str:
    """Collapse a (title, artist) pair into one normalized match string."""
    return f"{_clean_text(name)} {_clean_text(artist)}".strip()


# --- Catalog loading -------------------------------------------------------
def _resolve_path(path: Optional[str], prefer_full: bool) -> str:
    if path is not None:
        return path
    if prefer_full and os.path.exists(FULL_CATALOG):
        return FULL_CATALOG
    if os.path.exists(SAMPLE_CATALOG):
        return SAMPLE_CATALOG
    if os.path.exists(FULL_CATALOG):
        return FULL_CATALOG
    raise FileNotFoundError(
        "No catalog found. Run `python scripts/download_data.py` to fetch the full "
        "dataset, or ensure data/sample_tracks.csv is present."
    )


def load_catalog(path: Optional[str] = None, prefer_full: bool = True) -> pd.DataFrame:
    """
    Load and normalize the track catalog.

    Cleaning steps (documented because they affect training and matching):
      * drop the unnamed pandas index column if present,
      * require track_name + artists + every NUMERIC_FEATURE to be present,
      * de-duplicate songs by normalized (title, artist), keeping the most popular
        row -- the raw dataset repeats a song once per genre, which would otherwise
        over-weight multi-genre tracks and create multiple fuzzy-match hits.
    """
    resolved = _resolve_path(path, prefer_full)
    df = pd.read_csv(resolved)

    # Drop the leftover CSV index column ("Unnamed: 0") if present.
    df = df.loc[:, ~df.columns.str.match(r"Unnamed")]

    required = ["track_name", "artists"] + NUMERIC_FEATURES
    df = df.dropna(subset=[c for c in required if c in df.columns])

    for col in NUMERIC_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=[c for c in NUMERIC_FEATURES if c in df.columns])

    df[MATCH_KEY] = [
        normalize_key(n, a) for n, a in zip(df["track_name"], df["artists"])
    ]

    # De-duplicate to unique songs, preferring the most popular labeling.
    if "popularity" in df.columns:
        df = df.sort_values("popularity", ascending=False)
    df = df.drop_duplicates(subset=[MATCH_KEY], keep="first")

    df = df.reset_index(drop=True)
    return df


# --- Fuzzy matching --------------------------------------------------------
def build_match_index(catalog: pd.DataFrame) -> Dict[int, str]:
    """Build a {row_index: match_key} mapping that rapidfuzz can search over."""
    return dict(zip(catalog.index.tolist(), catalog[MATCH_KEY].tolist()))


def fuzzy_match_one(
    name: object,
    artist: object,
    catalog: pd.DataFrame,
    index: Dict[int, str],
    threshold: int = 85,
) -> Optional[pd.Series]:
    """
    Return the best catalog row for (name, artist) at or above `threshold`
    (rapidfuzz token_sort_ratio, 0-100), or None if nothing matches.
    """
    query = normalize_key(name, artist)
    if not query:
        return None
    result = process.extractOne(
        query, index, scorer=fuzz.token_sort_ratio, score_cutoff=threshold
    )
    if result is None:
        return None
    _matched_str, _score, row_index = result
    return catalog.loc[row_index]
