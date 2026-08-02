"""
Engine B -- the LLM suggester (Google Gemini), DIRECT suggestion (not RAG).

We condition Gemini on the playlist (titles + artists) plus an optional
natural-language steer, and let it suggest songs from its OWN knowledge -- shared
scene, producer, era, cultural context -- things the audio-feature model (Engine A)
can never see. We deliberately do NOT retrieve candidates first; that would reuse
recommender logic and make Engine B depend on Engine A, wrecking the comparison.

Two reliability pieces:
  * STRUCTURED OUTPUT -- Gemini is forced to return strict JSON [{title,artist,reason}].
  * GROUNDING GUARDRAIL -- every suggestion is fuzzy-matched against the real catalog;
    songs that don't exist are DROPPED and the drop count is REPORTED. Survivors get
    real audio features attached.

The app runs WITHOUT a key: if GEMINI_API_KEY is missing (or the SDK isn't
installed), Engine B disables itself gracefully and the app still works on Engine A.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional

import pandas as pd

import data_loader as dl
import explain

try:  # keep .env support optional
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # noqa: BLE001
    pass

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
DEFAULT_K = 10
DEFAULT_THRESHOLD = 85


# --- availability ----------------------------------------------------------
def api_key() -> Optional[str]:
    return os.getenv("GEMINI_API_KEY") or None


def is_enabled() -> bool:
    """True only if we have both a key and the google-genai SDK."""
    if not api_key():
        return False
    try:
        import google.genai  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


# --- grounding guardrail (pure, unit-tested) -------------------------------
def ground_suggestions(
    raw: List[Dict], catalog: pd.DataFrame, threshold: int = DEFAULT_THRESHOLD
) -> Dict:
    """
    Verify raw LLM suggestions against the catalog.

    `raw` is [{title, artist, reason}, ...]. Returns the survivors as unified
    recommendation dicts (with real audio features attached), the dropped ones,
    and a report string. This is the trust story and is testable without any API.
    """
    index = dl.build_match_index(catalog)
    kept: List[Dict] = []
    dropped: List[Dict] = []
    seen_ids = set()

    for item in raw:
        title = str(item.get("title", "")).strip()
        artist = str(item.get("artist", "")).strip()
        reason = item.get("reason", "")
        row = dl.fuzzy_match_one(title, artist, catalog, index, threshold)
        if row is None:
            dropped.append({"title": title, "artist": artist})
            continue
        if row["track_id"] in seen_ids:
            continue  # LLM suggested a duplicate that maps to the same catalog song
        seen_ids.add(row["track_id"])
        kept.append(
            {
                "track_id": row["track_id"],
                "track_name": row["track_name"],
                "artists": row["artists"],
                "track_genre": row.get("track_genre"),
                "score": None,  # the LLM gives no probability
                "why": explain.llm_reason(reason),
                "source": "engine_b",
                "features": {f: float(row[f]) for f in dl.NUMERIC_FEATURES if f in row},
                "suggested_as": {"title": title, "artist": artist},
            }
        )

    raw_count = len(raw)
    report = f"Gemini suggested {raw_count}, {len(dropped)} not in catalog -> removed ({len(kept)} kept)"
    return {
        "suggestions": kept,
        "raw_count": raw_count,
        "kept_count": len(kept),
        "dropped": dropped,
        "drop_report": report,
    }


# --- prompt ----------------------------------------------------------------
def _build_prompt(playlist: pd.DataFrame, steer: str, k: int, grounded: bool) -> str:
    lines = [
        f"- {r['title']} by {r['artist']}" if str(r.get("artist", "")).strip()
        else f"- {r['title']}"
        for _, r in playlist.iterrows()
    ]
    steer_clause = f"\nUser's extra guidance: {steer.strip()}\n" if steer and steer.strip() else ""
    grounded_clause = (
        "- Only suggest real, well-known songs that exist on major streaming services.\n"
        if grounded else ""
    )
    return (
        "You are a music expert. Given the playlist below, suggest "
        f"{k} OTHER songs the listener would likely enjoy. Draw on your own musical "
        "knowledge -- shared artists, scene, era, producers, mood, cultural context -- "
        "not just audio similarity.\n\n"
        "Playlist:\n" + "\n".join(lines) + "\n" + steer_clause + "\n"
        "Rules:\n"
        "- Do NOT repeat songs already in the playlist.\n"
        f"{grounded_clause}"
        f"- Return exactly {k} songs.\n"
        "- For each song give: title, artist, and a one-sentence reason."
    )


# --- main entry point ------------------------------------------------------
def suggest(
    playlist: pd.DataFrame,
    catalog: pd.DataFrame,
    steer: str = "",
    k: int = DEFAULT_K,
    mode: str = "grounded",
    model: Optional[str] = None,
    threshold: int = DEFAULT_THRESHOLD,
) -> Dict:
    """
    Ask Gemini for songs, then verify them against the catalog.

    `mode` controls only the PROMPT ("grounded" nudges toward real songs; "free"
    doesn't) so the eval can compare hallucination/drop rates. The grounding
    guardrail runs in BOTH modes.

    Returns a dict with: disabled, error, suggestions, raw_count, kept_count,
    dropped, drop_report, mode.
    """
    base = {
        "disabled": False,
        "error": None,
        "suggestions": [],
        "raw_count": 0,
        "kept_count": 0,
        "dropped": [],
        "drop_report": "",
        "mode": mode,
    }

    if not is_enabled():
        base.update(disabled=True, error="GEMINI_API_KEY not set (Engine B disabled).")
        return base

    try:
        from google import genai
        from google.genai import types
        from pydantic import BaseModel

        class Suggestion(BaseModel):
            title: str
            artist: str
            reason: str

        client = genai.Client(api_key=api_key())
        prompt = _build_prompt(playlist, steer, k, grounded=(mode == "grounded"))
        response = client.models.generate_content(
            model=model or DEFAULT_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=list[Suggestion],
                temperature=0.7,
            ),
        )
        parsed = response.parsed or []
        raw = [{"title": s.title, "artist": s.artist, "reason": s.reason} for s in parsed]
    except Exception as exc:  # noqa: BLE001 - never crash the app on an API hiccup
        base.update(disabled=True, error=f"Gemini call failed: {exc}")
        return base

    grounded = ground_suggestions(raw, catalog, threshold)
    base.update(grounded)
    return base
