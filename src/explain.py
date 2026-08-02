"""
Natural-language "why" strings for both engines.

Engine A (taste_model.py) turns logistic-regression coefficients and per-song
feature contributions into plain English here. Engine B (llm_suggester.py) already
gets a reason from the LLM, so this module just lightly formats it. Keeping all the
phrasing in one place makes the two engines read consistently in the UI.
"""
from __future__ import annotations

from typing import List, Tuple

# For each numeric audio feature: how to describe an above-average vs below-average
# value in words a non-technical reader understands.
FEATURE_PHRASES = {
    "energy": ("high-energy", "low-energy"),
    "danceability": ("danceable", "less danceable"),
    "valence": ("upbeat", "moody"),
    "acousticness": ("acoustic", "non-acoustic"),
    "instrumentalness": ("instrumental", "vocal-forward"),
    "tempo": ("fast-tempo", "slow-tempo"),
    "loudness": ("loud", "quiet"),
    "speechiness": ("spoken-word / rap-leaning", "melodic"),
    "liveness": ("live-sounding", "studio-produced"),
}


def _phrase(feature: str, positive: bool) -> str:
    high, low = FEATURE_PHRASES.get(feature, (f"high {feature}", f"low {feature}"))
    return high if positive else low


def taste_summary(importance: List[Tuple[str, float]], top_n: int = 3) -> str:
    """
    Turn signed model coefficients into a one-line taste description.

    `importance` is [(feature, coef), ...]; a positive coef means "more of this
    feature makes the listener more likely to like the song".
    """
    ranked = sorted(importance, key=lambda fc: abs(fc[1]), reverse=True)[:top_n]
    if not ranked:
        return "Not enough signal to summarize your taste yet."
    parts = [_phrase(feat, coef >= 0) for feat, coef in ranked]
    return "You lean " + ", ".join(parts) + "."


def song_reason(contributions: List[Tuple[str, float, float]], top_n: int = 3) -> str:
    """
    Explain why one song scored well.

    `contributions` is [(feature, zscore, contribution), ...] where contribution =
    zscore * coef. We surface the features that pushed hardest toward "like" and
    describe each by whether the song sits above or below average on it.
    """
    positive = [c for c in contributions if c[2] > 0]
    positive.sort(key=lambda c: c[2], reverse=True)
    chosen = positive[:top_n]
    if not chosen:
        # Nothing pushed positively; fall back to the strongest signals overall.
        chosen = sorted(contributions, key=lambda c: abs(c[2]), reverse=True)[:top_n]
    phrases = [_phrase(feat, z >= 0) for feat, z, _contrib in chosen]
    return "Matches your taste for " + ", ".join(phrases) + "."


def llm_reason(reason: str) -> str:
    """Lightly clean an LLM-provided reason string."""
    reason = (reason or "").strip()
    if not reason:
        return "Suggested by Gemini based on your playlist."
    return reason[0].upper() + reason[1:]
