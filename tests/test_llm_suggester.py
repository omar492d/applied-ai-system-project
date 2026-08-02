"""Tests for Engine B's testable parts: the grounding guardrail (no API needed)
and the graceful no-key fallback."""
import pandas as pd

import data_loader as dl
import llm_suggester as llm


def make_catalog() -> pd.DataFrame:
    rows = [
        dict(track_id="a", track_name="Bohemian Rhapsody", artists="Queen",
             album_name="Opera", track_genre="rock"),
        dict(track_id="b", track_name="Levitating", artists="Dua Lipa",
             album_name="Future Nostalgia", track_genre="pop"),
    ]
    for r in rows:
        for f in dl.NUMERIC_FEATURES:
            r[f] = 0.5
    df = pd.DataFrame(rows)
    df[dl.MATCH_KEY] = [dl.normalize_key(n, a) for n, a in zip(df["track_name"], df["artists"])]
    return df


def test_ground_keeps_real_drops_hallucinated():
    catalog = make_catalog()
    raw = [
        {"title": "Bohemian Rhapsody", "artist": "Queen", "reason": "classic rock anthem"},
        {"title": "Levitating", "artist": "Dua Lipa", "reason": "danceable pop"},
        {"title": "Imaginary Song That Does Not Exist", "artist": "Fake Band", "reason": "made up"},
    ]
    result = llm.ground_suggestions(raw, catalog, threshold=85)

    kept_titles = {s["track_name"] for s in result["suggestions"]}
    assert kept_titles == {"Bohemian Rhapsody", "Levitating"}
    assert result["raw_count"] == 3
    assert result["kept_count"] == 2
    assert len(result["dropped"]) == 1
    assert result["dropped"][0]["title"].startswith("Imaginary")
    assert "3" in result["drop_report"] and "removed" in result["drop_report"]
    # survivors carry real features + engine_b provenance
    for s in result["suggestions"]:
        assert s["source"] == "engine_b"
        assert s["features"]
        assert s["why"]


def test_ground_dedupes_same_catalog_song():
    catalog = make_catalog()
    raw = [
        {"title": "Levitating", "artist": "Dua Lipa", "reason": "a"},
        {"title": "LEVITATING", "artist": "dua lipa", "reason": "b"},
    ]
    result = llm.ground_suggestions(raw, catalog)
    assert result["kept_count"] == 1


def test_disabled_without_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert llm.is_enabled() is False

    catalog = make_catalog()
    playlist = pd.DataFrame({"title": ["Levitating"], "artist": ["Dua Lipa"]})
    result = llm.suggest(playlist, catalog)
    assert result["disabled"] is True
    assert result["suggestions"] == []
    assert "GEMINI_API_KEY" in result["error"]
