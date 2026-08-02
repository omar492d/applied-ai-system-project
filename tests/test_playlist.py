"""Tests for playlist parsing + catalog matching.

Covers the two real export shapes (Exportify / Takeout-style), the title-only
fallback, input-validation errors, and that fuzzy matching recovers real songs
while dropping ones not in the catalog.
"""
import pandas as pd
import pytest

import data_loader as dl
from playlist import PlaylistError, match_playlist_to_catalog, parse_playlist_csv


def make_catalog() -> pd.DataFrame:
    rows = [
        dict(track_id="a", track_name="Bohemian Rhapsody", artists="Queen",
             album_name="A Night at the Opera", track_genre="rock"),
        dict(track_id="b", track_name="Levitating", artists="Dua Lipa",
             album_name="Future Nostalgia", track_genre="pop"),
        dict(track_id="c", track_name="Clair de Lune", artists="Claude Debussy",
             album_name="Suite Bergamasque", track_genre="classical"),
    ]
    for r in rows:
        for f in dl.NUMERIC_FEATURES:
            r[f] = 0.5
    df = pd.DataFrame(rows)
    df[dl.MATCH_KEY] = [dl.normalize_key(n, a) for n, a in zip(df["track_name"], df["artists"])]
    return df


def test_parse_exportify_columns():
    csv = (
        "Track Name,Artist Name(s),Album Name\n"
        "Bohemian Rhapsody,Queen,A Night at the Opera\n"
        "Levitating,Dua Lipa,Future Nostalgia\n"
    )
    pl = parse_playlist_csv(csv)
    assert list(pl.columns) == ["title", "artist"]
    assert pl.loc[0, "title"] == "Bohemian Rhapsody"
    assert pl.loc[0, "artist"] == "Queen"


def test_album_name_not_used_as_title():
    csv = "Album Name,Track Name,Artist Name(s)\nSome Album,Levitating,Dua Lipa\n"
    pl = parse_playlist_csv(csv)
    assert pl.loc[0, "title"] == "Levitating"  # not "Some Album"


def test_parse_takeout_style_columns():
    csv = "Song Title,Artist\nClair de Lune,Claude Debussy\n"
    pl = parse_playlist_csv(csv)
    assert pl.loc[0, "title"] == "Clair de Lune"
    assert pl.loc[0, "artist"] == "Claude Debussy"


def test_title_only_dash_fallback():
    csv = "song\nBohemian Rhapsody - Queen\nLevitating - Dua Lipa\n"
    pl = parse_playlist_csv(csv)
    assert pl.loc[0, "title"] == "Bohemian Rhapsody"
    assert pl.loc[0, "artist"] == "Queen"


def test_parse_accepts_bytes():
    csv = b"Track Name,Artist Name(s)\nLevitating,Dua Lipa\n"
    pl = parse_playlist_csv(csv)
    assert pl.loc[0, "title"] == "Levitating"


def test_empty_file_raises():
    with pytest.raises(PlaylistError):
        parse_playlist_csv("Track Name,Artist Name(s)\n")


def test_match_reports_hits_and_drops():
    catalog = make_catalog()
    csv = (
        "Track Name,Artist Name(s)\n"
        "bohemian rhapsody,queen\n"          # case-insensitive match
        "Levitating,Dua Lipa\n"
        "Totally Made Up Song,Nobody At All\n"  # not in catalog -> dropped
    )
    pl = parse_playlist_csv(csv)
    matched, unmatched, report = match_playlist_to_catalog(pl, catalog, threshold=85)

    assert set(matched["track_name"]) == {"Bohemian Rhapsody", "Levitating"}
    assert len(unmatched) == 1
    assert unmatched[0]["title"] == "Totally Made Up Song"
    assert "2/3" in report


def test_match_dedupes_same_song():
    catalog = make_catalog()
    csv = "Track Name,Artist Name(s)\nLevitating,Dua Lipa\nLEVITATING,Dua Lipa\n"
    pl = parse_playlist_csv(csv)
    matched, _unmatched, _report = match_playlist_to_catalog(pl, catalog)
    assert len(matched) == 1  # both rows collapse to one catalog positive
