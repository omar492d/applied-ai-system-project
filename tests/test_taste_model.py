"""Tests for Engine A (the trained taste model).

Uses a small synthetic catalog with three genres that have deliberately distinct
audio profiles, so a model trained on one genre's songs should rank that genre's
other songs highly. Fast and deterministic -- no CSV or network needed.
"""
import numpy as np
import pandas as pd
import pytest

import data_loader as dl
from taste_model import TasteModel, cosine_baseline

GENRE_PROFILE = {"rock": 0.85, "ambient": 0.2, "pop": 0.6}
GENRE_TEMPO = {"rock": 150.0, "ambient": 70.0, "pop": 110.0}


def make_catalog(n: int = 90, seed: int = 0) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    genres = list(GENRE_PROFILE)
    rows = []
    for i in range(n):
        g = genres[i % len(genres)]
        base = GENRE_PROFILE[g]
        feats = {f: float(np.clip(rng.normal(base, 0.08), 0, 1)) for f in dl.NUMERIC_FEATURES}
        feats["tempo"] = float(rng.normal(GENRE_TEMPO[g], 8))
        feats["loudness"] = float(rng.normal(-6, 2))
        rows.append(
            {
                "track_id": f"t{i}",
                "track_name": f"Song {i}",
                "artists": f"Artist {i}",
                "album_name": "Album",
                "track_genre": g,
                **feats,
            }
        )
    return pd.DataFrame(rows)


def rock_ids(catalog: pd.DataFrame):
    return catalog[catalog["track_genre"] == "rock"]["track_id"].tolist()


def test_fit_requires_positives():
    catalog = make_catalog()
    with pytest.raises(ValueError):
        TasteModel().fit(catalog, positive_ids=[])


def test_recommend_scores_excludes_and_ranks():
    catalog = make_catalog()
    pos = rock_ids(catalog)[:8]
    model = TasteModel().fit(catalog, pos)

    recs = model.recommend(catalog, k=10, exclude_ids=pos)
    assert 0 < len(recs) <= 10
    # playlist songs are excluded
    assert all(r["track_name"] not in {f"Song {i}" for i in range(8)} for r in recs)
    # probabilities are valid and sorted high -> low
    scores = [r["score"] for r in recs]
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert scores == sorted(scores, reverse=True)
    # every rec carries a non-empty explanation and its audio features
    assert all(r["why"] and r["features"] for r in recs)


def test_learns_genre_preference():
    catalog = make_catalog()
    model = TasteModel().fit(catalog, rock_ids(catalog)[:10])
    recs = model.recommend(catalog, k=10, exclude_ids=rock_ids(catalog)[:10])
    rock_fraction = np.mean([r["track_genre"] == "rock" for r in recs])
    assert rock_fraction >= 0.6  # clearly biased toward the trained-on genre


def test_feature_importance_covers_all_numeric():
    catalog = make_catalog()
    model = TasteModel().fit(catalog, rock_ids(catalog)[:8])
    imp = model.feature_importance()
    assert {f for f, _ in imp} == set(dl.NUMERIC_FEATURES)
    assert model.taste_summary().startswith("You lean")


def test_holdout_eval_beats_random():
    catalog = make_catalog(n=120)
    pos = rock_ids(catalog)  # ~40 positives, enough to hold out
    metrics = TasteModel().fit(catalog, pos).holdout_eval(catalog, pos, k=10)
    assert "error" not in metrics
    assert 0.0 <= metrics["precision_at_k"] <= 1.0
    assert metrics["roc_auc"] > 0.6  # separable genres -> better than chance


def test_cosine_baseline_runs():
    catalog = make_catalog()
    pos = rock_ids(catalog)[:8]
    recs = cosine_baseline(catalog, pos, k=5, exclude_ids=pos)
    assert len(recs) == 5
    assert all(r["source"] == "cosine" for r in recs)
