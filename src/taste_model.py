"""
Engine A -- the TRAINED model.

Positive-unlabeled (PU) learning with negative sampling:
  * positives  = the songs in the user's playlist (label 1)
  * negatives  = a random sample of other catalog songs (label 0)

Because we have no true "dislikes", the negatives are only *assumed* dislikes --
this is documented as a caveat (see model_card.md). On small playlists the model
will overfit; that is expected and is why we keep the rule baseline and Engine B
for comparison.

Pipeline:  ColumnTransformer(StandardScaler on numeric audio features,
                             OneHotEncoder on track_genre)
           -> LogisticRegression(L2, C=1.0)

The differentiator is EXPLAINABILITY: because the model is linear over standardized
features, we can read the sign/magnitude of each coefficient to describe the
listener's taste, and multiply coef x standardized-value to say why any one song
scored the way it did.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import data_loader as dl
import explain

DEFAULT_NEG_RATIO = 2.5
DEFAULT_C = 1.0
DEFAULT_RANDOM_STATE = 42


def _make_reco(row: pd.Series, score: Optional[float], why: str, source: str) -> Dict:
    """Build the unified recommendation shape shared by both engines."""
    return {
        "track_id": row.get("track_id"),
        "track_name": row["track_name"],
        "artists": row["artists"],
        "track_genre": row.get("track_genre"),
        "score": None if score is None else float(score),
        "why": why,
        "source": source,
        "features": {f: float(row[f]) for f in dl.NUMERIC_FEATURES if f in row},
    }


class TasteModel:
    def __init__(
        self,
        neg_ratio: float = DEFAULT_NEG_RATIO,
        C: float = DEFAULT_C,
        random_state: int = DEFAULT_RANDOM_STATE,
    ):
        self.neg_ratio = neg_ratio
        self.C = C
        self.random_state = random_state

        self.pre: Optional[ColumnTransformer] = None
        self.clf: Optional[LogisticRegression] = None
        self.feature_names_: List[str] = []
        self.coef_: Optional[np.ndarray] = None
        self.n_pos_: int = 0
        self.n_neg_: int = 0

    # --- training ----------------------------------------------------------
    def _build_pre(self) -> ColumnTransformer:
        return ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), dl.NUMERIC_FEATURES),
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    dl.CATEGORICAL_FEATURES,
                ),
            ]
        )

    def fit(self, catalog: pd.DataFrame, positive_ids) -> "TasteModel":
        positive_ids = set(positive_ids)
        pos = catalog[catalog["track_id"].isin(positive_ids)]
        if len(pos) == 0:
            raise ValueError("No positive songs found in the catalog to train on.")

        pool = catalog[~catalog["track_id"].isin(positive_ids)]
        n_neg = min(len(pool), int(round(len(pos) * self.neg_ratio)))
        neg = pool.sample(n_neg, random_state=self.random_state)

        train = pd.concat([pos, neg])
        y = np.array([1] * len(pos) + [0] * len(neg))

        self.pre = self._build_pre()
        X = self.pre.fit_transform(train)
        # L2 is the default penalty; naming it explicitly is deprecated in sklearn 1.8+.
        self.clf = LogisticRegression(
            C=self.C, max_iter=1000, class_weight="balanced"
        )
        self.clf.fit(X, y)

        self.feature_names_ = list(self.pre.get_feature_names_out())
        self.coef_ = self.clf.coef_[0]
        self.n_pos_, self.n_neg_ = len(pos), len(neg)
        return self

    def _check_fitted(self) -> None:
        if self.clf is None or self.pre is None:
            raise RuntimeError("TasteModel is not fitted yet -- call fit() first.")

    # --- prediction --------------------------------------------------------
    def predict_proba(self, catalog: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        X = self.pre.transform(catalog)
        return self.clf.predict_proba(X)[:, 1]

    def recommend(
        self, catalog: pd.DataFrame, k: int = 10, exclude_ids=None
    ) -> List[Dict]:
        self._check_fitted()
        exclude_ids = set(exclude_ids or [])
        proba = self.predict_proba(catalog)
        ranked = catalog.assign(_p=proba)
        if exclude_ids:
            ranked = ranked[~ranked["track_id"].isin(exclude_ids)]
        ranked = ranked.sort_values("_p", ascending=False).head(k)
        return [
            _make_reco(row, row["_p"], self.explain_song(row), "engine_a")
            for _, row in ranked.iterrows()
        ]

    # --- explainability ----------------------------------------------------
    def feature_importance(self) -> List[Tuple[str, float]]:
        """Signed coefficients for the numeric audio features, |coef|-sorted."""
        self._check_fitted()
        out = []
        for name, coef in zip(self.feature_names_, self.coef_):
            if name.startswith("num__"):
                out.append((name[len("num__"):], float(coef)))
        out.sort(key=lambda fc: abs(fc[1]), reverse=True)
        return out

    def taste_summary(self) -> str:
        return explain.taste_summary(self.feature_importance())

    def explain_song(self, row: pd.Series) -> str:
        """Per-song 'why' from coef x standardized-feature contributions."""
        self._check_fitted()
        x = self.pre.transform(row.to_frame().T)[0]
        contributions: List[Tuple[str, float, float]] = []
        for name, z, coef in zip(self.feature_names_, x, self.coef_):
            if name.startswith("num__"):
                contributions.append((name[len("num__"):], float(z), float(z * coef)))
        return explain.song_reason(contributions)

    # --- evaluation --------------------------------------------------------
    def holdout_eval(
        self,
        catalog: pd.DataFrame,
        positive_ids,
        holdout_frac: float = 0.3,
        k: int = 10,
    ) -> Dict:
        """
        Hold out part of the playlist, train on the rest, and measure whether the
        held-out liked songs rank highly. Returns ROC-AUC (vs sampled negatives)
        and precision@k over the ranked catalog.
        """
        positive_ids = list(dict.fromkeys(positive_ids))  # de-dup, keep order
        pos_rows = catalog[catalog["track_id"].isin(positive_ids)]
        if len(pos_rows) < 4:
            return {"error": "Need at least 4 matched playlist songs to evaluate."}

        rng = np.random.RandomState(self.random_state)
        ids = pos_rows["track_id"].to_numpy()
        rng.shuffle(ids)
        n_hold = max(1, int(round(len(ids) * holdout_frac)))
        holdout_ids, train_ids = set(ids[:n_hold]), set(ids[n_hold:])

        model = TasteModel(self.neg_ratio, self.C, self.random_state).fit(
            catalog, train_ids
        )

        # Rank everything the model didn't train its positives on.
        candidates = catalog[~catalog["track_id"].isin(train_ids)].copy()
        candidates["_p"] = model.predict_proba(candidates)
        candidates["_is_holdout"] = candidates["track_id"].isin(holdout_ids).astype(int)

        # precision@k: fraction of the top-k that are held-out liked songs.
        topk = candidates.sort_values("_p", ascending=False).head(k)
        precision_at_k = float(topk["_is_holdout"].mean())

        # ROC-AUC: holdout positives vs a random negative sample of equal-ish size.
        neg_pool = candidates[candidates["_is_holdout"] == 0]
        n_neg = min(len(neg_pool), max(len(holdout_ids) * 5, 20))
        neg = neg_pool.sample(n_neg, random_state=self.random_state)
        hold = candidates[candidates["_is_holdout"] == 1]
        y_true = np.concatenate([np.ones(len(hold)), np.zeros(len(neg))])
        y_score = np.concatenate([hold["_p"].to_numpy(), neg["_p"].to_numpy()])
        roc_auc = float(roc_auc_score(y_true, y_score))

        return {
            "roc_auc": roc_auc,
            "precision_at_k": precision_at_k,
            "k": k,
            "n_holdout": int(len(holdout_ids)),
            "n_train_pos": int(len(train_ids)),
        }


# --- optional cosine baseline (NOT the main model) -------------------------
def cosine_baseline(
    catalog: pd.DataFrame, positive_ids, k: int = 10, exclude_ids=None
) -> List[Dict]:
    """
    Simple 'taste vector' baseline: average the playlist's standardized audio
    features into one vector and rank catalog songs by cosine similarity. Kept only
    as a point of comparison for Engine A's trained model.
    """
    exclude_ids = set(exclude_ids or [])
    feats = dl.NUMERIC_FEATURES
    scaler = StandardScaler()
    X = scaler.fit_transform(catalog[feats])

    pos_mask = catalog["track_id"].isin(set(positive_ids)).to_numpy()
    if not pos_mask.any():
        raise ValueError("No positive songs found in the catalog.")
    taste = X[pos_mask].mean(axis=0)

    denom = (np.linalg.norm(X, axis=1) * np.linalg.norm(taste)) + 1e-9
    sims = (X @ taste) / denom

    ranked = catalog.assign(_sim=sims)
    if exclude_ids:
        ranked = ranked[~ranked["track_id"].isin(exclude_ids)]
    ranked = ranked.sort_values("_sim", ascending=False).head(k)
    return [
        _make_reco(row, row["_sim"], "Similar audio profile to your playlist.", "cosine")
        for _, row in ranked.iterrows()
    ]
