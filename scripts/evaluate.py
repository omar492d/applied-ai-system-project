"""
Evaluation harness for MoodMatch 2.0.

Two experiments:

  (A) Engine A ranking quality -- hold out part of each example playlist, train on
      the rest, and measure whether the held-out liked songs rank highly
      (precision@k + ROC-AUC via the negative-sampling split). Averaged over several
      random seeds for stability. Runs with no API key.

  (B) Engine B hallucination / grounding -- ask Gemini for suggestions in "free" mode
      vs "grounded" mode and compare how many suggestions are NOT in the catalog
      (the drop rate the grounding guardrail catches). Requires GEMINI_API_KEY;
      skipped gracefully otherwise.

Usage:
    python scripts/evaluate.py
"""
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import numpy as np

import data_loader as dl
import llm_suggester as llm
from playlist import match_playlist_to_catalog, parse_playlist_csv
from taste_model import TasteModel

EXAMPLES = sorted(glob.glob(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "examples", "*.csv")))
SEEDS = [1, 2, 3, 4, 5]
K = 10


def engine_a_eval(catalog) -> None:
    print("=" * 70)
    print("(A) ENGINE A -- held-out ranking quality (mean over 5 seeds)")
    print("=" * 70)
    for path in EXAMPLES:
        name = os.path.basename(path)
        pl = parse_playlist_csv(path)
        matched, _unmatched, report = match_playlist_to_catalog(pl, catalog)
        pos = matched["track_id"].tolist()

        aucs, precs = [], []
        for seed in SEEDS:
            m = TasteModel(random_state=seed).fit(catalog, pos)
            metrics = m.holdout_eval(catalog, pos, k=K)
            if "error" in metrics:
                print(f"\n{name}: {metrics['error']}")
                break
            aucs.append(metrics["roc_auc"])
            precs.append(metrics["precision_at_k"])
        else:
            print(f"\n{name}  ({report})")
            print(f"    ROC-AUC       : {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")
            print(f"    Precision@{K}  : {np.mean(precs):.3f} ± {np.std(precs):.3f}")


def engine_b_eval(catalog) -> None:
    print("\n" + "=" * 70)
    print("(B) ENGINE B -- free vs grounded hallucination / drop rate")
    print("=" * 70)
    if not llm.is_enabled():
        print("\nSkipped: GEMINI_API_KEY not set (Engine B disabled).")
        return
    for path in EXAMPLES:
        name = os.path.basename(path)
        pl = parse_playlist_csv(path)
        for mode in ("free", "grounded"):
            res = llm.suggest(pl, catalog, k=K, mode=mode)
            if res["disabled"]:
                print(f"\n{name} [{mode}]: {res['error']}")
                continue
            raw, dropped = res["raw_count"], len(res["dropped"])
            rate = dropped / raw if raw else 0.0
            print(f"\n{name} [{mode:8s}]: {res['drop_report']}  (drop rate {rate:.0%})")


def main() -> None:
    catalog = dl.load_catalog()
    src = "full dataset" if os.path.exists(dl.FULL_CATALOG) else "bundled sample"
    print(f"Catalog: {len(catalog):,} songs ({src})\n")
    engine_a_eval(catalog)
    engine_b_eval(catalog)


if __name__ == "__main__":
    main()
