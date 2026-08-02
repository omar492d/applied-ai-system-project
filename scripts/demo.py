"""
End-to-end demonstration of MoodMatch 2.0, printed as a plain-text transcript.

Run:
    python scripts/demo.py                 # prints to stdout
    python scripts/demo.py > logs/demo_output.txt   # save a log

Shows, with no API key required:
  1. Full pipeline on 3 example playlists (parse -> match -> Engine A recs + why -> eval)
  2. Engine B grounding guardrail dropping hallucinated songs
  3. Engine B graceful fallback with no key
  4. Input-validation guardrail rejecting bad playlists
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")  # keep the transcript clean

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import pandas as pd

import data_loader as dl
import llm_suggester as llm
from playlist import PlaylistError, match_playlist_to_catalog, parse_playlist_csv
from taste_model import TasteModel

EXAMPLES = ["hip_hop", "chill_acoustic", "pop_hits"]


def hr(title: str) -> None:
    print("\n" + "=" * 72 + f"\n{title}\n" + "=" * 72)


def main() -> None:
    catalog = dl.load_catalog()
    src = "full dataset" if os.path.exists(dl.FULL_CATALOG) else "bundled sample"
    print(f"Catalog loaded: {len(catalog):,} unique songs ({src})")

    # 1) End-to-end pipeline on 3 example playlists ------------------------
    for name in EXAMPLES:
        path = os.path.join(ROOT, "data", "examples", f"{name}.csv")
        hr(f"INPUT: data/examples/{name}.csv")
        pl = parse_playlist_csv(path)
        print(f"Playlist ({len(pl)} songs): " + ", ".join(pl["title"].head(3)) + " ...")

        matched, unmatched, report = match_playlist_to_catalog(pl, catalog)
        print(f"MATCH GUARDRAIL: {report}")
        if unmatched:
            print("  dropped (not in catalog): " + ", ".join(u["title"] for u in unmatched))

        pos = matched["track_id"].tolist()
        model = TasteModel().fit(catalog, pos)
        print(f"ENGINE A taste profile: {model.taste_summary()}")
        print("ENGINE A top 3 recommendations:")
        for r in model.recommend(catalog, k=3, exclude_ids=pos):
            print(f"  {r['score']:.3f}  {r['track_name']} - {r['artists']} [{r['track_genre']}]")
            print(f"         why: {r['why']}")

        m = model.holdout_eval(catalog, pos, k=10)
        if "error" in m:
            print(f"EVAL: {m['error']}")
        else:
            print(f"EVAL (held-out): ROC-AUC={m['roc_auc']:.3f}  precision@{m['k']}={m['precision_at_k']:.3f}")

    # 2) Engine B grounding guardrail (no key needed) ---------------------
    hr("RELIABILITY: Engine B grounding guardrail")
    llm_returned = [
        {"title": "Blinding Lights", "artist": "The Weeknd", "reason": "synth-pop hit"},
        {"title": "HUMBLE.", "artist": "Kendrick Lamar", "reason": "same-era rap"},
        {"title": "Imaginary Song 9000", "artist": "Nonexistent Band", "reason": "(hallucinated)"},
        {"title": "Totally Fake Track", "artist": "Nobody At All", "reason": "(hallucinated)"},
    ]
    print("Simulated LLM output — 4 songs (2 real, 2 fabricated):")
    for s in llm_returned:
        print(f"  - {s['title']} by {s['artist']}")
    res = llm.ground_suggestions(llm_returned, catalog)
    print(f"GUARDRAIL: {res['drop_report']}")
    print("  KEPT:    " + ", ".join(s["track_name"] for s in res["suggestions"]))
    print("  DROPPED: " + ", ".join(d["title"] for d in res["dropped"]))

    # 3) Engine B graceful fallback with no key ---------------------------
    # Force the no-key path (temporarily hide any key) so this is reproducible
    # whether or not the grader has a GEMINI_API_KEY set.
    hr("RELIABILITY: Engine B graceful fallback (simulating no API key)")
    saved_key = os.environ.pop("GEMINI_API_KEY", None)
    print(f"Engine B enabled: {llm.is_enabled()}")
    demo_pl = pd.DataFrame({"title": ["Levitating"], "artist": ["Dua Lipa"]})
    r = llm.suggest(demo_pl, catalog)
    print(f"suggest() -> disabled={r['disabled']}, error={r['error']!r}")
    print("(App still works on Engine A when Engine B is disabled.)")
    if saved_key is not None:
        os.environ["GEMINI_API_KEY"] = saved_key

    # 4) Input-validation guardrail ---------------------------------------
    hr("RELIABILITY: input validation")
    cases = [
        ("empty file (header only)", "Track Name,Artist Name(s)\n"),
        ("rows present but titles blank", "Track Name,Artist Name(s)\n,\n,\n"),
    ]
    for label, csv in cases:
        try:
            parse_playlist_csv(csv)
            print(f"  {label}: parsed OK (unexpected)")
        except PlaylistError as exc:
            print(f"  {label}: rejected -> {exc}")


if __name__ == "__main__":
    main()
