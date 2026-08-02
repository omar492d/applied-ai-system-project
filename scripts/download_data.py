"""
Download the full 114k-track Spotify dataset from HuggingFace and (re)build the
small committed sample used when the full file isn't present.

Usage:
    python scripts/download_data.py

Outputs:
    data/spotify_tracks.csv   (full ~114k rows, gitignored)
    data/sample_tracks.csv    (genre-stratified ~2k rows, committed)
"""
import os

import pandas as pd

HF_CSV = "hf://datasets/maharshipandya/spotify-tracks-dataset/dataset.csv"

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
FULL_PATH = os.path.join(DATA_DIR, "spotify_tracks.csv")
SAMPLE_PATH = os.path.join(DATA_DIR, "sample_tracks.csv")

SAMPLE_SIZE = 2000
RANDOM_STATE = 42


def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)

    if os.path.exists(FULL_PATH):
        print(f"Using existing {FULL_PATH}")
        df = pd.read_csv(FULL_PATH)
    else:
        print("Loading dataset from HuggingFace ...")
        df = pd.read_csv(HF_CSV)
        df = df.loc[:, ~df.columns.str.match(r"Unnamed")]
        df.to_csv(FULL_PATH, index=False)
        print(f"Saved {FULL_PATH} ({len(df)} rows)")

    # Genre-stratified sample so the app works with no full download. Looping over
    # groups keeps the grouping column (pandas 3.0 drops it from groupby.apply).
    per_genre = max(1, SAMPLE_SIZE // df["track_genre"].nunique())
    parts = [
        g.sample(min(len(g), per_genre), random_state=RANDOM_STATE)
        for _, g in df.groupby("track_genre")
    ]
    sample = pd.concat(parts).reset_index(drop=True)
    sample.to_csv(SAMPLE_PATH, index=False)
    print(f"Saved {SAMPLE_PATH} ({len(sample)} rows across {df['track_genre'].nunique()} genres)")


if __name__ == "__main__":
    main()
