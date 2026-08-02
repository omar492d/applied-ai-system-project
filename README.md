# 🎧 MoodMatch 2.0 — Playlist-Based Music Recommender

## Summary

**MoodMatch 2.0** turns a playlist into recommendations using **two independent AI engines
you can compare side by side**: a **trained model** that learns your taste from a song's
audio features, and **Google Gemini**, which suggests songs from world knowledge with every
pick verified against a real 114k-song catalog. Comparing an audio-driven model against a
knowledge-driven LLM — and seeing where they *agree* — is more trustworthy and more
interesting than any single black-box recommender. It runs as a Streamlit web app.

## Original project (Modules 1–3)

This extends **MoodMatch 1.0**, a transparent **rule-based Music Recommender Simulation**.
Its goal was to recommend songs from an 18-song CSV catalog by scoring each song against a
user profile with hand-written rules (**+2** genre match, **+1** mood, up to **+1.5** energy
closeness, **+0.5** acoustic) and printing the top-k with a text explanation. It was fully
transparent but limited: a tiny catalog, exact-string genre matching, only 4 of 9 features
used, and brittle energy math. The rule scorer is kept in [`src/recommender.py`](src/recommender.py)
as a baseline.

## What's new in 2.0

- **Engine A — trained model** ([`src/taste_model.py`](src/taste_model.py)): logistic
  regression over 9 audio features + one-hot genre, trained per playlist. Fully
  explainable — coefficients become "you lean high-energy, low-acoustic" and a per-song *why*.
- **Engine B — Gemini** ([`src/llm_suggester.py`](src/llm_suggester.py)): suggests songs
  directly from the model's own knowledge (scene, era, producers) with a **grounding
  guardrail** that drops any suggestion not in the catalog and reports the count.
- **Streamlit UI** ([`app.py`](app.py)) with a live hold-out evaluation and a 🤝 marker where
  both engines agree.

## Architecture overview

Full Mermaid source: [`architecture.mmd`](architecture.mmd).

```mermaid
flowchart TD
    HF[("HuggingFace<br/>spotify-tracks (114k)")] -->|download_data.py| CSV[/"catalog CSV"/]
    CSV -->|"load_catalog()<br/>normalize + dedup"| CAT[("Catalog<br/>~80k songs")]
    UP[/"Upload playlist CSV"/] -->|"parse_playlist_csv()"| PL["title, artist"]
    PL -->|"match (rapidfuzz)"| MATCH{"in catalog?"}
    CAT --> MATCH
    MATCH -->|yes| POS["Positives"]
    MATCH -->|no| DROPU["Unmatched → reported"]
    subgraph EA["Engine A — trained model"]
        POS --> NEG["+ negative sampling"]
        NEG --> FIT["Scaler + OneHot<br/>LogisticRegression"]
        FIT --> RANKA["rank top-k"]
        FIT --> COEF["coef_ → why"]
    end
    CAT --> NEG
    STEER[/"steer (optional)"/] --> PROMPT
    subgraph EB["Engine B — Gemini (direct)"]
        PL --> PROMPT["prompt = playlist + steer"]
        PROMPT --> GEM["Gemini Flash<br/>strict JSON"]
        GEM --> GROUND{"in catalog?"}
        GROUND -->|yes| KEEP["keep + features"]
        GROUND -->|no| DROPG["drop + report"]
    end
    CAT --> GROUND
    RANKA --> UI["Streamlit UI<br/>A | B + agreement + eval"]
    COEF --> UI
    KEEP --> UI
```

**How to read it:** the 114k dataset is loaded once into an ~80k unique-song **catalog** that
serves *both* engines. An uploaded playlist is reduced to `title + artist` and fuzzy-matched
to the catalog — matched rows become Engine A's training "likes"; unmatched songs are
reported and skipped. **Engine A** adds negative samples, fits a logistic regression, and
ranks the whole catalog. **Engine B** sends the playlist (+ optional steer text) to Gemini,
which returns strict JSON that is then verified against the same catalog. Both feed the UI.

## Setup instructions

```bash
# 1. Virtual environment
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) download the full 114k catalog. The app already works on the
#    bundled ~1,900-song sample without this step.
python scripts/download_data.py

# 4. (Optional) enable Engine B. The app runs fine WITHOUT a key — Engine B disables itself.
cp .env.example .env                 # paste your key into GEMINI_API_KEY

# 5. Run the app
streamlit run app.py
```

In the app: choose a bundled example playlist (or upload a CSV from Spotify via
[Exportify](https://exportify.net) or YouTube Music via Google Takeout) and press
**Recommend ▶**. Run tests with `pytest`; run metrics with `python scripts/evaluate.py`.

## Sample interactions

All outputs below are real. Engine A needs no API key.

**Input 1 — a coherent hip-hop playlist** (`data/examples/hip_hop.csv`):
```
Matched 10/10 playlist songs to the catalog
Taste profile: You lean danceable, studio-produced, loud.
  0.974  Chup Chup - Wazir Patar;Roop Bhullar [hip-hop]   (danceable, fast-tempo, loud)
  0.973  Ball If I Want To - DaBaby [hip-hop]             (danceable, rap-leaning, studio-produced)
  0.963  Grrrls - Lizzo [hip-hop]                         (danceable, studio-produced)
```

**Input 2 — a chill acoustic playlist** (`data/examples/chill_acoustic.csv`) produces a
completely different taste and picks:
```
Matched 7/10 playlist songs to the catalog (3 not found, skipped)
Taste profile: You lean acoustic, vocal-forward, low-energy.
  0.998  Clean White Noise - White Noise Sleep Sounds     (quiet, acoustic, low-energy)
  0.996  Idomeneo, re di Creta - Mozart [classical]       (quiet, low-energy, acoustic)
```

**Input 3 — a malformed upload** (guardrail): uploading a CSV with no title column, an empty
file, or a playlist where nothing matches the catalog returns a clear message
(*"No song titles found in the playlist."* / *"Need at least 2 playlist songs found in the
catalog…"*) instead of crashing.

**Engine B** (with a key) returns picks like *"Bohemian Rhapsody — Queen · a classic rock
anthem in the same era as your playlist"*, and reports drops:
*"Gemini suggested 10, 2 not in catalog → removed."*

## Design decisions & trade-offs

- **Two *independent* engines, not a blend.** Engine B is deliberately **not RAG** — it does
  not retrieve candidates, because that would reuse Engine A's logic and make the two
  correlated. Keeping them independent is what makes their agreement meaningful. Trade-off:
  Engine B can suggest songs outside the catalog (handled by the guardrail).
- **Playlist → catalog features, not export features.** Playlist exports are unreliable and
  don't carry audio features (Spotify deprecated them for new apps in 2024). So we keep only
  `title + artist` and recover features by matching to the catalog. This makes training
  **source-agnostic** (Spotify, YouTube, hand-typed all work) and reuses one fuzzy-match for
  both engines. Trade-off: songs not in the catalog are dropped.
- **Logistic regression over a neural net.** A linear model is **explainable** — its
  coefficients *are* the taste summary. That explainability is Engine A's whole point;
  marginal accuracy from a black box isn't worth losing it.
- **Positive-unlabeled learning.** We only have "likes" (the playlist), so negatives are
  *sampled* and only assumed dislikes. Trade-off: small playlists overfit — documented in
  [`model_card.md`](model_card.md).
- **Bundled sample + optional full download.** The repo ships a small catalog so it works
  immediately; the 20MB full dataset is fetched on demand and gitignored.

## Testing summary

- **19 pytest tests** cover playlist parsing (Exportify/Takeout/fallbacks), fuzzy matching,
  Engine A (training, ranking, explanations, holdout eval), the grounding guardrail, and the
  no-key fallback. All pass. The Streamlit app is additionally driven end-to-end headlessly
  via `AppTest`.
- **What worked:** fuzzy matching recovered 5/5 mangled real songs; Engine A cleanly learned
  distinct tastes per playlist (validated by ROC-AUC 0.99 on coherent playlists).
- **What didn't, and what I learned:** on an *eclectic* pop playlist (Queen + Adele + EDM-pop)
  Engine A's held-out ROC-AUC fell to ~0.57 — an audio-only model can't rank songs that share
  no audio profile. I also learned metric choice matters: precision@k looked like total
  failure (≈0) purely because it's saturated by an 80k catalog, while ROC-AUC showed the
  ranking was actually strong. See [`EVALUATION.md`](EVALUATION.md).
- **Not yet tested:** the live Gemini round-trip (no key available at build time); its
  non-API logic is fully unit-tested.

## Reflection

Building this taught me that the hard part of an "AI system" is rarely the model — it's the
plumbing and the guardrails around it (matching messy playlist data to a catalog, forcing
structured output, verifying what an LLM claims). My graded responsible-AI reflection — how I
collaborated with AI, one helpful and one flawed AI suggestion, and the system's limitations —
is in **[`model_card.md`](model_card.md)**.

## Project structure

```
app.py                     Streamlit UI
architecture.mmd           Mermaid architecture diagram
scripts/download_data.py   fetch 114k dataset + build bundled sample
scripts/evaluate.py        evaluation harness
src/data_loader.py         load/normalize catalog + fuzzy-match helpers
src/playlist.py            parse uploaded playlist + match to catalog
src/taste_model.py         Engine A (logistic regression + explainability)
src/llm_suggester.py       Engine B (Gemini + grounding guardrail)
src/explain.py             natural-language "why" strings
src/recommender.py, main.py  legacy rule-based baseline (kept)
data/sample_tracks.csv     bundled ~1,900-song catalog
data/examples/             example playlists
tests/                     19 pytest tests
```
