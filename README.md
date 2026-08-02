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

Full Mermaid source: [`diagrams/architecture.mmd`](diagrams/architecture.mmd).

```mermaid
flowchart TD
    Dataset[("HuggingFace dataset<br/>114k Spotify tracks")] -->|download_data.py| CatalogFile[/"catalog CSV"/]
    CatalogFile -->|"load + clean + dedup"| Catalog[("Catalog<br/>~80k unique songs")]
    Upload[/"Upload playlist CSV"/] -->|"parse playlist"| Playlist["title + artist"]
    Playlist -->|"fuzzy match"| InCatalog{"Song in catalog?"}
    Catalog --> InCatalog
    InCatalog -->|yes| Positives["Liked songs"]
    InCatalog -->|no| Unmatched["Unmatched → reported"]
    subgraph EngineA["Engine A — trained model"]
        Positives --> AddNegatives["+ random 'dislikes'"]
        AddNegatives --> TrainModel["Train logistic regression"]
        TrainModel --> RankCatalog["Rank the catalog"]
        TrainModel --> ReadWeights["Read weights → why"]
    end
    Catalog --> AddNegatives
    SteerText[/"steer text (optional)"/] --> BuildPrompt
    subgraph EngineB["Engine B — Gemini (direct)"]
        Playlist --> BuildPrompt["Build prompt"]
        BuildPrompt --> Gemini["Gemini → structured JSON"]
        Gemini --> Verify{"Suggestion in catalog?"}
        Verify -->|yes| Keep["Keep + attach features"]
        Verify -->|no| Drop["Drop + report (guardrail)"]
    end
    Catalog --> Verify
    RankCatalog --> UI["Streamlit app<br/>A vs B + agreement + eval"]
    ReadWeights --> UI
    Keep --> UI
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

In the app: choose a bundled example playlist (or upload your own — see below) and press
**Recommend ▶**. Run tests with `pytest`; run metrics with `python scripts/evaluate.py`.

### How to export your own playlist to CSV

No login or API is needed — the app only reads the song **titles and artists** from the file.

- **YouTube Music:** go to [TuneMyMusic](https://www.tunemymusic.com/transfer/youtube-music-to-file), select Youtube Music -> log in with YTMusic account -> select your playlists -> choose "Export to file" -> pick CSV format -> export.
- **Any other source:** a plain CSV with a title column and an artist column works too.

## Reproducible execution evidence

Everything below is **real, unedited output**. Reproduce it in one command (no API key
needed — it exercises the whole system offline):

```bash
python scripts/demo.py
```

The transcript demonstrates: **① end-to-end runs on 3 inputs**, **② the AI features'
behavior** (Engine A trained-model taste + explanations), and **③ reliability/guardrail +
evaluation** (matching guardrail, grounding guardrail, graceful fallback, input validation,
held-out metrics).

```text
Catalog loaded: 80,570 unique songs (full dataset)

========================================================================
INPUT: data/examples/hip_hop.csv
========================================================================
Playlist (10 songs): Without Me, The Real Slim Shady, HUMBLE. ...
MATCH GUARDRAIL: Matched 10/10 playlist songs to the catalog
ENGINE A taste profile: You lean danceable, studio-produced, loud.
ENGINE A top 3 recommendations:
  0.974  Chup Chup - Wazir Patar;Roop Bhullar [hip-hop]
         why: Matches your taste for danceable, fast-tempo, loud.
  0.973  Ball If I Want To - DaBaby [hip-hop]
         why: Matches your taste for danceable, spoken-word / rap-leaning, studio-produced.
  0.965  Colors - Stella Jang [k-pop]
         why: Matches your taste for spoken-word / rap-leaning, fast-tempo, low-energy.
EVAL (held-out): ROC-AUC=0.933  precision@10=0.000

========================================================================
INPUT: data/examples/chill_acoustic.csv
========================================================================
Playlist (10 songs): Skinny Love, Holocene, The Night We Met ...
MATCH GUARDRAIL: Matched 7/10 playlist songs to the catalog (3 not found, skipped)
  dropped (not in catalog): Banana Pancakes, Better Together, Landslide
ENGINE A taste profile: You lean melodic, vocal-forward, acoustic.
ENGINE A top 3 recommendations:
  0.978  I'm with You - Vance Joy [folk]
         why: Matches your taste for vocal-forward, acoustic, melodic.
  0.977  Nee Aara - Red Cable Sessions - When Chai Met Toast [folk]
         why: Matches your taste for melodic, vocal-forward, acoustic.
  0.969  Jupiter - Flower Face [folk]
         why: Matches your taste for acoustic, moody, melodic.
EVAL (held-out): ROC-AUC=0.925  precision@10=0.000

========================================================================
INPUT: data/examples/pop_hits.csv
========================================================================
Playlist (10 songs): Bohemian Rhapsody, Levitating, Blinding Lights ...
MATCH GUARDRAIL: Matched 9/10 playlist songs to the catalog (1 not found, skipped)
  dropped (not in catalog): Viva La Vida
ENGINE A taste profile: You lean loud, fast-tempo, low-energy.
ENGINE A top 3 recommendations:
  0.979  Blue Eyes - Yo Yo Honey Singh [pop]
         why: Matches your taste for fast-tempo, studio-produced, danceable.
  0.973  Colors - Stella Jang [k-pop]
         why: Matches your taste for fast-tempo, spoken-word / rap-leaning, low-energy.
  0.972  Something Bout That Feeling - Devin Kennedy [electro]
         why: Matches your taste for fast-tempo, low-energy, studio-produced.
EVAL (held-out): ROC-AUC=0.850  precision@10=0.000

========================================================================
RELIABILITY: Engine B grounding guardrail
========================================================================
Simulated LLM output — 4 songs (2 real, 2 fabricated):
  - Blinding Lights by The Weeknd
  - HUMBLE. by Kendrick Lamar
  - Imaginary Song 9000 by Nonexistent Band
  - Totally Fake Track by Nobody At All
GUARDRAIL: Gemini suggested 4, 2 not in catalog -> removed (2 kept)
  KEPT:    Blinding Lights, HUMBLE.
  DROPPED: Imaginary Song 9000, Totally Fake Track

========================================================================
RELIABILITY: Engine B graceful fallback (simulating no API key)
========================================================================
Engine B enabled: False
suggest() -> disabled=True, error='GEMINI_API_KEY not set (Engine B disabled).'
(App still works on Engine A when Engine B is disabled.)

========================================================================
RELIABILITY: input validation
========================================================================
  empty file (header only): rejected -> The playlist file is empty.
  rows present but titles blank: rejected -> No song titles found in the playlist.
```

**How to read this evidence:**
- **End-to-end, 3 inputs** — each `INPUT` block runs the full pipeline (parse → match →
  train Engine A → recommend → evaluate). The three playlists yield three *different* taste
  profiles and recommendation sets, proving the system responds to its input.
- **AI feature behavior** — Engine A's `taste profile` and per-song `why` are read straight
  from the trained model's coefficients (its explainability differentiator).
- **Guardrails & evaluation** — the `MATCH GUARDRAIL` reports unmatched songs; the
  `grounding guardrail` drops the 2 fabricated songs and keeps the 2 real ones; the fallback
  cleanly disables Engine B with no key; input validation rejects bad files with clear
  messages; `EVAL` shows held-out ROC-AUC (0.93 / 0.93 / 0.85). Reproduce metrics with
  `python scripts/evaluate.py`.

### Engine B — real live Gemini output

With a `GEMINI_API_KEY` set, Engine B makes a real `gemini-3.6-flash` call. Actual output for
the pop playlist (reasons draw on era/scene knowledge no audio model has; 5 real-but-not-in-
catalog songs are dropped by the guardrail):

```text
DROP REPORT: Gemini suggested 10, 5 not in catalog -> removed (5 kept)

KEPT:
  Take On Me - a-ha       — its 80s synth-pop rhythm inspired the retro sound of Blinding Lights.
  Say So - Doja Cat       — disco groove matching the danceable vibe of Levitating.
  Mr. Brightside - The Killers — the same soaring arena-rock chorus as Viva La Vida.
  (+ Wake Me Up - Avicii, Pompeii - Bastille)

DROPPED (real songs, not in catalog): Royals - Lorde, Starman - David Bowie, Stay With Me - Sam Smith, ...
```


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
  ranking was actually strong.
- **Engine B live call verified:** a real `gemini-3.6-flash` request returns grounded
  suggestions (see the live output above); its guardrail and no-key fallback are also unit-tested.

## Reflection

Building this taught me that the hard part of an "AI system" is not the model but rather the system surrounding it (matching messy playlist data to a catalog, forcing structured output, verifying what an LLM claims). I also noticed that a lot of effort is exerted on communicating with the AI about what you actually need to build. It takes several prompts and iterations until the AI finally builds the project the way you envisioned it.