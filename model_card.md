# 🎧 Model Card: MoodMatch 2.0

## 1. Model name

**MoodMatch 2.0** — a playlist-based music recommender with two independent engines
(a trained model and an LLM), extending the rule-based **MoodMatch 1.0**.

---

## 2. Intended use

MoodMatch 2.0 takes a user's playlist (uploaded as a CSV) and recommends songs they'd likely
enjoy, showing two independent perspectives — an audio-feature model and an LLM — side by side
with a short reason for each pick. It's built for **classroom exploration and portfolio
demonstration**, not production: the catalog is a fixed public dataset, there are no user
accounts, and it assumes the user can export a playlist to CSV.

---

## 3. How the model works

There are two engines plus the original rule baseline.

- **Engine A (trained model).** It treats the songs in your playlist as "likes" and a random
  sample of other songs as "dislikes," then trains a simple linear classifier (logistic
  regression) on nine audio qualities — energy, danceability, acousticness, tempo, and so on —
  plus the genre. Because the model is linear, its learned weights *are* the explanation: it
  can say "you lean high-energy, loud, danceable" and why each recommended song fits.
- **Engine B (Gemini LLM).** It reads your playlist (song titles and artists) plus an optional
  instruction like "more chill," and suggests songs from its own musical knowledge — shared
  scene, era, or producers that audio features can't capture. Every suggestion is then checked
  against the real catalog; anything it can't verify is dropped and the count is reported.
- **Rule baseline (1.0).** The original hand-written scorer is kept for comparison.

The two engines are deliberately kept **independent** (Engine B is not given Engine A's
candidates), so when they recommend the same song, that agreement actually means something.

---

## 4. Data

The catalog is the HuggingFace `maharshipandya/spotify-tracks-dataset`: **114,000 tracks**
across 114 genres with real audio features. After removing duplicate songs (the raw set repeats
a song once per genre), it becomes ~80,570 unique songs. The same catalog serves as **both**
Engine A's training features and Engine B's verification list. A ~1,900-song genre-stratified
sample is bundled so the app runs without downloading anything. Playlists carry no audio
features of their own — those are recovered by matching to the catalog.

---

## 5. Strengths

- Learns a **distinct, coherent taste per playlist** (validated: ROC-AUC 0.99 on a coherent
  hip-hop playlist, 0.89 on an acoustic one).
- Every Engine A pick is **explainable** from the model's own coefficients.
- The **grounding guardrail** means no fabricated song ever reaches the user, and the drop
  count is shown — a concrete trust signal.
- **Degrades gracefully**: works with no API key (Engine A only) and with the small bundled
  catalog.

---

## 6. Limitations and bias

- **No true negatives (positive-unlabeled learning).** "Dislikes" are only *sampled*, not real.
  On small playlists the model overfits; probabilities are relative, not calibrated.
- **Audio-only Engine A fails on eclectic playlists.** A mixed pop playlist (Queen + Adele +
  EDM-pop) shares no audio signature, and held-out ROC-AUC fell to ~0.57 (near chance). The
  model can only learn a taste that *has* a consistent audio profile.
- **Degenerate matches at the extremes.** A very low-energy/high-acoustic playlist made the top
  picks collapse onto near-identical "white noise / sleep" tracks — technically correct, not
  useful. Near-duplicate catalog entries aren't merged.
- **Matching drops real songs.** Fuzzy matching skips songs not in the catalog, and misses
  near-identical ones (e.g. "Uptown Funk" credited as *Mark Ronson;Bruno Mars* falls below
  threshold when the export lists only one artist).
- **Dataset bias.** The catalog reflects Spotify's coverage and popularity skew; some scenes,
  languages, and eras are better represented than others, which shapes what can be recommended.
- **Engine B depends on an external, paid API** and can still hallucinate — the guardrail
  catches unverifiable songs but can't add audio features for real songs missing from the catalog.

---

## 7. Evaluation

Engine A is evaluated by holding out ~30% of each playlist, training on the rest, and measuring
whether the held-out liked songs rank highly (ROC-AUC and precision@k, averaged over 5 seeds).
Engine B is evaluated by comparing its "free" vs "grounded" prompt drop rates (needs an API key).
Full methodology and numbers are in [`EVALUATION.md`](EVALUATION.md). Key finding: ROC-AUC is the
reliable metric here — precision@k reads near-zero simply because a few held-out songs are hiding
in an 80k catalog, not because ranking failed.

---

## 8. Future work

- Calibrate Engine A probabilities and merge near-duplicate catalog tracks to avoid degenerate
  picks. Let users specify **dislikes**, not just likes.
- Improve matching with artist normalization / multi-artist handling to drop fewer real songs.
- Run and report the Engine B free-vs-grounded experiment with a key; add an optional blended
  ranking once both engines are trusted.
- Try a richer (non-linear) Engine A while preserving an explanation layer.

---

## 9. AI collaboration & responsible-AI reflection

I built this with an AI assistant as a pair programmer — for **design** (structuring the two
engines and data flow), **implementation** (writing modules and tests), and **debugging**
(interpreting errors and evaluation results). I verified every suggestion against real data
rather than trusting it.

**One genuinely helpful suggestion.** The AI proposed the *source-agnostic playlist design*:
instead of trusting a playlist export's columns, reduce every playlist to `title + artist` and
recover audio features by fuzzy-matching to the catalog. This made training work identically
regardless of where a playlist came from and let the same match function double as Engine B's
grounding guardrail — one mechanism, two jobs. It also caught a subtle bug where pandas 3.0
silently dropped the genre column from a grouped sample.

**One flawed suggestion.** The AI first wrote a ~40-line data downloader with `huggingface_hub`
plus a `urllib` fallback when a **single line**, `pd.read_csv("hf://...")`, did the job — and it
initially specified the **deprecated** `google-generativeai` SDK and a deprecated
`penalty="l2"` argument. It over-engineered and cited stale APIs. The lesson: AI is strong at
overall structure but tends to add unnecessary complexity and can be out of date, so I checked
current docs and simplified.

**Limitations of relying on AI here.** The AI could produce confident, plausible code and
explanations that were still wrong or needlessly complex; it couldn't tell whether a
recommendation was *good*, only whether the code ran. The evaluation numbers and the honest
limitations above came from testing, not from the model's own confidence.

---

## 10. Personal reflection

The biggest thing I learned is that an "AI system" is mostly the parts *around* the model:
matching messy real-world playlist data to a catalog, forcing an LLM into structured output,
and verifying its claims. Watching two independent engines sometimes agree and sometimes
diverge — and seeing the audio model fail on an eclectic playlist exactly where the
knowledge-based LLM should help — made the value of comparing approaches concrete, rather than
trusting one black box.
