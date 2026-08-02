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

---

## 7. Evaluation

Engine A is evaluated by holding out ~30% of each playlist, training on the rest, and measuring
whether the held-out liked songs rank highly (ROC-AUC, averaged over 5 seeds): ~0.99 (hip-hop)
and ~0.89 (acoustic) on coherent playlists, but only ~0.57 with high variance on the eclectic
pop one — a single run can look fine (0.85) or near-chance, and that instability is itself the
finding. Precision@k reads near-zero only because a few held-out songs hide in an 80k catalog;
ROC-AUC is the reliable metric. Engine B is evaluated by its grounding drop rate (real songs not
in the catalog are removed and reported); a "grounded" prompt lowered drops only modestly (e.g.
hip-hop 80% → 60%), confirming the guardrail — not prompt-nudging — is what makes it trustworthy.
Reproduce both with `python scripts/evaluate.py`.

---

## 8. Future work

- Calibrate Engine A probabilities and merge near-duplicate catalog tracks to avoid degenerate
  picks. Let users specify **dislikes**, not just likes.
- Improve matching with artist normalization / multi-artist handling to drop fewer real songs.
- Run and report the Engine B free-vs-grounded experiment with a key; add an optional blended
  ranking once both engines are trusted.
- Try a richer (non-linear) Engine A while preserving an explanation layer.

---

## 9. Responsible AI reflection

### What are the limitations or biases in the system?

The main ones (full list in §6): Engine A uses positive-unlabeled learning, so it has **no true
negatives** and overfits small playlists; being **audio-only**, it fails on eclectic playlists
(held-out ROC-AUC ~0.57). Both engines inherit the **catalog's bias** — the Spotify dataset
over-represents mainstream, Western, and popular music, so under-represented scenes, languages,
and eras are less recommendable regardless of the user's actual taste.

### Could this AI be misused, and how would I prevent it?

- **Presenting fabricated songs as real.** An LLM can invent tracks. Prevented by the
  **grounding guardrail**: every Gemini suggestion is verified against the catalog and dropped
  if it can't be found, with the drop count shown — no unverifiable song reaches the user.
- **Privacy.** Engine B sends your playlist's song titles/artists to Google's API. This is
  **opt-in** (it needs your own key), and Engine A runs **entirely locally**, so the app can be
  used with no external calls at all. No accounts, secrets, or personal data are collected.
- **Filter bubbles.** Any recommender can narrow taste. Mitigated by showing **two independent
  engines** and a plain-language *why* for every pick, keeping choices transparent rather than
  black-box.

### What surprised me while testing reliability?

The most surprising thing was that **high confidence did not mean the recommendation was good**.
When I gave Engine A a very narrow playlist, it confidently recommended near-identical "white
noise / sleep" tracks — technically a perfect match to the audio pattern, but useless to a
listener. It taught me that a model can be sure and wrong at the same time, and that you have to
judge the actual output, not just trust the model's confidence score.

### How did I collaborate with AI (one helpful, one flawed suggestion)?

I used an AI assistant as a pair programmer for design, implementation, and debugging, and
verified its output against real data. **Helpful:** it proposed the *source-agnostic playlist
design* — reduce every export to `title + artist` and recover audio features by matching to the
Hugging Face dataset — which made training work regardless of playlist source and let one match function
double as the guardrail.
**Flawed:** it first wrote a ~40-line downloader to retrieve the tracks dataset when a one-line `pd.read_csv("hf://...")` sufficed. It over-engineers and can cite stale
APIs — it knows if code *runs*, not whether a recommendation is *good*, so every claim needed checking.
