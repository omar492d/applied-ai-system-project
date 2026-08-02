# Evaluation — MoodMatch 2.0

Reproduce everything with:

```bash
python scripts/evaluate.py
```

## (A) Engine A — ranking quality

Hold out ~30% of a playlist, train on the rest, and check whether the held-out liked
songs rank highly. **ROC-AUC** (0.5 = chance, 1.0 = perfect) is the main metric.
Averaged over 5 seeds, full 80,570-song catalog.

| Playlist | ROC-AUC | Precision@10 |
|---|---|---|
| `hip_hop.csv` (coherent) | **0.99 ± 0.01** | 0.04 |
| `chill_acoustic.csv` (coherent) | **0.89 ± 0.07** | 0.00 |
| `pop_hits.csv` (eclectic) | **0.57 ± 0.15** | 0.00 |

**Takeaways:**
- Engine A works well on **audio-coherent** playlists (0.99, 0.89) — it really learned
  the taste.
- It falls to near-chance on the **eclectic** pop playlist (Queen + Adele + EDM-pop have
  no common audio profile). That's the honest limit of an audio-only model — and exactly
  where Engine B's world knowledge should help.
- Precision@10 ≈ 0 because it's a harsh metric (2–3 held-out songs in 80k). ROC-AUC is
  the informative one.

## (B) Engine B — hallucination / grounding

Engine B suggests songs from the LLM's knowledge, so some may not exist in the catalog.
The **grounding guardrail** fuzzy-matches every suggestion and drops unverifiable ones.
We compare two prompts — `free` (no realness hint) vs `grounded` (nudge toward real
songs) — by their **drop rate** = dropped / suggested.

> ⚠️ Requires `GEMINI_API_KEY`. Not yet run (no key). Add a key to `.env` and rerun
> `scripts/evaluate.py` to fill this in.

| Playlist | free drop rate | grounded drop rate |
|---|---|---|
| all examples | _tbd_ | _tbd_ |

Either way, the guardrail's guarantee holds: every song shown to the user was verified to
exist in the catalog, and the drop count is reported in the UI
(*"Gemini suggested 10, 2 not in catalog → removed"*).

## Other reliability pieces

- **Input validation** (`playlist.py`) — bad/empty/zero-match playlists fail with clear
  messages, not crashes.
- **Multi-engine agreement** (`app.py`) — songs both independent engines pick are flagged 🤝.
- **19 unit tests** (`pytest`) covering matching, the model, the guardrail, and the
  no-key fallback.
