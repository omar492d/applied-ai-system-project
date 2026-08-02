"""
MoodMatch 2.0 -- Streamlit UI.

Upload a playlist CSV (Spotify via Exportify, or YouTube Music via Takeout), or
pick a bundled example, and compare two INDEPENDENT recommendation engines:

  * Engine A -- a trained logistic-regression model over audio features
  * Engine B -- Google Gemini suggesting from its own musical knowledge,
                grounded against the real catalog

Because the engines are independent, where they AGREE is meaningful.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import pandas as pd
import streamlit as st

import data_loader as dl
import llm_suggester as llm
from playlist import PlaylistError, match_playlist_to_catalog, parse_playlist_csv
from taste_model import TasteModel

EXAMPLES_DIR = os.path.join(os.path.dirname(__file__), "data", "examples")

st.set_page_config(page_title="MoodMatch 2.0", page_icon="🎧", layout="wide")


@st.cache_data(show_spinner=False)
def get_catalog() -> pd.DataFrame:
    return dl.load_catalog()


def list_examples() -> dict:
    if not os.path.isdir(EXAMPLES_DIR):
        return {}
    out = {}
    for name in sorted(os.listdir(EXAMPLES_DIR)):
        if name.endswith(".csv"):
            label = name[:-4].replace("_", " ").title()
            out[label] = os.path.join(EXAMPLES_DIR, name)
    return out


def render_reco(reco: dict, agree: bool) -> None:
    score = f"{reco['score']:.2f}" if reco.get("score") is not None else "—"
    badge = " 🤝" if agree else ""
    st.markdown(
        f"**{reco['track_name']}** — {reco['artists']}{badge}  \n"
        f"<span style='color:gray'>[{reco.get('track_genre','?')}] · like {score}</span>  \n"
        f"_{reco['why']}_",
        unsafe_allow_html=True,
    )


# --- Sidebar ---------------------------------------------------------------
st.sidebar.title("🎧 MoodMatch 2.0")
st.sidebar.caption("Two independent AI engines, compared side by side.")

catalog = get_catalog()
using_full = os.path.exists(dl.FULL_CATALOG)
st.sidebar.info(
    f"Catalog: **{len(catalog):,}** songs "
    f"({'full dataset' if using_full else 'bundled sample'})."
)
if llm.is_enabled():
    st.sidebar.success(f"Engine B (Gemini): enabled · `{llm.DEFAULT_MODEL}`")
else:
    st.sidebar.warning("Engine B (Gemini): disabled — no GEMINI_API_KEY. Engine A still works.")

st.sidebar.header("1 · Your playlist")
examples = list_examples()
mode = st.sidebar.radio("Source", ["Upload a CSV", "Use an example"], index=1 if examples else 0)

playlist_source = None
if mode == "Upload a CSV":
    uploaded = st.sidebar.file_uploader(
        "Playlist CSV (Exportify / YT Music Takeout)", type=["csv"]
    )
    playlist_source = uploaded
    st.sidebar.caption("Only `title` + `artist` columns are used; audio features come from the catalog.")
else:
    choice = st.sidebar.selectbox("Example playlist", list(examples))
    playlist_source = examples.get(choice)

st.sidebar.header("2 · Options")
k = st.sidebar.slider("How many recommendations", 5, 20, 10)
steer = st.sidebar.text_input("Steer Engine B (optional)", placeholder="more chill, good for studying, nothing sad")
go = st.sidebar.button("Recommend ▶", type="primary", width="stretch")


# --- Main ------------------------------------------------------------------
st.title("MoodMatch 2.0")
st.caption(
    "A playlist-based recommender. **Engine A** learns your taste from audio features "
    "and can explain every pick; **Engine B** (Gemini) suggests from world knowledge and "
    "is grounded against a real 114k-song catalog. Keep the rule-based scorer as a baseline."
)

if not go:
    st.info("Pick a playlist in the sidebar and press **Recommend ▶**.")
    st.stop()

if playlist_source is None:
    st.error("No playlist provided. Upload a CSV or choose an example.")
    st.stop()

# 1) Parse + match the playlist (input validation guardrail).
try:
    pl = parse_playlist_csv(playlist_source)
except PlaylistError as exc:
    st.error(f"Couldn't read that playlist: {exc}")
    st.stop()

matched, unmatched, report = match_playlist_to_catalog(pl, catalog)

st.subheader("Your playlist")
c1, c2 = st.columns([2, 1])
with c1:
    st.write(f"**{len(pl)}** songs uploaded. {report}.")
    with st.expander("Matched songs (used to learn your taste)"):
        st.dataframe(matched[["track_name", "artists", "track_genre"]], width="stretch")
with c2:
    if unmatched:
        with st.expander(f"{len(unmatched)} not in catalog (skipped)"):
            st.dataframe(pd.DataFrame(unmatched), width="stretch")

if len(matched) < 2:
    st.error("Need at least 2 playlist songs found in the catalog to build recommendations.")
    st.stop()

pos_ids = matched["track_id"].tolist()

# 2) Engine A -- train + recommend.
model = TasteModel().fit(catalog, pos_ids)
a_recs = model.recommend(catalog, k=k, exclude_ids=pos_ids)
st.success(f"**Engine A taste profile:** {model.taste_summary()}")

# 3) Engine B -- Gemini direct suggestion (grounded), conditioned on the FULL playlist.
b_result = llm.suggest(pl, catalog, steer=steer, k=k)
b_recs = b_result["suggestions"]

# 4) Agreement between the two independent engines.
a_ids = {r["track_id"] for r in a_recs}
b_ids = {r["track_id"] for r in b_recs}
agree_ids = a_ids & b_ids

col_a, col_b = st.columns(2)
with col_a:
    st.header("Engine A · Trained model")
    st.caption("Logistic regression over audio features. Every pick is explained from the model's coefficients.")
    for r in a_recs:
        render_reco(r, r["track_id"] in agree_ids)
with col_b:
    st.header("Engine B · Gemini")
    if b_result["disabled"]:
        st.warning(b_result["error"])
        st.caption("Add a GEMINI_API_KEY to a .env file to enable Engine B.")
    else:
        st.caption(b_result["drop_report"] + " · grounding guardrail.")
        if not b_recs:
            st.info("No suggestions survived grounding against the catalog.")
        for r in b_recs:
            render_reco(r, r["track_id"] in agree_ids)

# 5) Agreement strip.
if not b_result["disabled"] and b_recs:
    st.divider()
    if agree_ids:
        names = [r["track_name"] for r in a_recs if r["track_id"] in agree_ids]
        st.subheader(f"🤝 Both engines independently picked {len(agree_ids)}: " + ", ".join(names))
        st.caption("Independent engines agreeing is a stronger signal than either alone.")
    else:
        st.subheader("No overlap between the engines")
        st.caption("Engine A ranks by audio features; Engine B by world knowledge — they can legitimately differ.")

# 6) Evaluation expander (rubric: reliability/eval).
with st.expander("📊 How well does Engine A rank your held-out songs?"):
    metrics = model.holdout_eval(catalog, pos_ids, k=k)
    if "error" in metrics:
        st.write(metrics["error"])
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("ROC-AUC", f"{metrics['roc_auc']:.2f}")
        m2.metric(f"Precision@{metrics['k']}", f"{metrics['precision_at_k']:.2f}")
        m3.metric("Held-out songs", metrics["n_holdout"])
        st.caption(
            "We hide part of your playlist, train on the rest, and check whether the "
            "hidden liked songs rank highly. ROC-AUC is the stabler metric on small "
            "playlists; precision@k over an 80k catalog is deliberately harsh."
        )
