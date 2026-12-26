import json
import os
import pathlib

import pandas as pd
import streamlit as st

from utils.wyscout import fix_name

st.set_page_config(page_title="Statistical scouting")

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Statistical scouting")

st.markdown(
    """
    [Watch the video](https://youtu.be/MKHj2aZp8ms?si=-zrHD1c0z844V4YA)

    Anyone who has watched football on TV recognises the usual player stats: goals, assists, minutes played, pass completion. In isolation, these tell us almost nothing about a player's skill — they scream context, but come with none attached. This page works through the two problems that need solving before a raw count becomes a useful scouting number: **context** (what should even be measured) and **comparison** (measured against whom).
    """
)

DATA_DIR = os.path.join(str(pathlib.Path(__file__).resolve().parent.parent), "data", "Wyscout")


st.markdown("---")
st.header("1. Why raw counts mislead")
st.markdown(
    """
    Paolo Maldini put the problem best: *"If I have to make a tackle then I have already made a mistake."* A well-positioned defender prevents the pass being made at all, or is already covering the space before it arrives — the tackle is what's left over once positioning has already failed. Count tackles as a measure of defensive quality, and the ranking rewards defenders who are repeatedly out of position, not the ones who never need to intervene.

    Pass completion has the same trap in reverse. A high percentage can mean genuine ball retention under pressure — or it can mean a central defender rolling the ball sideways to his centre-back partner all match, never attempting anything that could actually lose possession. A widely cited Transfermarkt study of Europe's top five leagues found Paris Saint-Germain's Thiago Silva and Presnel Kimpembe posting the highest pass completion rates in the game, at 95.5% and 95.0%. Checked against this course's own 2017/18 Ligue 1 data:
    """
)


@st.cache_data(show_spinner="Loading Ligue 1 2017/18 pass data (first load only, then cached)...")
def load_ligue1_pass_completion():
    events_path = os.path.join(DATA_DIR, "events_France.json")
    players_path = os.path.join(DATA_DIR, "players.json")
    if not (os.path.exists(events_path) and os.path.exists(players_path)):
        return None

    with open(events_path, encoding="utf-8") as f:
        events = pd.DataFrame(json.load(f))
    with open(players_path, encoding="utf-8") as f:
        name_map = {p["wyId"]: fix_name(p["shortName"]) for p in json.load(f)}

    passes = events.loc[events["eventName"] == "Pass"].copy()
    passes["accurate"] = passes["tags"].apply(lambda ts: any(t.get("id") == 1801 for t in ts))
    agg = passes.groupby("playerId").agg(n=("accurate", "count"), accuracy=("accurate", "mean")).reset_index()
    agg = agg.loc[agg["n"] >= 300]
    agg["player"] = agg["playerId"].map(name_map)
    return agg.sort_values("accuracy", ascending=False)


ligue1_pass = load_ligue1_pass_completion()

if ligue1_pass is None:
    st.info("This section needs `data/Wyscout/events_France.json` and `players.json`.")
else:
    top5 = ligue1_pass.head(5)[["player", "n", "accuracy"]].copy()
    top5["accuracy"] = (top5["accuracy"] * 100).round(1)
    top5.columns = ["Player", "Passes attempted", "Accuracy %"]
    st.dataframe(top5, width="stretch", hide_index=True)
    silva_rank = int(ligue1_pass.reset_index(drop=True).index[ligue1_pass["player"].str.contains("Thiago Silva", na=False)][0]) + 1
    kimpembe_rank = int(ligue1_pass.reset_index(drop=True).index[ligue1_pass["player"].str.contains("Kimpembe", na=False)][0]) + 1
    league_median = ligue1_pass["accuracy"].median() * 100
    st.markdown(
        f"""
        Thiago Silva and Kimpembe rank **#{silva_rank}** and **#{kimpembe_rank}** in the whole division — almost identical to the published figures — against a league median of **{league_median:.0f}%**. The number is real. What it measures is a possession-dominant team's centre-backs circulating the ball in space with no pressure on them, not an unusual passing *ability* relative to their peers.
        """
    )

st.markdown("---")
st.header("2. Comparison: percentile rankings")
st.markdown(
    """
    Fixing context (measuring the right thing) is only half the problem — the number also needs a comparison group. "38 key passes" means nothing on its own; "38 key passes, more than 75% of players in the same position and league" does. The mechanics: sort every player by the raw score, then convert rank into a percentile. Ties share the average of the ranks they'd otherwise occupy:
    """
)

toy_scores = pd.DataFrame(
    {"Name": ["David", "Andrew", "George", "Henry", "Jack", "John", "Charles", "William"], "Score": [31, 45, 38, 41, 37, 38, 42, 43]}
)
toy_scores["Rank"] = toy_scores["Score"].rank(ascending=False, method="average")
n_players = len(toy_scores)
toy_scores["Percentile"] = (100 * (n_players - toy_scores["Rank"] + 1) / n_players).round(2)
toy_sorted = toy_scores.sort_values("Score", ascending=False)[["Name", "Rank", "Percentile"]].reset_index(drop=True)
st.dataframe(toy_sorted, width="stretch", hide_index=True)
st.caption("George and John are tied on 38 — both take rank 5.5 (the average of ranks 5 and 6) and the same percentile.")

st.markdown("---")
st.header("3. From percentiles to a radar")
st.markdown(
    """
    Put the two fixes together — sensible, context-aware metrics, compared against the right peer group — and the natural visual is a radar: one axis per metric, each scaled to the player's percentile among others in the same position and league. Radars also have a real distortion problem worth knowing about before trusting one, and a possession-adjustment step that can move a player's percentiles in surprising directions. The full, live build-out — real minutes played from substitution data, a percentile radar for Mohamed Salah's 2017/18 season, possession adjustment, and a radar-vs-bar-chart comparison — has its own page:
    """
)
if st.button("Go to Radar Plots"):
    st.switch_page("pages/03b_Radar_Plots.py")

st.markdown("---")
st.header("Modesty")
st.markdown(
    """
    Two problems remain even after context and comparison are handled properly. One is solvable with better modelling: labels like "smart pass" or "key pass" are useful, but football still doesn't have a general framework for valuing *every* action the way xG values a shot — that's the subject of the next lesson.

    The other can't be solved with data alone: combining analytics with the judgement of scouts and coaches who've actually watched the player. Talking to sports scientist Luke Bornn about how he works with scouting staff, David Sumpter describes an approach worth keeping in mind:

    > *He provides the rest of his organization with statistical summaries, charts, newspaper reports, anything and everything they need. He tries not to use the word 'data' when talking, which tends to be used in a debate about the reliance on data or on human knowledge; instead he sees himself as a provider of information.*
    >
    > *'Maybe, in a way,' Luke told me, 'I don't need to be the one smart person at the Kings. I would much rather be someone who makes everyone else smarter.'*

    A statistic that contradicts what a scout saw with their own eyes isn't automatically right — *"you saw this guy November 22nd and the stats show he had the game of his life"* is a prompt to go back and watch the tape together, not a trump card. The best use of a percentile radar is exactly that: a starting point for a sharper conversation, not a replacement for having one.
    """
)

st.markdown("---")
col1, col2 = st.columns(2)
with col1:
    if st.button("Back to Case study: Interpreting xG"):
        st.switch_page("pages/02t_Case_Study_Interpreting_xG.py")
with col2:
    if st.button("Next: Radar Plots"):
        st.switch_page("pages/03b_Radar_Plots.py")
