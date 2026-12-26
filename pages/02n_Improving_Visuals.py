import json
import os
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from utils.wyscout import fix_name

st.set_page_config(page_title="Improving your visuals")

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

st.title("Improving your visuals")

st.markdown(
    """
    So far this course has focused on getting the basics right: opening data, computing the right numbers, drawing a correct pitch. There's a lot more to learn about visualisation, and specifically about how to actually *communicate* with graphics rather than just display them.

    A few people worth following on this:

    - **Peter McKeever** — [petermckeever.com](https://petermckeever.com/), [talk](https://www.youtube.com/live/md0pdsWtq_o) — excellent, practical insight into making better football data visualisations, with code.
    - **Lisa Charlotte Muth** — [lisacharlottemuth.com](https://lisacharlottemuth.com/) — referenced by McKeever; writes extensively on chart and colour design.
    - **Maram AlBaharna** — [talk](https://www.youtube.com/live/D0iY1C31Xfg) — built a distinctive visual style working publicly with football data, which led to a role at [The Athletic](https://theathletic.com/author/maram-albaharna/).
    - **Son of a Corner** (@sonofacorner) — an "up and coming" football visualiser; step-by-step guides on [Colab](https://colab.research.google.com/drive/1ZZHtBKzaW1BeOovlz0isEG93FsSHxMV4) and [GitHub](https://github.com/sonofacorner/matplotlib-tutorials).
    """
)

st.markdown("---")
st.header("A case study: shot maps as publication-ready graphics")
st.markdown(
    """
    Son of a Corner's small-multiples grid of Europe's top scorers (2021/22 season) is a good example of how far styling and data design — not new data — can take a familiar chart type. A few concrete choices separate it from a default `matplotlib`/`mplsoccer` plot.
    """
)

st.subheader("1. Aggressively mute everything that isn't the data")
st.markdown(
    """
    The pitch itself almost disappears: fine, light grey lines (`color='#b0b0b0'`, `linewidth=0.8`) on a warm, uniform off-white canvas (`#eae6e1`) — no bright green turf, no bold white lines competing with the shot markers for attention. This is the **data-to-ink ratio** principle: every unit of visual weight that isn't carrying information is a unit of weight taken away from the data that is.
    """
)

st.subheader("2. Restrict the palette on purpose")
st.markdown(
    """
    Rather than a multi-hued sequential colormap like `viridis`, each player gets a single hue (roughly matched to their club's colours — reds for Bayern/Liverpool, blues/dark tones for PSG/Juventus), with density shown purely through **alpha transparency** rather than colour variety. One hue per panel, all comparison done through shared axes and shared scale, is far easier to read across a grid than eleven different colour ramps.
    """
)

st.subheader("3. Typography carries hierarchy")
st.markdown(
    """
    Player names are large, bold, high-contrast; the supporting stats underneath (*Goals: 35 | Shots: 161*) are smaller and lighter. The eye knows exactly where to look first without needing to be told.
    """
)
st.code(
    """
ax.text(0.5, 1.08, player_name, transform=ax.transAxes,
        ha='center', fontsize=14, fontweight='bold', color='#111111')
ax.text(0.5, 1.02, f"Goals: {goals} | Shots: {shots}", transform=ax.transAxes,
        ha='center', fontsize=10, fontweight='regular', color='#555555')
    """,
    language="python",
)

st.markdown("---")
st.header("Reading the grid: volume vs. efficiency")
st.markdown(
    """
    Laid out as a small-multiples grid, the same chart type doubles as a scouting tool. Two contrasting profiles stand out in the original:

    - **The ultra-disciplined finishers** — Erling Haaland and Wissam Ben Yedder. Haaland's shots cluster almost entirely inside the six-yard box (just 2.5% from outside the box); Ben Yedder is similarly restrained (8.3% outside) and converts an extraordinary 34.7% of his shots. Neither takes low-probability shots.
    - **The varied, high-volume shooters** — Heung-Min Son and Christopher Nkunku, both spreading shots much further across the final third (24.4% and 23.2% outside the box respectively). For Son specifically, this lines up with the Sign Test finding elsewhere in this course that he's genuinely ambidextrous — a player equally comfortable shooting from either side of the box has a structurally wider shot map than one with a dominant foot.
    """
)
if st.button("See the Sign Test finding on Heung-Min Son"):
    st.switch_page("pages/02c_Sign_Test.py")

st.markdown("---")
st.header("Building it live: 2017/18 Premier League top scorers")
st.markdown(
    """
    Same design language, applied to the real local Wyscout dataset used throughout this course, for that season's six top scorers.
    """
)

DATA_DIR = os.path.join(str(pathlib.Path(__file__).resolve().parent.parent), "data", "Wyscout")

PITCH_LEN, PITCH_WID = 105.0, 68.0
BOX_X_MIN = 100 - (16.5 / PITCH_LEN * 100)
BOX_Y_MIN = (100 - 40.32 / PITCH_WID * 100) / 2
BOX_Y_MAX = 100 - BOX_Y_MIN
SIX_X_MIN = 100 - (5.5 / PITCH_LEN * 100)
SIX_Y_MIN = (100 - 18.32 / PITCH_WID * 100) / 2
SIX_Y_MAX = 100 - SIX_Y_MIN


@st.cache_data
def load_top_scorers(n: int = 6):
    events_path = os.path.join(DATA_DIR, "events_England.parquet")
    players_path = os.path.join(DATA_DIR, "players.json")
    teams_path = os.path.join(DATA_DIR, "teams.json")
    if not all(os.path.exists(p) for p in (events_path, players_path, teams_path)):
        return None

    events = pd.read_parquet(events_path)
    shots = events.loc[events["subEventName"] == "Shot"].copy()

    def tag_ids(tags):
        if len(tags) == 0:
            return set()
        return {int(x) for x in str(tags[0]).split(",") if x}

    shots["tag_ids"] = shots["tags"].apply(tag_ids)
    shots["is_goal"] = shots["tag_ids"].apply(lambda s: 101 in s)

    with open(players_path) as f:
        players = json.load(f)
    player_df = pd.DataFrame(players)[["wyId", "shortName"]].rename(columns={"wyId": "playerId"})
    player_df["shortName"] = player_df["shortName"].apply(fix_name)
    with open(teams_path) as f:
        teams = json.load(f)
    team_df = pd.DataFrame(teams)[["wyId", "name"]].rename(columns={"wyId": "teamId", "name": "teamName"})

    shots = shots.merge(player_df, on="playerId", how="left").merge(team_df, on="teamId", how="left")
    top_names = shots.groupby("shortName")["is_goal"].sum().sort_values(ascending=False).head(n).index.tolist()
    return shots.loc[shots["shortName"].isin(top_names)], top_names


result = load_top_scorers()

if result is None:
    st.info("This section needs `data/Wyscout/events_England.parquet`, `players.json` and `teams.json`.")
else:
    shots, top_names = result

    def draw_player_panel(ax: plt.Axes, name: str, color: str) -> None:
        player_shots = shots.loc[shots["shortName"] == name]
        n_shots = len(player_shots)
        n_goals = int(player_shots["is_goal"].sum())
        team = player_shots["teamName"].mode().iloc[0] if n_shots else ""
        outside_box = player_shots.loc[
            ~((player_shots["origin_x"] >= BOX_X_MIN) & player_shots["origin_y"].between(BOX_Y_MIN, BOX_Y_MAX))
        ]
        pct_outside = len(outside_box) / n_shots * 100 if n_shots else 0.0

        ax.set_facecolor("#eae6e1")
        line_kwargs = {"color": "#b0b0b0", "linewidth": 0.8}
        ax.plot([0, 100, 100, 0, 0], [50, 50, 100, 100, 50], **line_kwargs)
        ax.plot([BOX_Y_MIN, BOX_Y_MAX, BOX_Y_MAX, BOX_Y_MIN], [100, 100, BOX_X_MIN, BOX_X_MIN], **line_kwargs)
        ax.plot([SIX_Y_MIN, SIX_Y_MAX, SIX_Y_MAX, SIX_Y_MIN], [100, 100, SIX_X_MIN, SIX_X_MIN], **line_kwargs)
        goal_half = (BOX_Y_MAX - BOX_Y_MIN) * 0.12
        ax.plot([50 - goal_half, 50 + goal_half], [100, 100], color="#111111", linewidth=2.5)

        heat, xedges, yedges = np.histogram2d(
            player_shots["origin_y"], player_shots["origin_x"], bins=(12, 10), range=[[0, 100], [50, 100]]
        )
        heat_max = heat.max() if heat.max() > 0 else 1
        for i in range(heat.shape[0]):
            for j in range(heat.shape[1]):
                count = heat[i, j]
                if count == 0:
                    continue
                alpha = 0.2 + 0.8 * (count / heat_max)
                ax.add_patch(
                    plt.Rectangle(
                        (xedges[i], yedges[j]), xedges[i + 1] - xedges[i], yedges[j + 1] - yedges[j],
                        facecolor=color, alpha=alpha, edgecolor="none",
                    )
                )

        ax.set_xlim(0, 100)
        ax.set_ylim(50, 102)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

        ax.text(50, 108, name, ha="center", fontsize=12, fontweight="bold", color="#111111")
        ax.text(50, 104.5, f"{team} — Goals: {n_goals} | Shots: {n_shots}", ha="center", fontsize=8, color="#555555")
        ax.text(
            50, 53, f"{pct_outside:.1f}% shots\noutside the box", ha="center", va="bottom", fontsize=8, color="#333333",
        )

    palette = ["#b0202e", "#1f4e8c", "#b0202e", "#1f4e8c", "#b0202e", "#1f4e8c"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 9))
    fig.patch.set_facecolor("#eae6e1")
    for ax, name, color in zip(axes.flat, top_names, palette):
        draw_player_panel(ax, name, color)
    fig.suptitle("Where do the Premier League's top scorers shoot from? (2017/18)", fontsize=16, color="#111111", y=0.98)
    plt.subplots_adjust(hspace=0.5, wspace=0.15)
    st.pyplot(fig)
    st.caption(
        "Same design language as the Son of a Corner original: muted canvas, restricted palette, alpha-scaled "
        "density, typographic hierarchy — applied to this course's own 2017/18 Wyscout data."
    )

st.markdown("---")
col1, col2 = st.columns(2)
with col1:
    if st.button("Back to Counter-Pressing"):
        st.switch_page("pages/02m_Counter_Pressing.py")
with col2:
    if st.button("Next: Statistical Models"):
        st.switch_page("pages/02q_Statistical_Models.py")
