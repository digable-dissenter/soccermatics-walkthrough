import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from mplsoccer import Pitch, Sbopen

from utils.glossary import term_tooltip

st.set_page_config(page_title="Visualising football")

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

st.title("Visualising football")

st.markdown(
    """
    In this section we look at a variety of ways of analysing event data in football. Event data is everything that happens on the ball: tackles, passes, shots, interceptions, and more, sometimes supplemented with context such as whether a pass was made under pressure.

    [Watch the video](https://youtu.be/fCjGS7If_E0)

    It is the job of the mathematician to take a lot of complex data and boil it down to a simple but powerful idea. In football, the message needs to be even more direct. Imagine the dressing room at half-time: the team is behind by two goals and can't keep control of the ball. The manager is lost for ideas and, in a final act of desperation, turns to you, the mathematician, and asks: *"Can you see the problem?"*

    We may not be able to give half-time advice just yet, but we can learn ways to visualise data that help coaching staff understand the game better.
    """
)

MATCH_ID = 18242  # 2015 UEFA Champions League Final: Juventus vs Barcelona


@st.cache_data
def load_match_events():
    parser = Sbopen()
    df_event, _, _, _ = parser.event(MATCH_ID)
    return df_event


events = load_match_events()
teams = sorted(events["team_name"].dropna().unique())

st.info(
    f"The live examples below use real, free StatsBomb open data from a single match — the **{teams[0]} vs {teams[1]}** "
    "2015 UEFA Champions League Final — rather than the book's original Real Madrid 2014/15 season data, which "
    "isn't part of the public open dataset. It happens to feature several of the same players the course keeps "
    "coming back to (Messi, Neymar, Suárez, Pogba)."
)

st.header("1. Shot maps")
st.markdown(
    """
    The Real Madrid side of 2014/15 were built around a talented midfield releasing balls to three explosive forwards: Cristiano Ronaldo, Karim Benzema and Gareth Bale. A map of their shots showed Ronaldo taking a huge volume from everywhere in and around the box — including 35 shots from outside the box without scoring once — while Benzema, with far fewer shots, scored with almost half of his attempts from inside the box. Even in simple black and white, these maps characterise the difference between players.

    Below is the same idea built live with `mplsoccer`, using shot size to encode xG and a star marker for goals.
    """
)


def draw_shot_map(team_name: str, ax: plt.Axes) -> None:
    pitch = Pitch(pitch_type="statsbomb", pitch_color="#0e1117", line_color="#4b4c52", half=True)
    pitch.draw(ax=ax)
    team_shots = events.loc[(events["team_name"] == team_name) & (events["type_name"] == "Shot")]
    goals = team_shots.loc[team_shots["outcome_name"] == "Goal"]
    non_goals = team_shots.loc[team_shots["outcome_name"] != "Goal"]

    pitch.scatter(
        non_goals["x"], non_goals["y"], s=non_goals["shot_statsbomb_xg"] * 1500 + 30,
        color="#ff4b4b", edgecolors="white", alpha=0.6, ax=ax,
    )
    pitch.scatter(
        goals["x"], goals["y"], s=goals["shot_statsbomb_xg"] * 1500 + 30,
        color="#00ff88", edgecolors="white", marker="*", ax=ax, zorder=3,
    )
    ax.set_title(team_name, color="white", fontsize=13)


fig, axes = plt.subplots(1, 2, figsize=(10, 5))
fig.patch.set_alpha(0)
for ax, team in zip(axes, teams):
    draw_shot_map(team, ax)
st.pyplot(fig)
st.caption("Dot size scales with StatsBomb's xG for the attempt; stars mark goals.")

st.subheader("Code")
st.code(
    """
from mplsoccer import Pitch, Sbopen

parser = Sbopen()
df_event, _, _, _ = parser.event(match_id)

pitch = Pitch(pitch_type='statsbomb', half=True)
fig, ax = pitch.draw()

shots = df_event.loc[(df_event['team_name'] == team_name) & (df_event['type_name'] == 'Shot')]
goals = shots.loc[shots['outcome_name'] == 'Goal']
non_goals = shots.loc[shots['outcome_name'] != 'Goal']

# Marker size encodes shot quality (xG); goals get their own marker
pitch.scatter(non_goals['x'], non_goals['y'], s=non_goals['shot_statsbomb_xg'] * 1500 + 30, color='red', ax=ax)
pitch.scatter(goals['x'], goals['y'], s=goals['shot_statsbomb_xg'] * 1500 + 30, marker='*', color='green', ax=ax)
    """,
    language="python",
)

st.markdown(
    """
    Pass maps work the same way but with a start and end point, showing where a pass came from and where it ended up. Pass maps of Liverpool's 2019-20 full backs, Trent Alexander-Arnold and Andy Robertson, captured very well how they contributed to attacking play: Alexander-Arnold often passed early to Robertson, switching the direction of play, while Robertson would pass back to the other side, finding Salah or Firmino.
    """
)
if st.button("Now go in to plotting shots and learn how to make plots like this yourself"):
    st.switch_page("pages/02h_Plotting_Shots.py")

st.markdown("---")
st.header("2. Passing networks")
st.markdown(
    """
    A passing network shifts the unit of analysis from individual events to structural relationships, turning a team into a directed graph: each point is a player's average position, and a link between two players indicates a minimum number of completed passes between them, with thicker lines for more passes.

    A famous early example is Italy vs England at Euro 2012. Italy's network was a dense web centred on Andrea Pirlo, who completed 115 passes; England's was sparse in midfield, with their most successful passing partnership simply being goalkeeper Joe Hart launching the ball long to the tallest outfield player, Andy Carroll. Italy dominated with 68% possession and 36 shots; England kicked the ball over their heads.

    A more recent example is Denmark's 2022 Euros quarter-final against Spain, where Denmark's clear (if ultimately unsuccessful) strategy was to get the ball to Pernille Harder as often as possible.
    """
)

MIN_PASSES = st.slider("Minimum completed passes to draw a link", 3, 20, 8)


def draw_passing_network(team_name: str, ax: plt.Axes) -> None:
    pitch = Pitch(pitch_type="statsbomb", pitch_color="#0e1117", line_color="#4b4c52")
    pitch.draw(ax=ax)

    passes = events.loc[
        (events["team_name"] == team_name) & (events["type_name"] == "Pass") & (events["outcome_name"].isna())
    ].copy()

    avg_pos = passes.groupby("player_name")[["x", "y"]].mean()
    pair_counts = passes.groupby(["player_name", "pass_recipient_name"]).size().reset_index(name="n")
    pair_counts = pair_counts.loc[pair_counts["n"] >= MIN_PASSES]

    for _, row in pair_counts.iterrows():
        if row["player_name"] not in avg_pos.index or row["pass_recipient_name"] not in avg_pos.index:
            continue
        start = avg_pos.loc[row["player_name"]]
        end = avg_pos.loc[row["pass_recipient_name"]]
        pitch.lines(start["x"], start["y"], end["x"], end["y"], lw=row["n"] / 2, color="#00c2ff", alpha=0.7, ax=ax)

    involved = set(pair_counts["player_name"]) | set(pair_counts["pass_recipient_name"])
    involved_pos = avg_pos.loc[avg_pos.index.isin(involved)]
    pitch.scatter(involved_pos["x"], involved_pos["y"], s=300, color="white", edgecolors="#00c2ff", zorder=3, ax=ax)
    for name, pos in involved_pos.iterrows():
        ax.annotate(
            name.split()[-1], (pos["x"], pos["y"]), ha="center", va="center", fontsize=6, color="black", zorder=4,
        )
    ax.set_title(team_name, color="white", fontsize=13)


fig2, axes2 = plt.subplots(1, 2, figsize=(11, 6))
fig2.patch.set_alpha(0)
for ax, team in zip(axes2, teams):
    draw_passing_network(team, ax)
st.pyplot(fig2)
st.caption("Node position is each player's average completed-pass location; line thickness scales with pass count.")

st.subheader("Code")
st.code(
    """
passes = df_event.loc[
    (df_event['team_name'] == team_name) & (df_event['type_name'] == 'Pass') & (df_event['outcome_name'].isna())
]

# Nodes: average position per player
avg_pos = passes.groupby('player_name')[['x', 'y']].mean()

# Edges: completed passes between each pair, filtered to a minimum threshold
pair_counts = passes.groupby(['player_name', 'pass_recipient_name']).size().reset_index(name='n')
pair_counts = pair_counts.loc[pair_counts['n'] >= min_passes]
    """,
    language="python",
)

st.markdown("---")
st.header("3. Heat maps")
st.markdown(
    """
    When analysing possession leading up to shots, or out-of-possession pressing behaviour, individual event dots become unreadable, and it's more useful to show a continuous surface. In the period before a shot, the ball typically moves around a lot as the attacking team probes for an opening — plotting every touch just before a shot gives an overall picture of where danger is created. The hottest zones aren't always inside the box: for the 2014/15 Real Madrid side, one clear risk-zone was on the left, where Marcelo overlapped and Ronaldo cut inside.

    A similar approach applies to defensive work. Leeds United's famous Bielsa-era pressing showed up clearly in a heat map of **defensive actions per opposition pass** by pitch zone — deliberately a *rate*, not a raw count, since a team that's only defending will rack up defensive actions simply by facing more of the game. Converting that rate into
    """
)
term_tooltip(
    "Z-scores",
    """
    A **Z-score** rescales a value to "how many standard deviations away from the average" it is: $z = (x - \\mu) / \\sigma$.

    A Z-score of 0 means exactly average; +1.5 means well above average; -1.5 means well below. Converting a raw metric (like defensive actions per pass) into Z-scores lets you compare teams on a common scale and immediately spot standout performers, regardless of the metric's original units.
    """,
)
st.markdown(
    """
    relative to the league average makes it immediately obvious which teams are pressing far more intensely than the rest of the division.

    Below is a live touch-density heat map for the two teams in our match.
    """
)


def draw_heatmap(team_name: str, ax: plt.Axes) -> None:
    pitch = Pitch(pitch_type="statsbomb", pitch_color="#0e1117", line_color="#4b4c52")
    pitch.draw(ax=ax)
    team_events = events.loc[(events["team_name"] == team_name) & events["x"].notna()]
    pitch.kdeplot(team_events["x"], team_events["y"], ax=ax, cmap="Greens", fill=True, levels=100, alpha=0.8)
    ax.set_title(team_name, color="white", fontsize=13)


fig3, axes3 = plt.subplots(1, 2, figsize=(11, 6))
fig3.patch.set_alpha(0)
for ax, team in zip(axes3, teams):
    draw_heatmap(team, ax)
st.pyplot(fig3)
st.caption("Kernel density estimate of every on-ball touch in the match, per team.")

st.markdown("---")
st.header("4. Key performance indicators (KPIs)")
st.markdown(
    """
    It's important for clubs to develop a culture around Key Performance Indicators (KPIs): measurable, communicable aspects of a team's style of play, set by coaching staff working together with data scientists and club management.

    The page below walks through several live KPI dashboards built this way for Liverpool's 2021-22 season — rolling xG difference, final-third entry quality by side, and transition/regain maps — all measured over a rolling 6-to-10-match window, which tends to give a reliable read on current form without either the volatility of 1-2 games or the staleness of a full 38-game average.
    """
)
if st.button("🖥️ Installing Streamlit & Twelve"):
    st.switch_page("pages/02d_Installing_Streamlit_Twelve.py")

st.markdown("---")
st.header("Building these visualisations with `mplsoccer`")
st.markdown(
    """
    This module represents the emotional core of football analytics: translating cold x/y coordinate data into high-impact visual stories that can be communicated in a dressing room or a boardroom. Here's a short technical companion covering the data structures and spatial manipulations behind each plot type above.
    """
)

st.subheader("Spatial clustering: shot maps")
st.markdown(
    """
    Each shot maps to a single coordinate tuple `(x, y)`. In `mplsoccer`, you draw a scatter plot where marker size encodes the `shot_statsbomb_xg` value (linearly or exponentially) and marker style distinguishes goals from non-goals — as in the live example above.
    """
)

st.subheader("Relational aggregation: passing networks")
st.markdown(
    """
    Passing networks shift the unit of analysis from individual events to structural relationships:

    1. Calculate the average position of every player across their on-ball events to create the network nodes.
    2. Group and count successful passes between unique pairs of players to create the network edges.
    3. Filter out noise with a minimum-pass threshold to expose the core tactical spine — the slider above does exactly this.
    """
)

st.subheader("Continuous density: risk and heat maps")
st.markdown(
    """
    Two common approaches:

    - **Two-dimensional histograms** (`hexbin` or `hist2d`): divide the pitch into discrete bins and count events per cell — this is what the original Real Madrid danger-zone and Leeds PPDA maps use.
    - **Kernel density estimation (KDE):** apply a smoothing kernel over the coordinate points for fluid, continuous contours — this is what `pitch.kdeplot()` uses above.
    """
)
term_tooltip(
    "Kernel Density Estimation (KDE)",
    """
    **Kernel density estimation** builds a smooth, continuous probability surface from a scatter of points, without assuming any particular underlying shape (like a normal distribution).

    Each point contributes a small "bump" (the kernel, usually Gaussian) centred on its location; summing all the bumps produces a smooth density surface. Areas with many nearby points stack up into peaks — the darker, hotter zones on a heat map — while sparse areas stay flat. It's the continuous analogue of a histogram, without the artificial bin edges.
    """,
)

st.subheader("PPDA and rolling KPIs")
st.markdown(
    """
    The Leeds pressing map's underlying metric is a variation of **PPDA (Passes Per Defensive Action)**, calculated per zone:
    """
)
st.latex(r"\text{Pressing intensity} = \frac{\text{Defensive actions in zone}}{\text{Opposition passes in zone}}")
st.markdown(
    """
    A 2-match window for a rolling KPI introduces extreme volatility from tactical variance and small sample size (the **selection bias trap**); a full 38-game seasonal average smooths out so much that it hides recent tactical shifts, injuries, or structural tweaks entirely. A rolling 6-to-10-match window is the usual compromise between sample stability and responsiveness to what a team is doing *right now*.
    """
)

st.markdown("---")
col1, col2 = st.columns(2)
with col1:
    if st.button("Back to StatsBomb data"):
        st.switch_page("pages/02a_Working_with_StatsBomb_Data.py")
with col2:
    if st.button("Next: Expected Goals (xG)"):
        st.switch_page("pages/02g_Expected_Goals.py")
