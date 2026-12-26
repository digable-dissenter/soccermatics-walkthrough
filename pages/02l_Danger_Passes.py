import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from mplsoccer import Pitch, Sbopen

from utils.glossary import term_tooltip

st.set_page_config(page_title="Danger passes")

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

st.title("Danger passes")

st.markdown(
    """
    Make a heat map of a team's passes across a whole tournament. To add context, we define **danger passes** as those made in the 15 seconds leading up to a shot — rather than treating every pass as equally important, we link possession chains to what they actually produced.

    [Watch the video](https://youtu.be/cgn4fvWo5l0)
    """
)

TEAM = "England Women's"
COMPETITION_ID, SEASON_ID = 72, 30  # FIFA Women's World Cup 2019

st.header("1. Opening the dataset")
st.markdown(
    """
    To get every game a team played in a tournament, filter the match list for that team as either home or away side, and count the games — we'll need that count to normalise everything that follows onto a fair per-game basis.
    """
)
st.code(
    """
from mplsoccer import Pitch, Sbopen, VerticalPitch
import pandas as pd

parser = Sbopen()
df_match = parser.match(competition_id=72, season_id=30)

team = "England Women's"
match_ids = df_match.loc[
    (df_match["home_team_name"] == team) | (df_match["away_team_name"] == team)
]["match_id"].tolist()
no_games = len(match_ids)
    """,
    language="python",
)


@st.cache_data(show_spinner="Fetching all 7 matches from StatsBomb open data (first load only)…")
def load_tournament_events():
    parser = Sbopen()
    df_match = parser.match(competition_id=COMPETITION_ID, season_id=SEASON_ID)
    match_ids = df_match.loc[
        (df_match["home_team_name"] == TEAM) | (df_match["away_team_name"] == TEAM)
    ]["match_id"].tolist()

    df_all_events = pd.DataFrame()
    for match_id in match_ids:
        df_events = parser.event(match_id)[0]
        df_all_events = pd.concat([df_all_events, df_events])
    return df_all_events, len(match_ids)


df_all_events, no_games = load_tournament_events()
st.info(f"Loaded all **{no_games}** of England Women's matches at the 2019 World Cup (they reached the semi-final).")

st.markdown("---")
st.header("2. Finding danger passes")
st.markdown(
    """
    For each match we open the event data, pull out every shot's time and possession id, and every open-play completed pass made by the possessing team. An **inner join** on `(possession, match_id)` keeps only passes that share a possession with a shot; the time difference between pass and shot then lets us keep just the ones within 15 seconds before it. Since a possession can contain more than one shot, we keep each pass matched to its *nearest upcoming* shot only.
    """
)
term_tooltip(
    "Why an inner join specifically",
    """
    A **join** combines rows from two tables that share a key. An **inner join** keeps only rows where a match exists in *both* tables — here, only passes whose `(possession, match_id)` also appears in the shots table survive. Every pass from a possession that never produced a shot is dropped automatically, with no separate filtering step needed.
    """,
)
st.code(
    """
df_all_events["time_seconds"] = df_all_events["minute"] * 60 + df_all_events["second"]

df_shots = df_all_events[df_all_events['type_name'] == 'Shot']
df_shots = df_shots[['match_id', 'possession', 'time_seconds']]

df_passes = df_all_events[
    (df_all_events['type_name'] == 'Pass')
    & (df_all_events['outcome_name'].isnull())
    & (df_all_events['possession_team_id'] == df_all_events['team_id'])
    & (~df_all_events.sub_type_name.isin(['Throw-in', 'Corner', 'Free Kick', 'Kick Off', 'Goal Kick']))
]

df_merged = df_shots.merge(df_passes, on=['possession', 'match_id'], how='inner', suffixes=('_shot', ''))
df_merged['time_diff'] = df_merged['time_seconds_shot'] - df_merged['time_seconds']
df_danger_passes = df_merged[df_merged['time_diff'].between(0, 15)]

# Some possessions have multiple shots - keep each pass matched to its nearest one
first_shot = df_danger_passes.groupby('id')['time_diff'].idxmin()
df_danger_passes = df_danger_passes.loc[first_shot].reset_index(drop=True)

df_danger_passes = df_danger_passes[df_danger_passes['team_name'] == team]
danger_passes = df_danger_passes[['x', 'y', 'end_x', 'end_y', 'minute', 'second', 'player_name']]
    """,
    language="python",
)


def compute_danger_passes(all_events: pd.DataFrame, min_xg: float | None = None) -> pd.DataFrame:
    events = all_events.copy()
    events["time_seconds"] = events["minute"] * 60 + events["second"]

    shots = events[events["type_name"] == "Shot"]
    if min_xg is not None:
        shots = shots[shots["shot_statsbomb_xg"] > min_xg]
    shots = shots[["match_id", "possession", "time_seconds"]]

    passes = events[
        (events["type_name"] == "Pass")
        & (events["outcome_name"].isnull())
        & (events["possession_team_id"] == events["team_id"])
        & (~events["sub_type_name"].isin(["Throw-in", "Corner", "Free Kick", "Kick Off", "Goal Kick"]))
    ]

    merged = shots.merge(passes, on=["possession", "match_id"], how="inner", suffixes=("_shot", ""))
    merged["time_diff"] = merged["time_seconds_shot"] - merged["time_seconds"]
    danger = merged[merged["time_diff"].between(0, 15)]
    if danger.empty:
        return danger
    first_shot = danger.groupby("id")["time_diff"].idxmin()
    return danger.loc[first_shot].reset_index(drop=True)


df_danger_all = compute_danger_passes(df_all_events)
danger_passes = df_danger_all[df_danger_all["team_name"] == TEAM][
    ["x", "y", "end_x", "end_y", "minute", "second", "player_name"]
].copy()

st.markdown("---")
st.header("3. Location of danger passes")
st.code(
    """
pitch = Pitch(line_color='black')
fig, ax = pitch.grid(grid_height=0.9, title_height=0.06, axis=False,
                      endnote_height=0.04, title_space=0, endnote_space=0)
pitch.scatter(danger_passes.x, danger_passes.y, s=100, color='blue', edgecolors='grey', linewidth=1, alpha=0.2, ax=ax['pitch'])
fig.suptitle('Location of danger passes by ' + team, fontsize=30)
plt.show()
    """,
    language="python",
)

fig1, ax1 = plt.subplots(figsize=(9, 5.5))
pitch1 = Pitch(line_color="black", pitch_color="#0e1117")
pitch1.draw(ax=ax1)
pitch1.scatter(danger_passes.x, danger_passes.y, s=100, color="#7c9bff", edgecolors="grey", linewidth=1, alpha=0.25, ax=ax1)
fig1.suptitle(f"Location of danger passes by {TEAM}", fontsize=16, color="white")
fig1.patch.set_alpha(0)
st.pyplot(fig1)
st.caption(
    f"{len(danger_passes)} danger passes across {no_games} matches. Individual dots confirm England's creators "
    "operate mostly in the attacking half, but overlapping translucent points make it hard to tell whether the "
    "left or right side (or the centre) is doing the real work."
)

st.markdown("---")
st.header("4. Making a heat map")
st.markdown(
    """
    Bin the same points into a 6×5 grid, then divide by `no_games`. Without that normalisation a team that reaches the final (7 games) would look far more dangerous than one eliminated in the group stage (3 games) purely because they played more football — the per-game count is the fair comparison.
    """
)
st.code(
    """
pitch = Pitch(line_zorder=2, line_color='black')
fig, ax = pitch.grid(grid_height=0.9, title_height=0.06, axis=False,
                      endnote_height=0.04, title_space=0, endnote_space=0)

bin_statistic = pitch.bin_statistic(danger_passes.x, danger_passes.y, statistic='count', bins=(6, 5))
bin_statistic["statistic"] = bin_statistic["statistic"] / no_games

pcm = pitch.heatmap(bin_statistic, cmap='Reds', edgecolor='grey', ax=ax['pitch'])
ax_cbar = fig.add_axes((1, 0.093, 0.03, 0.786))
plt.colorbar(pcm, cax=ax_cbar)
fig.suptitle('Danger passes by ' + team + " per game", fontsize=30)
plt.show()
    """,
    language="python",
)

fig2, ax2 = plt.subplots(figsize=(9, 5.5))
pitch2 = Pitch(line_zorder=2, line_color="black", pitch_color="#0e1117")
pitch2.draw(ax=ax2)
bin_stat = pitch2.bin_statistic(danger_passes["x"], danger_passes["y"], statistic="count", bins=(6, 5))
bin_stat["statistic"] = bin_stat["statistic"] / no_games
pcm = pitch2.heatmap(bin_stat, cmap="Reds", edgecolor="#0e1117", ax=ax2)
fig2.colorbar(pcm, ax=ax2, fraction=0.03)
fig2.suptitle(f"Danger passes by {TEAM} per game", fontsize=16, color="white")
fig2.patch.set_alpha(0)
st.pyplot(fig2)
st.caption("The hottest zone sits centre-right of the box — England created most of their danger down that channel.")

st.markdown("---")
st.header("5. Most involved players")
st.code(
    """
danger_passes["player_name"] = danger_passes["player_name"].apply(lambda x: str(x).split()[-1])
pass_count = danger_passes.groupby(["player_name"]).x.count() / no_games

ax = pass_count.plot.bar()
ax.set_xlabel("")
ax.set_ylabel("Number of danger passes per game")
plt.show()
    """,
    language="python",
)

danger_passes_named = danger_passes.copy()
danger_passes_named["surname"] = danger_passes_named["player_name"].apply(lambda x: str(x).split()[-1])
pass_count = (danger_passes_named.groupby("surname").x.count() / no_games).sort_values(ascending=False)

fig3, ax3 = plt.subplots(figsize=(9, 4.5))
pass_count.plot.bar(ax=ax3, color="#4c8bf5")
ax3.set_xlabel("")
ax3.set_ylabel("Danger passes per game", color="white")
ax3.tick_params(colors="white")
fig3.patch.set_alpha(0)
ax3.set_facecolor("none")
st.pyplot(fig3)
st.caption(
    f"{pass_count.index[0]} ({pass_count.iloc[0]:.2f}/game) and {pass_count.index[1]} ({pass_count.iloc[1]:.2f}/game) "
    "lead England's creative output. Bronze is nominally a right-back — this is a very attacking involvement for that "
    "position, and lines up with the right-side hotspot in the heat map above."
)

st.markdown("---")
st.header("Solving the challenges")

st.subheader("Challenge 1: only high-xG shots (xG > 0.07)")
st.markdown(
    """
    Filter the shots table by `shot_statsbomb_xg` *before* the merge, so only passes feeding a genuinely good chance count as "danger".
    """
)
st.code(
    """
df_high_xg_shots = df_all_events[
    (df_all_events['type_name'] == 'Shot') & (df_all_events['shot_statsbomb_xg'] > 0.07)
]
df_high_xg_shots = df_high_xg_shots[['match_id', 'possession', 'time_seconds']]
df_merged = df_high_xg_shots.merge(df_passes, on=['possession', 'match_id'], how='inner')
    """,
    language="python",
)

df_danger_highxg = compute_danger_passes(df_all_events, min_xg=0.07)
danger_highxg_eng = df_danger_highxg[df_danger_highxg["team_name"] == TEAM]

col1, col2 = st.columns(2)
with col1:
    st.metric("Danger passes (all shots)", len(danger_passes))
with col2:
    st.metric("Danger passes (xG > 0.07 only)", len(danger_highxg_eng))
st.caption("Restricting to high-quality chances shrinks the sample a lot — a reminder that 'danger' and 'shot' aren't synonyms.")

st.subheader("Challenge 2: Sweden's top danger-passer")
st.markdown(
    """
    Same pipeline, filtered to Sweden instead of England. **One real constraint worth naming:** `df_all_events` only contains events from matches *England* played in — so this only ever captures Sweden's danger passes from their one group-stage meeting with England, not Sweden's whole tournament. To profile Sweden properly you'd rebuild `match_ids` from Sweden's own fixture list.
    """
)
st.code(
    """
away_team = "Sweden Women's"
df_sweden_danger = df_merged[df_merged['team_name'] == away_team]

first_shot_sweden = df_sweden_danger.groupby('id')['time_diff'].idxmin()
df_sweden_danger = df_sweden_danger.loc[first_shot_sweden].reset_index(drop=True)

df_sweden_danger["surname"] = df_sweden_danger["player_name"].apply(lambda x: str(x).split()[-1])
top_sweden_player = df_sweden_danger.groupby("surname").size().idxmax()
df_top_player_passes = df_sweden_danger[df_sweden_danger["surname"] == top_sweden_player]

pitch = Pitch(line_color='black', line_zorder=2)
fig, ax = pitch.grid(grid_height=0.9, title_height=0.06, axis=False)
sweden_statistic = pitch.bin_statistic(df_top_player_passes.x, df_top_player_passes.y, statistic='count', bins=(6, 5))
pcm = pitch.heatmap(sweden_statistic, cmap='Blues', edgecolor='grey', ax=ax['pitch'])
fig.suptitle(f'Danger Pass Footprint: {top_sweden_player} (Sweden)', fontsize=24)
plt.show()
    """,
    language="python",
)

sweden_danger = df_danger_all[df_danger_all["team_name"] == "Sweden Women's"].copy()
if len(sweden_danger) > 0:
    sweden_danger["surname"] = sweden_danger["player_name"].apply(lambda x: str(x).split()[-1])
    top_sweden_player = sweden_danger.groupby("surname").size().idxmax()
    top_player_passes = sweden_danger[sweden_danger["surname"] == top_sweden_player]

    fig4, ax4 = plt.subplots(figsize=(9, 5.5))
    pitch4 = Pitch(line_color="black", line_zorder=2, pitch_color="#0e1117")
    pitch4.draw(ax=ax4)
    sweden_stat = pitch4.bin_statistic(top_player_passes["x"], top_player_passes["y"], statistic="count", bins=(6, 5))
    pcm4 = pitch4.heatmap(sweden_stat, cmap="Blues", edgecolor="#0e1117", ax=ax4)
    fig4.colorbar(pcm4, ax=ax4, fraction=0.03)
    fig4.suptitle(f"Danger pass footprint: {top_sweden_player} (Sweden, vs England only)", fontsize=14, color="white")
    fig4.patch.set_alpha(0)
    st.pyplot(fig4)
else:
    st.info("No danger passes recorded for Sweden in this single-match slice of the data.")

st.markdown("---")
col1, col2 = st.columns(2)
with col1:
    if st.button("Back to Pass Heat Maps"):
        st.switch_page("pages/02k_Pass_Heat_Maps.py")
with col2:
    if st.button("Next: Case Study - Attacking Play"):
        st.switch_page("pages/02p_Case_Study_Attacking_Play.py")
