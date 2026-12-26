import json
import os
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import streamlit as st
from mplsoccer import Pitch, Sbopen

from utils.glossary import term_tooltip

st.set_page_config(page_title="Case study: interpreting xG")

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

st.title("Case study: interpreting xG")

st.markdown(
    """
    Expected goals measures the quality of a chance: an xG of 0.2 means a shot like that goes in roughly 20% of the time on a typical day of football. The Expected Goals (xG) page covers how the number itself is built — distance to goal and the angle of the goal mouth the shooter can see are the two dominant factors, alongside secondary ones like preferred foot, whether the ball came from a cross or cutback, and defender/keeper positioning when tracking data is available.

    This page is about a different question: once you have an xG number for a match, what is it actually safe to conclude from it?
    """
)
if st.button("Back to the xG model itself"):
    st.switch_page("pages/02g_Expected_Goals.py")

COLOR_A = "#00c2ff"
COLOR_B = "#ff4b4b"


@st.cache_data
def load_match_shots(match_id):
    parser = Sbopen()
    df_event, _, _, _ = parser.event(match_id)
    shots = df_event.loc[df_event["type_name"] == "Shot"].copy()
    shots["is_goal"] = shots["outcome_name"] == "Goal"
    shots["minute_float"] = shots["minute"] + shots["second"] / 60
    return shots


def shot_summary(shots):
    g = shots.groupby("team_name").agg(
        shots=("shot_statsbomb_xg", "count"),
        xg=("shot_statsbomb_xg", "sum"),
        goals=("is_goal", "sum"),
    )
    return g


def draw_shot_map(shots, team_a, team_b, ax):
    pitch = Pitch(pitch_type="statsbomb", pitch_color="#0e1117", line_color="#4b4c52")
    pitch.draw(ax=ax)
    for team, color in [(team_a, COLOR_A), (team_b, COLOR_B)]:
        team_shots = shots.loc[shots["team_name"] == team]
        non_goals = team_shots.loc[~team_shots["is_goal"]]
        goals = team_shots.loc[team_shots["is_goal"]]
        pitch.scatter(
            non_goals["x"], non_goals["y"], s=non_goals["shot_statsbomb_xg"] * 1200 + 40,
            color=color, edgecolors="white", alpha=0.6, ax=ax,
        )
        pitch.scatter(
            goals["x"], goals["y"], s=goals["shot_statsbomb_xg"] * 1200 + 100,
            color=color, edgecolors="white", marker="*", ax=ax, zorder=3,
        )


def draw_shot_timeline(shots, team_a, team_b, ax):
    a = shots.loc[shots["team_name"] == team_a]
    b = shots.loc[shots["team_name"] == team_b]

    for team_shots, color, sign in [(a, COLOR_A, 1), (b, COLOR_B, -1)]:
        y = sign * team_shots["shot_statsbomb_xg"]
        ax.vlines(team_shots["minute_float"], 0, y, color=color, alpha=0.5, linewidth=1.5)
        non_goals = team_shots.loc[~team_shots["is_goal"]]
        goals = team_shots.loc[team_shots["is_goal"]]
        ax.scatter(non_goals["minute_float"], sign * non_goals["shot_statsbomb_xg"], color=color, s=45, zorder=3)
        ax.scatter(
            goals["minute_float"], sign * goals["shot_statsbomb_xg"],
            color=color, marker="*", s=200, edgecolors="white", zorder=4,
        )

    ax.axhline(0, color="#888", linewidth=1, linestyle=":")
    y_max = shots["shot_statsbomb_xg"].max() * 1.15
    ax.set_ylim(-y_max, y_max)
    ax.set_xlabel("Minute")
    ax.set_yticks([])
    ax.text(0, y_max * 0.9, team_a, color=COLOR_A, fontsize=10, weight="bold")
    ax.text(0, -y_max * 0.9, team_b, color=COLOR_B, fontsize=10, weight="bold", va="top")
    ax.spines["top"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(False)


def render_match_report(match_id, team_a, team_b):
    shots = load_match_shots(match_id)
    summary = shot_summary(shots)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), gridspec_kw={"width_ratios": [1, 1.1]})
    fig.patch.set_alpha(0)
    draw_shot_map(shots, team_a, team_b, axes[0])
    axes[0].set_title("Shot map (size = xG, star = goal)", color="white", fontsize=10)
    draw_shot_timeline(shots, team_a, team_b, axes[1])
    axes[1].set_title("Shots by minute", fontsize=10)
    st.pyplot(fig)

    col1, col2 = st.columns(2)
    with col1:
        st.metric(f"{team_a}: xG (goals)", f"{summary.loc[team_a, 'xg']:.2f} ({int(summary.loc[team_a, 'goals'])})")
    with col2:
        st.metric(f"{team_b}: xG (goals)", f"{summary.loc[team_b, 'xg']:.2f} ({int(summary.loc[team_b, 'goals'])})")
    return summary


st.markdown("---")
st.header("1. The normal case: the story lines up")
st.markdown(
    """
    The most common way xG is used in the media is summarising a single match. Below is the 2015 UEFA Champions League Final again — Barcelona beat Juventus 3-1, and if you only read the final score you might wonder how close it really was.
    """
)
render_match_report(18242, "Barcelona", "Juventus")
st.markdown(
    """
    Here the xG map agrees with the scoreline: Barcelona generated more shots and more total chance quality, and converted more of them. The xG total and the goal total are telling the same story from two different angles — this is the case where reading an xG numbers is safe and uncontroversial.
    """
)

st.markdown("---")
st.header("2. Care in interpreting the numbers")
st.markdown(
    """
    It is tempting to treat that agreement as the rule rather than one possible outcome. It isn't simply the case that the team with the highest xG was the worthy winner of the match — and few games make that clearer than Argentina's opening match of the 2022 World Cup.

    Argentina were among the favourites; Saudi Arabia were 51st in the world rankings. Argentina won the underlying chance-creation battle by an enormous margin — and lost the match.
    """
)

arg_saudi_summary = render_match_report(3857300, "Argentina", "Saudi Arabia")

st.markdown(
    """
    Argentina out-shot Saudi Arabia five to one and racked up over **sixteen times** as much total xG — yet lost 2-1. Look closely at where that gap comes from, and the picture sharpens rather than blurs:

    - Messi scored the one clear, high-probability chance of the match (xG ≈ 0.78) from the penalty spot.
    - Argentina's *second*-best chance (xG ≈ 0.64, Tagliafico) was saved; their third-best (xG ≈ 0.33, Lisandro Martínez) was blocked. Convert either, and this is a routine Argentina win with the xG map to match.
    - Saudi Arabia had three shots all match, totalling barely 0.15 xG between them — and scored two of them. Al Shehri's near-post strike and Al Dawsari's swerving effort from outside the box were both low-probability, high-skill finishes that simply went in.
    """
)
term_tooltip(
    "Isn't a 2.5 vs 0.15 xG gap about as clear-cut as it gets?",
    """
    The size of the gap measures **chance creation**, and on that Argentina were dominant beyond dispute — the shot map above shows it plainly. What it doesn't measure is the outcome of any *individual* shot, which is exactly where a small number of high-variance events (a save, a block, two low-probability strikes finding the corner) can flip a match despite a lopsided underlying performance. The book's version of this same lesson uses a Bayern Munich vs Lyon women's Champions League qualifier (0.45 vs 1.68 xG, Bayern won 1-0) where two Lyon chances worth 0.7 combined xG — including a rebound the striker failed to control — accounted for nearly half of Lyon's total. Here the pattern is even sharper: Saudi Arabia's *entire* match xG came from three shots, two of which were their two goals.
    """,
)

st.markdown(
    """
    None of this means Saudi Arabia "should" have lost, or that the result was a fluke undeserving of the scoreline — they defended a back-breaking amount of pressure and took both of their real chances. It means the single match-level xG number, on its own, tells you about the balance of *play*, not about what was always going to happen on the day. A large xG gap is strong evidence a team created the better chances; it is not a claim about what the scoreline "should" have been once a handful of shots — each genuinely uncertain, however good the shot map makes them look in hindsight — have actually been taken.
    """
)

st.markdown("---")
st.header("3. When shots aren't independent")
st.markdown(
    """
    Every model on this page treats each shot as a fresh, isolated event: freeze the ball at the moment of contact, measure distance and angle, output a probability. Summing those probabilities across a match to get "team xG" is a valid estimate of a team's *expected total goals* — that's just linearity of expectation, and it holds whether or not the shots are independent. What it quietly stops being safe for is estimating *how likely the team was to score at all* from one passage of play, the moment two of those shots come from the same phase.

    Argentina's own match above has exactly this, seconds apart in the second half:
    """
)


@st.cache_data
def load_event_window(match_id, minute, second_range):
    parser = Sbopen()
    df_event, _, _, _ = parser.event(match_id)
    window = df_event.loc[(df_event["minute"] == minute) & df_event["second"].between(*second_range)]
    return window[["minute", "second", "type_name", "player_name", "outcome_name", "shot_statsbomb_xg"]]


scramble = load_event_window(3857300, 62, (46, 48))
st.dataframe(scramble, width="stretch", hide_index=True)

scramble_shots = scramble.loc[scramble["type_name"] == "Shot", "shot_statsbomb_xg"]
p_block, p_rebound = float(scramble_shots.iloc[0]), float(scramble_shots.iloc[1])
combined_xg = p_block + p_rebound
arg_total_xg = float(arg_saudi_summary.loc["Argentina", "xg"])

st.markdown(
    f"""
    Lisandro Martínez's shot is blocked; the loose ball falls straight back to Nicolás Tagliafico, who shoots again one second later. A geometry-only model has no way to know these are the same attack — it just sees two shots and assigns each one a probability as if it arrived out of a clear blue sky. Combined, this single scramble is worth **{combined_xg:.2f} xG**, or **{combined_xg / arg_total_xg * 100:.0f}%** of Argentina's entire match total, from two shots out of fifteen.
    """
)

prob_independent = 1 - (1 - p_block) * (1 - p_rebound)
col1, col2 = st.columns(2)
with col1:
    st.metric("P(≥1 goal), treated as 2 independent shots", f"{prob_independent:.0%}")
with col2:
    st.metric("P(≥1 goal), treated as 1 chance worth the combined xG", f"{combined_xg:.0%}")
st.markdown(
    f"""
    Those two numbers should worry you a little, and that's the point: the same {combined_xg:.2f} of chance quality implies a **{combined_xg:.0%}** probability of scoring if you treat it as one continuous chance, but only **{prob_independent:.0%}** once you split it into two "independent" shots and multiply through. Splitting a scramble into separate shot events doesn't just add noise — it mechanically *lowers* the probability the model assigns to the sequence overall, because $1-(1-p_1)(1-p_2) < p_1+p_2$ whenever both probabilities are positive. Which of the two numbers is closer to the truth is genuinely unclear — the keeper who saved Martínez's shot was still scrambling to his feet when Tagliafico's rebound arrived, which cuts against strict independence in the *attacker's* favour — but neither the "sum the shots" habit nor a match report's single total xG number captures the fact that the whole scramble was really one earlier decision (getting a body in front of the first shot) resolving twice.
    """
)
term_tooltip(
    "Why is 1 - (1-p₁)(1-p₂) always less than p₁ + p₂?",
    r"""
    Expand the left side: $1-(1-p_1)(1-p_2) = p_1 + p_2 - p_1 p_2$. That's exactly the sum minus the (positive) overlap term $p_1 p_2$ — the probability both shots would have scored, which the independent-events formula correctly avoids double-counting but which is invisible if you just add the raw xG values together instead. It's the same identity behind $P(A \cup B) = P(A) + P(B) - P(A \cap B)$.
    """,
)

st.markdown("---")
st.header("4. Monte Carlo: what a shot list actually implies")
st.markdown(
    """
    Adding up xG values gives a single number — Argentina's 2.49 — but that number is an *average*, not a prediction of what actually happens. A team that racks up 2.49 xG doesn't reliably score 2 or 3 goals; it scores some whole number of goals, with a real probability attached to every possible outcome including zero. Treating each of Argentina's 15 shots as its own independent coin flip (weighted by its own xG) and simulating the match thousands of times over turns that one aggregate number into the full distribution it was hiding.
    """
)

argentina_xg_list = load_match_shots(3857300)
argentina_xg_list = argentina_xg_list.loc[argentina_xg_list["team_name"] == "Argentina", "shot_statsbomb_xg"].to_numpy()

st.code(
    """
shot_xg = argentina_shots['shot_statsbomb_xg'].to_numpy()  # one probability per shot, e.g. 15 values summing to 2.49

rng = np.random.default_rng()
n_simulations = 20_000
simulated_goals = rng.binomial(1, shot_xg, size=(n_simulations, len(shot_xg))).sum(axis=1)
distribution = pd.Series(simulated_goals).value_counts(normalize=True).sort_index()
    """,
    language="python",
)

rng = np.random.default_rng(0)
N_SIMULATIONS = 20_000
simulated_goals = rng.binomial(1, argentina_xg_list, size=(N_SIMULATIONS, len(argentina_xg_list))).sum(axis=1)
sim_dist = pd.Series(simulated_goals).value_counts(normalize=True).sort_index()
sim_dist = sim_dist.reindex(range(int(sim_dist.index.max()) + 1), fill_value=0)

fig_mc, ax_mc = plt.subplots(figsize=(7, 4))
colors_mc = ["#e63946" if k == 1 else "#00c2ff" for k in sim_dist.index]
ax_mc.bar(sim_dist.index, sim_dist.values * 100, color=colors_mc)
ax_mc.set_xlabel("Goals scored")
ax_mc.set_ylabel("Probability (%)")
ax_mc.set_xticks(sim_dist.index)
ax_mc.spines["top"].set_visible(False)
ax_mc.spines["right"].set_visible(False)
st.pyplot(fig_mc)
st.caption(f"{N_SIMULATIONS:,} simulated matches from Argentina's real 15 shots. Red bar: what actually happened (1 goal).")

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Linear sum (\"expected goals\")", f"{argentina_xg_list.sum():.2f}")
with col2:
    st.metric("Most likely single outcome", f"{sim_dist.idxmax()} goals ({sim_dist.max() * 100:.0f}%)")
with col3:
    st.metric("P(0 goals)", f"{sim_dist.iloc[0] * 100:.1f}%")

st.markdown(
    f"""
    The "expected goals" figure of 2.49 was never actually a likely scoreline — scoring exactly 2 goals is the single most probable outcome at **{sim_dist.max() * 100:.0f}%**, but that still leaves a **{(1 - sim_dist.max()) * 100:.0f}%** chance of *something else*, spread across every other whole number including zero. What actually happened — 1 goal — was the second most likely outcome on its own, not some improbable tail event; it's the combination of Argentina landing there **and** Saudi Arabia converting two low-probability strikes of their own that makes the full result feel so much rarer than either half looks in isolation.
    """
)

st.markdown("---")
st.header("5. How many matches before you can trust it")
st.markdown(
    """
    Everything above is about a single match. Zoom out to a season, and a different question appears: after how many matches does a gap between goals and xG stop being noise and start being a real signal about the team? Working analysts use a rough rule of thumb:

    - **1-2 matches:** talk about the match itself — tactics, chances, individual moments — not what it means long-term. A single match's xG is still close to random.
    - **3-6 matches:** a gap between goals and xG is worth flagging, but only as a question to watch, not a conclusion.
    - **7-16 matches:** the most useful window. It's hard to sustain a lucky or unlucky streak this long by chance alone, so a persistent goals/xG gap here is a real finding worth investigating.
    - **16+ matches:** the sampling noise in xG and the sampling noise in actual goals become similar in size. From here on, prefer real goals over the xG table — xG is a model of reality, not reality itself.
    """
)

DATA_DIR = os.path.join(str(pathlib.Path(__file__).resolve().parent.parent), "data", "Wyscout")


@st.cache_data
def load_season_team_rates():
    events_path = os.path.join(DATA_DIR, "events_England.parquet")
    matches_path = os.path.join(DATA_DIR, "matches_England.json")
    teams_path = os.path.join(DATA_DIR, "teams.json")
    if not (os.path.exists(events_path) and os.path.exists(matches_path) and os.path.exists(teams_path)):
        return None

    events = pd.read_parquet(events_path)
    shots = events.loc[events["subEventName"] == "Shot"].copy()

    def tag_ids(tags):
        if len(tags) == 0:
            return set()
        return {int(x) for x in str(tags[0]).split(",") if x}

    shots["tag_ids"] = shots["tags"].apply(tag_ids)
    shots["Goal"] = shots["tag_ids"].apply(lambda s: 1 if 101 in s else 0)
    shots["X"] = (100 - shots["origin_x"]) * 105 / 100
    shots["C"] = (shots["origin_y"] - 50).abs() * 68 / 100
    shots["Distance"] = np.sqrt(shots["X"] ** 2 + shots["C"] ** 2)
    raw_angle = np.arctan(7.32 * shots["X"] / (shots["X"] ** 2 + shots["C"] ** 2 - (7.32 / 2) ** 2))
    shots["Angle"] = np.where(raw_angle > 0, raw_angle, raw_angle + np.pi)

    model = smf.glm("Goal ~ Distance + Angle", data=shots, family=sm.families.Binomial()).fit()
    shots["xG"] = model.predict(shots)

    with open(matches_path, encoding="utf-8") as f:
        matches = json.load(f)
    with open(teams_path, encoding="utf-8") as f:
        teams = json.load(f)
    team_names = {t["wyId"]: t["name"] for t in teams}
    match_date = {m["wyId"]: m["dateutc"] for m in matches}

    team_match = shots.groupby(["teamId", "matchId"]).agg(xG=("xG", "sum"), Goals=("Goal", "sum")).reset_index()
    team_match["date"] = team_match["matchId"].map(match_date)
    team_match = team_match.sort_values(["teamId", "date"])
    team_match["game_num"] = team_match.groupby("teamId").cumcount() + 1
    team_match["cum_xg"] = team_match.groupby("teamId")["xG"].cumsum()
    team_match["cum_goals"] = team_match.groupby("teamId")["Goals"].cumsum()
    team_match["rate_goals"] = team_match["cum_goals"] / team_match["game_num"]
    team_match["rate_xg"] = team_match["cum_xg"] / team_match["game_num"]
    team_match["team_name"] = team_match["teamId"].map(team_names)
    return team_match


season_rates = load_season_team_rates()

if season_rates is None:
    st.info("This section needs `data/Wyscout/events_England.parquet`, `matches_England.json` and `teams.json`.")
else:
    city = season_rates.loc[season_rates["team_name"] == "Manchester City"].sort_values("game_num")
    fig_rate, ax_rate = plt.subplots(figsize=(8, 4.5))
    ax_rate.plot(city["game_num"], city["rate_goals"] - city["rate_xg"], color="#00c2ff", linewidth=2)
    ax_rate.axhline(0, color="#888", linewidth=1, linestyle=":")
    for boundary, label in [(2, "2"), (6, "6"), (16, "16")]:
        ax_rate.axvline(boundary, color="#888", linewidth=1, linestyle="--", alpha=0.6)
        ax_rate.text(boundary, ax_rate.get_ylim()[1] * 0.92, label, ha="center", fontsize=8, color="#888")
    ax_rate.set_xlabel("Matches played")
    ax_rate.set_ylabel("Goals/game − xG/game")
    ax_rate.spines["top"].set_visible(False)
    ax_rate.spines["right"].set_visible(False)
    st.pyplot(fig_rate)
    st.caption("Manchester City, 2017/18 Premier League — the eventual 100-point 'Centurions' season. Dashed lines mark the 2, 6 and 16-match boundaries above.")

    row2 = city.loc[city["game_num"] == 2].iloc[0]
    row6 = city.loc[city["game_num"] == 6].iloc[0]
    row16 = city.loc[city["game_num"] == 16].iloc[0]
    row38 = city.loc[city["game_num"] == 38].iloc[0]

    st.markdown(
        f"""
        City's real season traces the rule of thumb almost exactly. After 2 matches they were actually *below* their model xG rate ({row2['rate_goals'] - row2['rate_xg']:.2f} goals/game) — reading anything into that would have pointed the wrong way entirely. By match 6 the gap had swung to {row6['rate_goals'] - row6['rate_xg']:.2f}, still early enough to be as much noise as signal. From match 16 ({row16['rate_goals'] - row16['rate_xg']:.2f} goals/game above their xG rate) through to the end of the season ({row38['rate_goals'] - row38['rate_xg']:.2f}), the gap barely moves — a stable, real signal that this squad simply finished chances at an elite rate all season, not a hot streak that was ever going to regress.
        """
    )

    st.markdown("The same over/under-performance pattern, measured at full-season level, across the rest of the league:")
    final_day = season_rates.loc[season_rates["game_num"] == 38].copy()
    display_table = pd.DataFrame(
        {
            "Team": final_day["team_name"],
            "Goals": final_day["cum_goals"].astype(int),
            "xG": final_day["cum_xg"].round(1),
            "Goals − xG": (final_day["cum_goals"] - final_day["cum_xg"]).round(1),
        }
    ).sort_values("Goals − xG", ascending=False).reset_index(drop=True)
    st.dataframe(display_table, width="stretch", hide_index=True)
    st.caption("Full 2017/18 Premier League season, all 38 matches per team — exactly the point at which the rule of thumb says to trust real goals over the model.")

st.markdown("---")
st.header("6. Do humans agree with the model?")
st.markdown(
    """
    It's tempting to treat xG as a wholesale replacement for watching football. It isn't, and the clearest evidence for that is how well a much simpler measure performs: a human judgement call.

    When Opta collects shot data, a trained human operator also tags whether they consider it a **Big Chance** — a judgement call, but one made consistently by trained observers watching the actual passage of play. David Sumpter fitted two separate logistic regression models on real Premier League data: one using *only* whether a shot was tagged a Big Chance, the other using a full geometric feature set (distance, angle, whether the attack was a fast break, whether it came from a corner, shot power, volley vs. clean strike, individual play vs. team move). The single-variable, purely human-judged model gave $p(\\text{goal}\\mid\\text{not Big Chance}) = 0.055$ and $p(\\text{goal}\\mid\\text{Big Chance}) = 0.388$, with a pseudo-$R^2$ of **0.159**. The much richer geometric model, with many more parameters, landed at almost exactly the same figure.

    In other words: on this test, a trained human eye was just as good as the statistical model at telling a good chance from a bad one. That isn't an argument against building the model — a model scales to every match in a league instantly, and removes one analyst's personal bias — but it's a useful check on how the two methods relate. The value of xG isn't that it sees something a good coach or scout can't; it's that it sees it everywhere, all the time, consistently.
    """
)
st.caption(
    "This course's local datasets don't include Opta's human-tagged Big Chance field, so this section is a discussion of the "
    "published result rather than a live rebuild. Jan Mullenberg's closer look at the comparison: "
    "https://www.tussendelinies.nl/expected-goals-uitgelegd/"
)

st.markdown("---")
st.header("Reading xG safely")
st.markdown(
    """
    A short, practical version of the two matches above:

    - **Trust the aggregate over a season.** A team's shot quality evens out over dozens of matches; over 90 minutes, a handful of shots is a small sample, and small samples are exactly where variance shows up.
    - **Check where the total came from.** A team's xG total dominated by one or two big chances (as with Saudi Arabia here, or Lyon in the book's example) is telling a much less certain story than the same total spread across many good chances (as with Barcelona above).
    - **Watch for shots from the same phase of play.** A block-then-rebound, or a save-then-follow-up, gets summed as two independent chances by every geometry-based model — Argentina's scramble above shows that can be well over a third of a team's entire match total from one continuous passage.
    - **A single total is an average, not a prediction.** 2.49 xG doesn't mean "2 or 3 goals" — it means a real spread of outcomes from 0 upward, and the Monte Carlo simulation above shows scoring zero was never as unlikely as the headline number makes it feel.
    - **Give it matches, not games.** 1-2 matches of xG is close to random; treat 7-16 as the window where a persistent gap becomes a real finding, and trust actual goals over xG from about 16 matches on.
    - **xG describes the chances created, not the result owed.** "Argentina were the better side" and "Saudi Arabia won" are both true statements about the same match — xG explains the first, not the second.
    """
)

st.markdown("---")
col1, col2 = st.columns(2)
with col1:
    if st.button("Back to Expected Goals (xG)"):
        st.switch_page("pages/02g_Expected_Goals.py")
with col2:
    if st.button("Next: Statistical Scouting"):
        st.switch_page("pages/03a_Statistical_Scouting.py")
