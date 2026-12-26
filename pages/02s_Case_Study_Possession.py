import json
import os
import pathlib

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from utils.glossary import term_tooltip

st.set_page_config(page_title="Case study: possession")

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

st.title("Case study: possession")

st.markdown(
    """
    Possession is one of the stats talked about most in football — flashed up at half-time, quoted by pundits, used as shorthand for which team is "on top." It's a natural one to put to the test: does having the ball for longer actually predict the scoreline?

    The honest answer is **it depends entirely on the competition** — and that dependence is itself the lesson. Below, two real, live-computed datasets from this course's local Wyscout data stand in for the book's original Champions League and Premier League comparison, plus a live worked example showing exactly *why* the relationship is so unstable.
    """
)

DATA_DIR = os.path.join(str(pathlib.Path(__file__).resolve().parent.parent), "data", "Wyscout")
TOUCH_EVENTS = ["Pass", "Duel", "Shot", "Free Kick", "Others on the ball"]


@st.cache_data
def load_json(filename):
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_events_parquet(filename):
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        return None
    return pd.read_parquet(path)


@st.cache_data
def load_events_json(filename):
    raw = load_json(filename)
    if raw is None:
        return None
    return pd.DataFrame(raw)


@st.cache_data
def load_team_names():
    teams = load_json("teams.json")
    if teams is None:
        return {}
    return {t["wyId"]: t["name"] for t in teams}


def possession_vs_goal_difference(events, matches):
    """One row per team-match: pass-share possession proxy vs. actual goal difference."""
    rows = []
    for m in matches:
        teams_data = m["teamsData"]
        ids = list(teams_data.keys())
        if len(ids) != 2:
            continue
        for team_id, opp_id in [(ids[0], ids[1]), (ids[1], ids[0])]:
            goals_for = teams_data[team_id]["score"] + teams_data[team_id].get("scoreET", 0)
            goals_against = teams_data[opp_id]["score"] + teams_data[opp_id].get("scoreET", 0)
            rows.append(
                {
                    "matchId": m["wyId"],
                    "teamId": int(team_id),
                    "goal_difference": goals_for - goals_against,
                }
            )
    match_df = pd.DataFrame(rows)

    passes = events.loc[events["eventName"] == "Pass"]
    pass_counts = passes.groupby(["matchId", "teamId"]).size().rename("n_passes").reset_index()

    merged = match_df.merge(pass_counts, on=["matchId", "teamId"], how="left").fillna({"n_passes": 0})
    merged["possession"] = merged["n_passes"] / merged.groupby("matchId")["n_passes"].transform("sum") * 100
    return merged


st.header("1. The illusion at the top of the game")
st.markdown(
    """
    Some teams — Barcelona and Bayern Munich among them — are renowned for dominating the ball. Plotting possession against match goal difference across a Champions League season, the pattern looks unmistakable: goal difference rises with possession, and Barcelona's matches (highlighted in red in the original chart) sit clustered in the top-right, dominating both the ball and the scoreline. Statistics seem to confirm the intuition: teams that hold the ball longer win more.

    The problem is that possession doesn't always predict matches. Barcelona lost only once in that Champions League campaign — a 2–0 away defeat to Atlético Madrid — in a match where their possession was the third-highest of the entire season. All that time on the ball, and they failed to score at all.

    This course's local data doesn't include that particular Champions League season, so the chart above can't be rebuilt live here. But the two competitions below — the 2017/18 Premier League and Euro 2016 — are both real, local Wyscout data, and they tell a very different story from the Champions League one.
    """
)

st.markdown("---")
st.header("2. Premier League 2017/18, live")
st.markdown(
    """
    Here, possession is approximated as each team's share of completed passing volume in a match — a solid live proxy for the officially reported time-of-possession stat. Each dot below is one team's performance in one match.
    """
)

pl_events = load_events_parquet("events_England.parquet")
pl_matches = load_json("matches_England.json")

if pl_events is None or pl_matches is None:
    st.info("This section needs `data/Wyscout/events_England.parquet` and `matches_England.json`.")
else:
    pl_df = possession_vs_goal_difference(pl_events, pl_matches)
    pl_corr = pl_df["possession"].corr(pl_df["goal_difference"])

    fig1, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.scatter(pl_df["possession"], pl_df["goal_difference"], color="#1f77b4", alpha=0.5, s=25)
    ax1.set_xlabel("Possession (%)")
    ax1.set_ylabel("Match goal difference")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    st.pyplot(fig1)
    st.caption(f"{len(pl_df):,} team-matches across the 2017/18 Premier League season.")

    st.metric("Correlation (possession vs. goal difference)", f"{pl_corr:.2f}")
    st.markdown(
        f"""
        A correlation of **{pl_corr:.2f}** is real but weak — a long way from the strong Champions League relationship described above. Leicester City's 2015-16 title, won on the third-lowest possession share in the division, is the extreme version of this same pattern: tactics and finishing quality can comfortably outweigh time on the ball.
        """
    )

st.markdown("---")
st.header("3. Euro 2016, live")
st.markdown(
    """
    International tournaments strip out a lot of the squad-depth and budget gap that inflates the Champions League relationship — every team here has qualified. The result is close to what the book found for this exact tournament: possession told you almost nothing about who was winning.
    """
)

euro_events = load_events_json("events_European_Championship.json")
euro_matches = load_json("matches_European_Championship.json")
team_names = load_team_names()

ICELAND_ID = next((tid for tid, name in team_names.items() if name == "Iceland"), None)

if euro_events is None or euro_matches is None:
    st.info("This section needs `data/Wyscout/events_European_Championship.json` and `matches_European_Championship.json`.")
else:
    euro_df = possession_vs_goal_difference(euro_events, euro_matches)
    euro_corr = euro_df["possession"].corr(euro_df["goal_difference"])

    others = euro_df.loc[euro_df["teamId"] != ICELAND_ID]
    iceland = euro_df.loc[euro_df["teamId"] == ICELAND_ID]

    fig2, ax2 = plt.subplots(figsize=(7, 4.5))
    ax2.scatter(others["possession"], others["goal_difference"], color="#1f77b4", alpha=0.5, s=25, label="Other teams")
    ax2.scatter(iceland["possession"], iceland["goal_difference"], color="#e4572e", s=45, zorder=3, label="Iceland")
    ax2.set_xlabel("Possession (%)")
    ax2.set_ylabel("Match goal difference")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False)
    st.pyplot(fig2)
    st.caption(f"{len(euro_df):,} team-matches across Euro 2016. Iceland highlighted in red.")

    st.metric("Correlation (possession vs. goal difference)", f"{euro_corr:.2f}")

    st.markdown("Averaged across the tournament, a few teams make the point especially clearly:")
    highlight_teams = {
        "Iceland": "Quarter-final",
        "Wales": "Semi-final",
        "Portugal": "Champions",
        "Spain": "Round of 16",
        "Germany": "Semi-final",
    }
    avg_possession = euro_df.groupby("teamId")["possession"].mean()
    summary_rows = []
    for team_name, stage in highlight_teams.items():
        team_id = next((tid for tid, name in team_names.items() if name == team_name), None)
        if team_id in avg_possession.index:
            summary_rows.append(
                {"Team": team_name, "Avg. possession": f"{avg_possession[team_id]:.1f}%", "Furthest stage": stage}
            )
    st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)
    st.markdown(
        """
        Iceland held the ball least of any team at the tournament and went out in the quarter-finals; Germany and Spain, the two highest-possession sides, went out earlier than Wales, who held the ball less than either of them. Portugal won the whole thing from a possession share barely above the tournament average.
        """
    )

st.markdown("---")
st.header("4. Using statistics to understand")
st.markdown(
    """
    It's tempting, seeing results like this, to conclude that maths isn't useful for studying football: *"Leicester City didn't try to keep the ball like Arsenal did, but they won the league — so much for stats."* That gets the argument backwards. There's a widespread **preconception** that possession predicts results, and it's the statistics above that expose the preconception as wrong.

    Once you know possession is a weak signal, Leicester's title, Iceland's run, and Wales's semi-final stop looking like anomalies statistics can't explain — they're exactly what you'd expect once tactics and finishing quality are allowed to matter more than time on the ball. It isn't the numbers themselves that explain football; it's using statistics correctly to understand what the numbers do and don't tell you.
    """
)

st.markdown("---")
st.header("5. Why the stat misleads: the game-state trap")
st.markdown(
    """
    Part of the reason possession is such a noisy predictor is that it runs backwards from how most people read it. A team that goes ahead often drops into a deeper, more compact shape to protect the lead, inviting the trailing team onto the ball. The trailing team ends up passing the ball around for long spells — not because they're dominating, but because the side that's winning is happy to let them.

    A single real match makes this concrete: England 1–2 Iceland, Euro 2016 round of 16 — still one of the biggest shocks in the tournament's history. England took an early lead from the penalty spot, Iceland equalised six minutes later and went 2-1 up before the half-hour mark, and the score never changed again.
    """
)

MATCH_ID = 1694433  # England vs Iceland, Euro 2016 round of 16


@st.cache_data
def load_game_state_breakdown(match_id):
    events = load_events_json("events_European_Championship.json")
    matches = load_json("matches_European_Championship.json")
    if events is None or matches is None:
        return None, None, None

    match = next(m for m in matches if m["wyId"] == match_id)
    teams_data = match["teamsData"]
    home_id = int(next(tid for tid, side in teams_data.items() if side["side"] == "home"))
    away_id = int(next(tid for tid, side in teams_data.items() if side["side"] == "away"))
    team_names_local = load_team_names()
    home_name, away_name = team_names_local[home_id], team_names_local[away_id]

    sub = events.loc[events["matchId"] == match_id].copy()
    period_order = {"1H": 0, "2H": 1, "E1": 2, "E2": 3}
    sub["period_ord"] = sub["matchPeriod"].map(period_order)
    sub = sub.sort_values(["period_ord", "eventSec"]).reset_index(drop=True)
    sub["t"] = list(zip(sub["period_ord"], sub["eventSec"]))

    def has_tag(tags, tag_id):
        return any(t.get("id") == tag_id for t in tags)

    sub["is_goal_tag"] = sub["tags"].apply(lambda ts: has_tag(ts, 101))
    is_shot_goal = sub["is_goal_tag"] & (sub["eventName"] == "Shot")
    is_penalty_goal = sub["is_goal_tag"] & (sub["subEventName"] == "Penalty")
    goals = sub.loc[is_shot_goal | is_penalty_goal].sort_values("t")

    # Build scoreline segments: each boundary is a goal, labelled with the home-away margin BEFORE it
    boundaries = [(0, 0.0)]
    margins = [0]
    home_score = away_score = 0
    for _, g in goals.iterrows():
        if g["teamId"] == home_id:
            home_score += 1
        else:
            away_score += 1
        boundaries.append(g["t"])
        margins.append(home_score - away_score)

    max_t = sub["t"].max()
    segment_rows = []
    for i, start in enumerate(boundaries):
        end = boundaries[i + 1] if i + 1 < len(boundaries) else max_t
        margin = margins[i]  # score margin in effect for this segment (0 = level, since margins[0] == 0)
        mask = (sub["t"] >= start) & (sub["t"] < end)
        seg = sub.loc[mask]
        touches = seg.loc[seg["eventName"].isin(TOUCH_EVENTS)]
        home_n = int((touches["teamId"] == home_id).sum())
        away_n = int((touches["teamId"] == away_id).sum())
        total = home_n + away_n
        if margin > 0:
            state = f"{home_name} leading"
        elif margin < 0:
            state = f"{away_name} leading"
        else:
            state = "Level"
        segment_rows.append(
            {
                "State": state,
                "From": f"{int(start[1] // 60)}:{int(start[1] % 60):02d}" if start[0] == 0 else "2nd half",
                f"{home_name} touch share": round(home_n / total * 100, 1) if total else None,
                "Touches in segment": total,
            }
        )

    return pd.DataFrame(segment_rows), home_name, away_name


segments_df, home_name, away_name = load_game_state_breakdown(MATCH_ID)

if segments_df is None:
    st.info("This section needs `data/Wyscout/events_European_Championship.json`.")
else:
    st.dataframe(segments_df, width="stretch", hide_index=True)
    st.caption(
        f"Each row is a distinct scoreline state, computed directly from the match's goal timestamps. "
        f"{home_name}'s share of on-ball touches ({home_name} + {away_name}) is shown for each state."
    )
    st.markdown(
        f"""
        {home_name} trailed 2-1 for the final ~72 minutes of the match — and over that entire stretch still had roughly the same touch share as their overall match average. Iceland won the game while comfortably conceding the majority of the ball throughout, which is exactly the mechanism described above: a defensively secure, leading (or in this case, only briefly-trailing-then-comfortable) team can happily let the opponent circulate possession in front of them.
        """
    )
    term_tooltip(
        "Why measure 'touch share' instead of raw pass count here?",
        """
        Passing volume alone rewards a team for completing lots of low-risk passes, which is precisely the pattern a leading team wants to *induce* in their opponent. Counting all on-ball touches (passes, duels, shots, free kicks, dribbles) in a fixed time window gives a fairer within-segment share, and — critically — the segments themselves are defined by the actual goal timeline, not by a fixed clock, so each row reflects a real, distinct game state rather than an arbitrary 15-minute bucket.
        """,
    )

st.markdown(
    """
    The general recipe, adaptable to any Wyscout event log:

    1. Sort a match's events chronologically (`matchPeriod`, then `eventSec`).
    2. Walk through them, incrementing a running score whenever an event carries goal tag `101` (from a `Shot` or `Free Kick` penalty).
    3. Between consecutive goals, everything belongs to one scoreline segment — label it `Leading`, `Trailing`, or `Level` from each team's perspective.
    4. Aggregate possession (or any other stat) **within segments**, not just as a single match-long average, before comparing teams.

    Filtering this way is what separates possession that's actively building an attack from possession that's just being handed over by a team defending a lead.
    """
)

st.markdown("---")
col1, col2 = st.columns(2)
with col1:
    if st.button("Back to Linear Regression"):
        st.switch_page("pages/02r_Linear_Regression.py")
with col2:
    if st.button("Next: Expected Goals (xG)"):
        st.switch_page("pages/02g_Expected_Goals.py")
