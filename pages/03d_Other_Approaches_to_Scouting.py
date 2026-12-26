import json
import os
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import streamlit as st

from utils.wyscout import fix_name

st.set_page_config(page_title="Other approaches to scouting")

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

st.title("Other approaches to scouting")

st.markdown(
    """
    Before spatial models — valuing an action by exactly where on the pitch it happens, the subject of the next lesson — football analytics went through two other approaches to rating players from raw data. Both are covered here with live rebuilds on this course's own 2017/18 Premier League data, and both come with a clear demonstration of why the field moved on from them.
    """
)

DATA_DIR = os.path.join(str(pathlib.Path(__file__).resolve().parent.parent), "data", "Wyscout")


def parse_tag_ids(tags):
    if len(tags) == 0:
        return set()
    out = set()
    for x in str(tags[0]).split(","):
        x = x.strip()
        if x.isdigit():
            out.add(int(x))
    return out


st.markdown("---")
st.header("1. Plus/minus models")
st.markdown(
    """
    The simplest way to rate a player without looking at a single one of their actions: track the rate at which their team scores and concedes while they're on the pitch, versus while they're not. [Plus/minus models](https://youtu.be/Qxy72wzNT_M?si=M4VJhyvWycVHP4e1), borrowed from basketball and hockey, are exactly this. [Garry Gelade and Lars Hvattum go deeper into the ranking theory behind it here](https://youtu.be/j5ybADC2gC4?si=1XP4SCJ99oRqinY4) — Garry passed away a few months after that talk, and is sorely missed by the analytics community.
    """
)


@st.cache_data(show_spinner="Building plus/minus ratings from real minutes and goal timestamps (first load only, then cached)...")
def load_plus_minus():
    events_path = os.path.join(DATA_DIR, "events_England.parquet")
    matches_path = os.path.join(DATA_DIR, "matches_England.json")
    players_path = os.path.join(DATA_DIR, "players.json")
    if not all(os.path.exists(p) for p in (events_path, matches_path, players_path)):
        return None

    events = pd.read_parquet(events_path)
    events["tag_ids"] = events["tags"].apply(parse_tag_ids)

    with open(matches_path, encoding="utf-8") as f:
        matches = json.load(f)
    with open(players_path, encoding="utf-8") as f:
        players = json.load(f)
    name_map = {p["wyId"]: fix_name(p["shortName"]) for p in players}

    minute_rows = []
    for m in matches:
        match_id = m["wyId"]
        for team_id_str, team_data in m["teamsData"].items():
            team_id = int(team_id_str)
            formation = team_data["formation"]
            lineup_ids = {p["playerId"] for p in formation["lineup"]}
            subs = formation.get("substitutions", [])
            subbed_off = {s["playerOut"]: s["minute"] for s in subs if isinstance(s, dict) and "playerOut" in s}
            subbed_on = {s["playerIn"]: s["minute"] for s in subs if isinstance(s, dict) and "playerIn" in s}
            for player_id in lineup_ids:
                minute_rows.append(
                    {"matchId": match_id, "teamId": team_id, "playerId": player_id, "minute_in": 0, "minute_out": subbed_off.get(player_id, 90)}
                )
            for player_id, minute_in in subbed_on.items():
                if player_id in lineup_ids:
                    continue
                minute_out = subbed_off.get(player_id, 90)
                if minute_out < minute_in:
                    minute_out = 90
                minute_rows.append({"matchId": match_id, "teamId": team_id, "playerId": player_id, "minute_in": minute_in, "minute_out": minute_out})
    minutes_df = pd.DataFrame(minute_rows)
    minutes_df["minutes_played"] = minutes_df["minute_out"] - minutes_df["minute_in"]

    is_goal = events["tag_ids"].apply(lambda s: 101 in s)
    is_shot_or_pen = (events["eventName"] == "Shot") | (events["subEventName"] == "Penalty")
    goals = events.loc[is_goal & is_shot_or_pen].copy()
    goals["minute"] = np.where(goals["matchPeriod"] == "1H", goals["eventSec"] / 60, 45 + goals["eventSec"] / 60)
    goals_small = goals[["matchId", "teamId", "minute"]].reset_index(drop=True)

    pm_rows = []
    for match_id, grp in minutes_df.groupby("matchId"):
        match_goals = goals_small.loc[goals_small["matchId"] == match_id]
        teams_in_match = grp["teamId"].unique()
        for row in grp.itertuples():
            opponents = [t for t in teams_in_match if t != row.teamId]
            opponent = opponents[0] if opponents else None
            if len(match_goals) == 0:
                gf = ga = 0
            else:
                window = match_goals.loc[(match_goals["minute"] >= row.minute_in) & (match_goals["minute"] < row.minute_out)]
                gf = (window["teamId"] == row.teamId).sum()
                ga = (window["teamId"] == opponent).sum() if opponent is not None else 0
            pm_rows.append((row.playerId, row.teamId, gf, ga, row.minutes_played))

    pm = pd.DataFrame(pm_rows, columns=["playerId", "teamId", "gf", "ga", "minutes"])
    season = pm.groupby("playerId").agg(gf=("gf", "sum"), ga=("ga", "sum"), minutes=("minutes", "sum"))
    season = season.loc[season["minutes"] >= 900]
    season["plus_minus"] = season["gf"] - season["ga"]
    season["pm_per90"] = season["plus_minus"] * 90 / season["minutes"]
    season["name"] = season.index.map(name_map)
    return season


plus_minus = load_plus_minus()

if plus_minus is None:
    st.info("This section needs `data/Wyscout/events_England.parquet`, `matches_England.json` and `players.json`.")
else:
    best = plus_minus.sort_values("pm_per90", ascending=False).head(10)[["name", "gf", "ga", "pm_per90"]].round({"pm_per90": 2})
    best.columns = ["Player", "Goals for (on pitch)", "Goals against (on pitch)", "Plus/minus per 90"]
    st.dataframe(best, width="stretch", hide_index=True)
    st.caption("2017/18 Premier League, 900+ minutes played, computed from this course's own substitution and goal-timestamp data.")

    st.markdown(
        """
        This isn't ten different players from ten different clubs — it's essentially the entire Manchester City squad from their record-breaking, 100-point title season. That's the well-known problem with plus/minus in a low-scoring team sport: it can't separate "this player is individually excellent" from "this player's ten teammates are excellent." A squad player who came on for the final 20 minutes of City blowouts all season would show up here looking like a world-beater, for reasons that have nothing to do with anything they personally did.
        """
    )

st.markdown("---")
st.header("2. The Premier League Performance Index")
st.markdown(
    """
    A more deliberate approach, developed by Ian McHale and Philip Scarf: fit a statistical model of how different actions — passing, tackling, crossing, dribbling, blocking, clearing, and cards shown — predict shots created, either for the team performing them or against the team conceding them. The fitted coefficient on each action is then its estimated *value*, in shots created, and summing a player's own actions weighted by these coefficients gives a season-long index. On Premier League data from 2003-06, the original study found crosses worth roughly 10 standard passes in shot-creation terms, and a red card equivalent to giving away 41 interceptions.

    Refitting the same idea live on this course's own 2017/18 data:
    """
)


@st.cache_data(show_spinner="Fitting the performance-index regression on 2017/18 match data (first load only, then cached)...")
def load_performance_index():
    events_path = os.path.join(DATA_DIR, "events_England.parquet")
    players_path = os.path.join(DATA_DIR, "players.json")
    if not all(os.path.exists(p) for p in (events_path, players_path)):
        return None, None

    events = pd.read_parquet(events_path)
    events["tag_ids"] = events["tags"].apply(parse_tag_ids)

    with open(players_path, encoding="utf-8") as f:
        players = json.load(f)
    name_map = {p["wyId"]: fix_name(p["shortName"]) for p in players}
    role_map = {p["wyId"]: p["role"]["name"] for p in players}
    valid_ids = set(name_map.keys())

    crosses = events.loc[(events["subEventName"] == "Cross") & events["tag_ids"].apply(lambda s: 1801 in s)]
    dribbles = events.loc[(events["subEventName"] == "Ground attacking duel") & events["tag_ids"].apply(lambda s: 703 in s)]
    passes_acc = events.loc[(events["eventName"] == "Pass") & events["tag_ids"].apply(lambda s: 1801 in s)]
    interceptions = events.loc[events["tag_ids"].apply(lambda s: 1401 in s)]
    yellows = events.loc[events["tag_ids"].apply(lambda s: 1702 in s)]
    reds = events.loc[events["tag_ids"].apply(lambda s: 1701 in s or 1703 in s)]
    tackle_attempts = events.loc[events["subEventName"] == "Ground defending duel"]
    tackle_wins = tackle_attempts.loc[tackle_attempts["tag_ids"].apply(lambda s: 703 in s)]
    shots = events.loc[events["eventName"] == "Shot"]

    def by_team_match(df, name):
        return df.groupby(["matchId", "teamId"]).size().rename(name)

    team_match = events[["matchId", "teamId"]].drop_duplicates().set_index(["matchId", "teamId"])
    for df, name in [
        (crosses, "crosses"), (dribbles, "dribbles"), (passes_acc, "passes"), (interceptions, "interceptions"),
        (yellows, "yellows"), (reds, "reds"), (tackle_attempts, "tackle_attempts"), (tackle_wins, "tackle_wins"), (shots, "shots"),
    ]:
        team_match = team_match.join(by_team_match(df, name), how="left")
    team_match = team_match.fillna(0).reset_index()
    team_match["tackle_win_ratio"] = np.where(
        team_match["tackle_attempts"] > 0, team_match["tackle_wins"] / team_match["tackle_attempts"], 0
    )

    opponent = team_match[["matchId", "teamId", "interceptions", "yellows", "reds", "tackle_win_ratio"]].copy()
    opponent.columns = ["matchId", "opp_teamId", "opp_interceptions", "opp_yellows", "opp_reds", "opp_tackle_win_ratio"]
    merged = team_match.merge(opponent, on="matchId")
    merged = merged.loc[merged["teamId"] != merged["opp_teamId"]]

    model = smf.ols(
        "shots ~ crosses + dribbles + passes + opp_interceptions + opp_yellows + opp_reds + opp_tackle_win_ratio", data=merged
    ).fit()

    player_stats = pd.DataFrame(
        {
            "crosses": crosses.groupby("playerId").size(),
            "dribbles": dribbles.groupby("playerId").size(),
            "passes": passes_acc.groupby("playerId").size(),
            "interceptions": interceptions.groupby("playerId").size(),
            "yellows": yellows.groupby("playerId").size(),
            "reds": reds.groupby("playerId").size(),
        }
    ).fillna(0)
    player_stats = player_stats.loc[player_stats.index.isin(valid_ids)]

    b = model.params
    player_stats["index"] = (
        player_stats["crosses"] * b["crosses"]
        + player_stats["dribbles"] * b["dribbles"]
        + player_stats["passes"] * b["passes"]
        + player_stats["interceptions"] * abs(b["opp_interceptions"])
        - player_stats["yellows"] * abs(b["opp_yellows"])
        - player_stats["reds"] * abs(b["opp_reds"])
    )
    player_stats["name"] = player_stats.index.map(name_map)
    player_stats["role"] = player_stats.index.map(role_map)
    return model, player_stats


perf_model, perf_table = load_performance_index()

if perf_model is None:
    st.info("This section needs `data/Wyscout/events_England.parquet` and `players.json`.")
else:
    coef_df = pd.DataFrame({"Variable": perf_model.params.index, "Coef.": perf_model.params.values, "p-value": perf_model.pvalues.values})
    coef_df = coef_df.loc[coef_df["Variable"] != "Intercept"]
    st.dataframe(coef_df.round(4), width="stretch", hide_index=True)

    b = perf_model.params
    st.markdown(f"On this data, one successful cross is worth roughly **{b['crosses'] / b['passes']:.0f} standard passes** in shot-creation terms — the same shape of result as the original study, even if the exact multiple differs.")

    ranked = perf_table.sort_values("index", ascending=False).reset_index(drop=True)
    ranked.index = ranked.index + 1
    top10 = ranked[["name", "role", "index"]].head(10).round({"index": 1})
    top10.columns = ["Player", "Position", "Index"]
    st.dataframe(top10, width="stretch")

    kane_rank = ranked.loc[ranked["name"].str.contains("Kane", na=False)].index[0] if not ranked.loc[ranked["name"].str.contains("Kane", na=False)].empty else None
    salah_rank = ranked.loc[ranked["name"].str.contains("Salah", na=False)].index[0] if not ranked.loc[ranked["name"].str.contains("Salah", na=False)].empty else None

    role_avg = perf_table.groupby("role")["index"].mean().sort_values(ascending=False)

    st.markdown(
        f"""
        No goalkeeper tops this particular rebuild — the original study's famous surprise, Fulham's Mark Schwarzer finishing top of the whole league, doesn't repeat here with this feature set and season. That's worth sitting with rather than glossing over: a weighted-count index like this is sensitive to exactly which actions are included and how heavily each is weighted, and a different (if closely related) specification produces a genuinely different top of the table.

        But the underlying problem the book describes is still visible, just in a different shape. Harry Kane — the league's top scorer that season — ranks **#{kane_rank}**; Mohamed Salah, who would break the Premier League's combined goals-and-assists record the following year, ranks **#{salah_rank}**. Both sit behind a string of creative midfielders and defensive full-backs. The index rewards the buildup actions that *lead to* a shot — crosses, dribbles, passes, defensive actions that deny the opponent one — but gives a striker no credit at all for the one thing that actually makes an elite striker elite: converting the chance. Averaged by position, {role_avg.index[0]}s score highest ({role_avg.iloc[0]:.1f}) and {role_avg.index[-1]}s lowest ({role_avg.iloc[-1]:.1f}) — a real positional skew, just not the exact one the book's version produced.
        """
    )

    st.subheader("Fixing the comparison: position-adjusted Z-scores")
    st.markdown(
        "Comparing every position on one raw scale is exactly what produces the skew above. Converting each player's index into a Z-score *within their own position* — how many standard deviations above or below their positional peers — puts forwards, midfielders, defenders and goalkeepers back on a level footing:"
    )
    perf_table["pos_mean"] = perf_table.groupby("role")["index"].transform("mean")
    perf_table["pos_std"] = perf_table.groupby("role")["index"].transform("std")
    perf_table["z_score"] = (perf_table["index"] - perf_table["pos_mean"]) / perf_table["pos_std"]
    z_ranked = perf_table.sort_values("z_score", ascending=False).reset_index(drop=True)
    z_ranked.index = z_ranked.index + 1
    z_top = z_ranked[["name", "role", "z_score"]].head(10).round({"z_score": 2})
    z_top.columns = ["Player", "Position", "Z-score vs. own position"]
    st.dataframe(z_top, width="stretch")
    st.caption("Positive Z-score = standard deviations above the average player in the same position, not the whole league.")

st.markdown("---")
st.markdown(
    """
    Both approaches on this page share the same underlying weakness: they treat every pass, cross or tackle as identical, regardless of where on the pitch it happened. A pass rolled sideways between two centre-backs under no pressure gets exactly the same credit as a line-breaking ball into the box. That's precisely the gap the next lesson closes — valuing an action by *where* it happens and what it changes about the team's chances of scoring, rather than by treating a raw count of actions as if it were the whole story.
    """
)

st.markdown("---")
col1, col2 = st.columns(2)
with col1:
    if st.button("Back to Case study: Spreadsheet Scouting"):
        st.switch_page("pages/03c_Case_Study_Spreadsheet_Scouting.py")
with col2:
    if st.button("Next: Expected Threat (xT)"):
        st.switch_page("pages/04a_Expected_Threat.py")
