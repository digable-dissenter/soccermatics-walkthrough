import json
import os

import numpy as np
import pandas as pd
import streamlit as st

from utils.xt_model import DATA_DIR, parse_tag_ids


@st.cache_data(show_spinner="Computing real minutes played and on-pitch possession (first load only, then cached)...")
def load_minutes_and_possession():
    """Real per-player minutes played and on-pitch possession share for the 2017/18 season.

    Minutes come from matches_England.json's substitution records. Possession is the share of
    events, in the exact windows each player was on the pitch, that belonged to their own team.
    Returns a DataFrame indexed by playerId, or None if the data files are missing.
    """
    events_path = os.path.join(DATA_DIR, "events_England.parquet")
    matches_path = os.path.join(DATA_DIR, "matches_England.json")
    if not (os.path.exists(events_path) and os.path.exists(matches_path)):
        return None

    events = pd.read_parquet(events_path)
    events["tag_ids"] = events["tags"].apply(parse_tag_ids)
    with open(matches_path, encoding="utf-8") as f:
        matches = json.load(f)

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
    season_minutes = minutes_df.groupby("playerId")["minutes_played"].sum()

    relevant = events.loc[events["eventName"].isin(["Pass", "Duel"])].copy()
    no_contact = relevant["subEventName"].isin(["Air duel", "Ground defending duel", "Ground loose ball duel"]) & relevant["tag_ids"].apply(
        lambda s: 701 in s
    )
    relevant = relevant.loc[~no_contact]
    max_1h = events.loc[events["matchPeriod"] == "1H"].groupby("matchId")["eventSec"].max().rename("max_1h")
    relevant = relevant.merge(max_1h, on="matchId", how="left")
    relevant["abs_sec"] = np.where(relevant["matchPeriod"] == "2H", relevant["eventSec"] + relevant["max_1h"].fillna(0), relevant["eventSec"])

    possession_rows = []
    for match_id, grp in relevant.groupby("matchId"):
        grp = grp.sort_values("abs_sec")
        sec_arr, team_arr = grp["abs_sec"].to_numpy(), grp["teamId"].to_numpy()
        md = minutes_df.loc[minutes_df["matchId"] == match_id]
        if md.empty or len(sec_arr) == 0:
            continue
        teams = np.unique(team_arr)
        team_pos = {t: j for j, t in enumerate(teams)}
        cum = np.zeros((len(sec_arr), len(teams)))
        for j, t in enumerate(teams):
            cum[:, j] = np.cumsum(team_arr == t)
        lo = (md["minute_in"] * 60).to_numpy()
        hi = (md["minute_out"] * 60).to_numpy()
        i0 = np.searchsorted(sec_arr, lo)
        i1 = np.searchsorted(sec_arr, hi, side="right")
        for row, a, b in zip(md.itertuples(), i0, i1):
            if b <= a or row.teamId not in team_pos:
                continue
            j = team_pos[row.teamId]
            own = cum[b - 1, j] - (cum[a - 1, j] if a > 0 else 0)
            possession_rows.append((row.playerId, own / (b - a), row.minutes_played))
    poss_df = pd.DataFrame(possession_rows, columns=["playerId", "possession", "minutes_played"])
    poss_df["weighted"] = poss_df["possession"] * poss_df["minutes_played"]
    weight_sum = poss_df.groupby("playerId")["minutes_played"].sum()
    season_possession = poss_df.groupby("playerId")["weighted"].sum() / weight_sum

    return pd.DataFrame({"minutes_played": season_minutes, "possession": season_possession}).dropna()
