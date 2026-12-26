import json
import os
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import streamlit as st
from mplsoccer import PyPizza

from utils.wyscout import fix_name

st.set_page_config(page_title="Radar plots")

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

st.title("Radar plots")

st.markdown(
    """
    The Statistical Scouting page laid out the two fixes a raw stat needs before it's useful: context (measure the right thing) and comparison (against the right peer group). This page goes step by step through actually building the result — a real percentile radar, computed live from this course's own data, for the same player the book uses as its example: Mohamed Salah's 2017/18 season.
    """
)
if st.button("Back to Statistical Scouting"):
    st.switch_page("pages/03a_Statistical_Scouting.py")

DATA_DIR = os.path.join(str(pathlib.Path(__file__).resolve().parent.parent), "data", "Wyscout")


def ordinal(n):
    n = int(round(n))
    if 11 <= (n % 100) <= 13:
        return f"{n}th"
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th') }"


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
st.header("1. Building a real percentile radar")
st.markdown(
    """
    Put the two fixes together — sensible, context-aware metrics, compared against the right peer group — and the natural visual is a radar: one axis per metric, each scaled to the player's percentile among others in the same position and league. Built live below, with **real minutes played**, computed directly from this course's own substitution data rather than an external file.
    """
)


@st.cache_data(show_spinner="Building the full 2017/18 Premier League scouting dataset — minutes, xG, receptions, possession (first load only, then cached)...")
def load_scouting_dataset():
    events_path = os.path.join(DATA_DIR, "events_England.parquet")
    matches_path = os.path.join(DATA_DIR, "matches_England.json")
    players_path = os.path.join(DATA_DIR, "players.json")
    if not (os.path.exists(events_path) and os.path.exists(matches_path) and os.path.exists(players_path)):
        return None

    events = pd.read_parquet(events_path)
    events["tag_ids"] = events["tags"].apply(parse_tag_ids)

    with open(matches_path, encoding="utf-8") as f:
        matches = json.load(f)
    with open(players_path, encoding="utf-8") as f:
        players = json.load(f)
    role_map = {p["wyId"]: p["role"]["name"] for p in players}
    name_map = {p["wyId"]: fix_name(p["shortName"]) for p in players}

    # --- Minutes played, from real lineup + substitution data ---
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
    season_minutes = minutes_df.groupby("playerId")["minutes_played"].sum().rename("minutes_played")

    # --- xG, fit separately for headers vs everything else ---
    shots = events.loc[events["subEventName"] == "Shot"].copy()
    shots["X"] = (100 - shots["origin_x"]) * 105 / 100
    shots["C"] = (shots["origin_y"] - 50).abs() * 68 / 100
    shots["Distance"] = np.sqrt(shots["X"] ** 2 + shots["C"] ** 2)
    raw_angle = np.arctan(7.32 * shots["X"] / (shots["X"] ** 2 + shots["C"] ** 2 - (7.32 / 2) ** 2))
    shots["Angle"] = np.where(raw_angle > 0, raw_angle, raw_angle + np.pi)
    shots["Goal"] = shots["tag_ids"].apply(lambda s: 1 if 101 in s else 0)
    shots["is_header"] = shots["tag_ids"].apply(lambda s: 403 in s)

    headers, non_headers = shots.loc[shots["is_header"]].copy(), shots.loc[~shots["is_header"]].copy()
    header_model = smf.glm("Goal ~ Distance + Angle", data=headers, family=sm.families.Binomial()).fit()
    non_header_model = smf.glm("Goal ~ Distance + Angle", data=non_headers, family=sm.families.Binomial()).fit()
    headers["xG"] = header_model.predict(headers)
    non_headers["xG"] = non_header_model.predict(non_headers)
    shots_with_xg = pd.concat([headers, non_headers])

    npg = shots_with_xg.groupby("playerId")["Goal"].sum().rename("npg")
    npxg = shots_with_xg.groupby("playerId")["xG"].sum().rename("npxg")

    # --- Final-third passes AND receptions, via the next-event shift trick ---
    events_sorted = events.sort_values(["matchId", "matchPeriod", "eventSec"]).reset_index(drop=True)
    events_sorted["next_player_id"] = events_sorted.groupby("matchId")["playerId"].shift(-1)
    passes = events_sorted.loc[events_sorted["eventName"] == "Pass"].copy()
    passes["accurate"] = passes["tag_ids"].apply(lambda s: 1801 in s)
    final_third_all = passes.loc[(passes["accurate"]) & (passes["dest_x"] >= 66.7)]
    final_third_passes = final_third_all.groupby("playerId").size().rename("final_third_passes")
    final_third_receptions = final_third_all.groupby("next_player_id").size().rename("final_third_receptions")
    final_third_receptions = final_third_receptions.loc[final_third_receptions.index.notna()]
    final_third_receptions.index = final_third_receptions.index.astype(int)

    assists = passes.loc[passes["tag_ids"].apply(lambda s: 301 in s)].groupby("playerId").size().rename("assists")
    key_passes = passes.loc[passes["tag_ids"].apply(lambda s: 302 in s)].groupby("playerId").size().rename("key_passes")
    smart_passes = events.loc[
        (events["subEventName"] == "Smart pass") & events["tag_ids"].apply(lambda s: 1801 in s)
    ].groupby("playerId").size().rename("smart_passes")

    aerial = events.loc[events["subEventName"] == "Air duel"]
    aerial_won = aerial.loc[aerial["tag_ids"].apply(lambda s: 1801 in s)].groupby("playerId").size().rename("aerial_won")
    ground_att = events.loc[events["subEventName"] == "Ground attacking duel"]
    ground_won = ground_att.loc[ground_att["tag_ids"].apply(lambda s: 1801 in s)].groupby("playerId").size().rename("ground_duels_won")

    # --- Possession while actually on the pitch, per appearance, then season-weighted ---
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
        for row in minutes_df.loc[minutes_df["matchId"] == match_id].itertuples():
            lo, hi = row.minute_in * 60, row.minute_out * 60
            i0, i1 = np.searchsorted(sec_arr, lo), np.searchsorted(sec_arr, hi, side="right")
            window = team_arr[i0:i1]
            if len(window) > 0:
                possession_rows.append((row.playerId, (window == row.teamId).sum() / len(window), row.minutes_played))
    poss_df = pd.DataFrame(possession_rows, columns=["playerId", "possession", "minutes_played"])
    poss_df["weighted"] = poss_df["possession"] * poss_df["minutes_played"]
    weight_sum = poss_df.groupby("playerId")["minutes_played"].sum()
    season_possession = (poss_df.groupby("playerId")["weighted"].sum() / weight_sum).rename("possession")

    table = pd.concat(
        [npg, npxg, assists, key_passes, smart_passes, final_third_passes, final_third_receptions, ground_won, aerial_won, season_minutes, season_possession],
        axis=1,
    ).fillna(0)
    table["role"] = table.index.map(role_map)
    table["name"] = table.index.map(name_map)
    table = table.loc[table["minutes_played"] >= 400]
    return table


METRICS = [
    ("npxg", "non-penalty Expected Goals"),
    ("npg", "non-penalty Goals"),
    ("assists", "Assists"),
    ("key_passes", "Key Passes"),
    ("smart_passes", "Smart Passes"),
    ("final_third_passes", "Passes Ending in Final Third"),
    ("final_third_receptions", "Passes Received in Final Third"),
    ("ground_duels_won", "Offensive Ground Duels Won"),
    ("aerial_won", "Air Duels Won"),
]
SLICE_COLORS = ["#3b82f6"] * 2 + ["#22c55e"] * 5 + ["#ef4444"] * 2


def draw_pizza(values, alt_text_values, title, subtitle):
    baker = PyPizza(
        params=[label for _, label in METRICS],
        background_color="#0e1117",
        straight_line_color="#4b4c52",
        last_circle_color="#4b4c52",
        other_circle_color="#4b4c52",
    )
    fig, ax = baker.make_pizza(
        values,
        alt_text_values=alt_text_values,
        figsize=(9, 9.5),
        param_location=110,
        slice_colors=SLICE_COLORS,
        value_colors=["white"] * len(METRICS),
        value_bck_colors=SLICE_COLORS,
        kwargs_slices=dict(edgecolor="#0e1117", zorder=2, linewidth=1),
        kwargs_params=dict(color="white", fontsize=10, va="center"),
        kwargs_values=dict(color="white", fontsize=10, bbox=dict(edgecolor="#0e1117", boxstyle="round,pad=0.2", lw=1)),
    )
    fig.patch.set_alpha(0)
    fig.text(0.515, 0.975, title, size=15, ha="center", color="white")
    fig.text(0.515, 0.955, subtitle, size=12, ha="center", color="#aaa")
    return fig


scouting_table = load_scouting_dataset()

if scouting_table is None:
    st.info("This section needs `data/Wyscout/events_England.parquet`, `matches_England.json` and `players.json`.")
else:
    forwards = scouting_table.loc[scouting_table["role"] == "Forward"].copy()
    for col, _ in METRICS:
        forwards[f"{col}_p90"] = forwards[col] * 90 / forwards["minutes_played"]

    salah_rows = forwards.loc[forwards["name"].str.contains("Salah", na=False)]
    if salah_rows.empty:
        st.info("Salah not found in this dataset.")
    else:
        salah = salah_rows.iloc[0]
        raw_values = [round(salah[f"{col}_p90"], 2) for col, _ in METRICS]
        percentiles = [int((forwards[f"{col}_p90"] <= salah[f"{col}_p90"]).mean() * 100) for col, _ in METRICS]

        fig_pizza = draw_pizza(percentiles, [str(v) for v in raw_values], "Mohamed Salah per 90 - Liverpool FC", "Premier League | Season 2017-18")
        st.pyplot(fig_pizza)
        st.caption(
            f"Slice size = percentile rank vs. {len(forwards)} Premier League forwards (400+ minutes); the number in each box is Salah's real per-90 value. "
            f"Minutes played ({salah['minutes_played']:.0f}) computed from this course's own substitution data — no external file needed."
        )

        st.markdown(
            f"""
            Salah's shape tells a specific story: **{ordinal(percentiles[1])}** percentile for non-penalty goals and **{ordinal(percentiles[0])}** for the chances behind them — genuinely elite finishing volume, not a lucky spike — alongside real creative output ({ordinal(percentiles[3])} for key passes, {ordinal(percentiles[4])} for smart passes, {ordinal(percentiles[6])} for receiving the ball in the final third). The one visibly weak spoke is aerial duels won, at only the **{ordinal(percentiles[8])}** percentile — unsurprising for a quick, low-centre-of-gravity winger, and exactly the kind of context a raw "duels won" count on its own would never surface.
            """
        )

st.markdown("---")
st.header("2. Possession adjustment")
st.markdown(
    """
    Liverpool dominated the ball in most matches that season, which means Salah's raw per-90 numbers above are partly inflated by simply getting more opportunities to touch it. The book's fix adjusts for the ball possession *specifically during the minutes each player was actually on the pitch* — not a season-wide team average — computed here directly from real substitution timing and match events:
    """
)
st.latex(r"\text{Adjusted metric} = \frac{\text{raw count}}{\text{possession while on pitch}} \times \frac{90}{\text{minutes played}}")

if scouting_table is not None and not salah_rows.empty:
    forwards_adj = forwards.copy()
    for col, _ in METRICS:
        forwards_adj[f"{col}_adj"] = forwards_adj[col] / forwards_adj["possession"] * 90 / forwards_adj["minutes_played"]

    salah_adj = forwards_adj.loc[forwards_adj["name"].str.contains("Salah", na=False)].iloc[0]
    adj_percentiles = [int((forwards_adj[f"{col}_adj"] <= salah_adj[f"{col}_adj"]).mean() * 100) for col, _ in METRICS]

    fig_pizza_adj = draw_pizza(
        adj_percentiles, [str(p) for p in adj_percentiles],
        "Mohamed Salah per 90 (possession adjusted) - Liverpool FC", "Percentile Rank vs Premier League Forwards | Season 2017-18",
    )
    st.pyplot(fig_pizza_adj)
    st.caption(f"Salah's own on-pitch possession this season, weighted across all his appearances: {salah['possession'] * 100:.0f}%. Labels here are percentiles on both counts, since the adjusted values themselves aren't directly meaningful numbers on their own.")

    st.markdown(
        f"""
        The shift runs the opposite way from what you might expect. Salah's own on-pitch possession that season — **{salah['possession'] * 100:.0f}%** — is well above the average across Premier League forwards, so dividing his raw counts by his own (relatively high) possession share pulls several of his percentiles *down*, not up: **ground duels won** falls from the {ordinal(percentiles[7])} percentile to the **{ordinal(adj_percentiles[7])}**, **key passes** from the {ordinal(percentiles[3])} to the **{ordinal(adj_percentiles[3])}**, **assists** from the {ordinal(percentiles[2])} to the **{ordinal(adj_percentiles[2])}**. The one metric that actually improves is **non-penalty xG**, {ordinal(percentiles[0])} to **{ordinal(adj_percentiles[0])}** — his shot volume holds up even once some of Liverpool's general territorial advantage is corrected out.

        Possession adjustment isn't a one-directional flattery machine. For a player already at a dominant, high-possession side, it can just as easily reveal that part of the raw output was down to circumstance — more time on the ball, more chances to rack up an assist or a key pass — rather than pure individual output. The correction only inflates players at the *other* end: forwards who touched the ball less often purely because their team had less of it.
        """
    )

st.markdown("---")
st.header("3. Radar vs. bar chart")
st.markdown(
    """
    Radars (and pizza plots, which are the same idea) are popular because they give a player an instantly recognisable visual "shape." They also distort: the eye reads the *area* each slice covers, but area scales with the square of the percentile, so a cluster of 90th-percentile slices looks disproportionately more dominant than a cluster of 70th-percentile ones. A percentile **bar chart** — the same numbers, laid out linearly against a league-median line — doesn't have that problem. Same two Salah profiles as above, side by side:
    """
)

if scouting_table is not None and not salah_rows.empty:
    bar_df = pd.DataFrame({"Metric": [label for _, label in METRICS], "Unadjusted": percentiles, "Possession-adjusted": adj_percentiles})
    fig_bar, ax_bar = plt.subplots(figsize=(8, 4.5))
    y_pos = np.arange(len(bar_df))
    ax_bar.barh(y_pos - 0.2, bar_df["Unadjusted"], height=0.4, color="#00c2ff", label="Unadjusted")
    ax_bar.barh(y_pos + 0.2, bar_df["Possession-adjusted"], height=0.4, color="#ff4b4b", label="Possession-adjusted")
    ax_bar.axvline(50, color="#888", linewidth=1, linestyle=":")
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(bar_df["Metric"])
    ax_bar.set_xlim(0, 100)
    ax_bar.set_xlabel("Percentile among Premier League forwards")
    ax_bar.invert_yaxis()
    ax_bar.legend(frameon=False, loc="lower right")
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    st.pyplot(fig_bar)
    bar_df["Shift"] = bar_df["Possession-adjusted"] - bar_df["Unadjusted"]
    biggest_mover = bar_df.loc[bar_df["Shift"].abs().idxmax()]
    st.caption(
        f"The dotted line marks the league median (50th percentile). **{biggest_mover['Metric']}** moves the most under adjustment "
        f"({ordinal(biggest_mover['Unadjusted'])} → {ordinal(biggest_mover['Possession-adjusted'])}) — volume-driven passing and duel counts are exactly "
        "what a high-possession team inflates most; shooting and receiving metrics barely move."
    )

st.markdown("---")
col1, col2 = st.columns(2)
with col1:
    if st.button("Back to Statistical Scouting", key="back_bottom"):
        st.switch_page("pages/03a_Statistical_Scouting.py")
with col2:
    if st.button("Next: Case study — Spreadsheet Scouting"):
        st.switch_page("pages/03c_Case_Study_Spreadsheet_Scouting.py")
