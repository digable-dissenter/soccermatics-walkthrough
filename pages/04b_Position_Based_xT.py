import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from mplsoccer import Pitch

from utils.minutes import load_minutes_and_possession
from utils.wyscout import fix_name
from utils.xt_model import DATA_DIR, N_COLS, N_ITERATIONS, N_ROWS, cellify, load_xt_grid, parse_tag_ids

st.set_page_config(page_title="Building a position-based xT model")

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

st.title("Building a position-based xT model")

st.markdown(
    """
    Sarah Rudd's five-state Midfield/Wing/Box example on the previous page makes the underlying Markov chain idea concrete, but it's a toy — five states, hand-picked transition probabilities, not measured from data. This page builds the real thing: a full position-based xT model, fit live on this course's own 2017/18 Premier League event data, with the pitch divided into dozens of cells rather than three zones.

    The name **Expected Threat (xT)** itself, and the grid-based method this page implements, comes from Karun Singh, who introduced it to the public analytics community in a 2018 blog post — still one of the clearest practical write-ups of the idea available. [Read the original post](https://karun.in/blog/expected-threat.html), and [watch a walkthrough of it here](https://youtu.be/e1hwwEyxZKc?si=S-4kH2xw3ATZIO89). Working through Singh's post directly, alongside this live rebuild, is worth doing.
    """
)
if st.button("Back to Expected Threat (xT)"):
    st.switch_page("pages/04a_Expected_Threat.py")

st.markdown("---")
st.header("1. From five states to a grid")
st.markdown(
    f"""
    The same three ingredients from the toy example, generalised from 3 active states to a {N_COLS}×{N_ROWS} grid of {N_COLS * N_ROWS} cells covering the whole pitch:

    - **Shot probability** — for each cell, what fraction of the actions from there are shots rather than passes.
    - **Goal probability** — for each cell, what fraction of the shots taken from there actually score (the empirical conversion rate — this is xG's own grandparent).
    - **A transition matrix** — for every successful pass, which cell it started in and which cell it ended in, giving the probability of moving from any one cell to any other.

    "Pass" here means specifically a simple pass, high pass, headed pass, smart pass or cross — Wyscout doesn't reliably distinguish a dribble from any other ground duel, so dribbles are left out entirely, matching how this course's source material handles the same limitation. Passes that ran straight out of play are dropped too, since a pass that never reached a teammate shouldn't count as "moving the ball" anywhere.

    With that many active states, the closed-form matrix inversion from the previous page becomes impractical — the equivalent of $(I-Q)^{{-1}}$ for a {N_COLS * N_ROWS}×{N_COLS * N_ROWS} matrix is expensive and numerically fragile. Instead, the standard approach (popularised by Karun Singh) solves the same underlying equation by iterating it a handful of times until it converges:
    """
)
st.latex(r"xT(z) = \underbrace{p_{\text{shot}}(z)\, p_{\text{goal}}(z)}_{\text{value from shooting now}} + \underbrace{p_{\text{move}}(z) \sum_{z'} T(z, z')\, xT(z')}_{\text{value from moving the ball on}}")
st.markdown("Starting every cell's value at 0 and repeating this update a handful of times converges to a stable answer, because each pass through the equation only compounds the value a few steps further down every possible chain of play.")

st.code(
    """
xT = np.zeros(n_cells)
for _ in range(6):
    xT = shot_prob * goal_prob + move_prob * (transition_prob @ xT)
    """,
    language="python",
)


result = load_xt_grid()

if result is None:
    st.info("This section needs `data/Wyscout/events_England.parquet` and `players.json`.")
else:
    xt, xt_history, moves, n_events = result
    xt_grid = xt.reshape(N_ROWS, N_COLS)

    fig, ax = plt.subplots(figsize=(9, 6))
    pitch = Pitch(pitch_type="statsbomb", pitch_color="#0e1117", line_color="#4b4c52")
    pitch.draw(ax=ax)
    fig.patch.set_alpha(0)
    mesh = ax.imshow(xt_grid, extent=(0, 120, 80, 0), cmap="Reds", alpha=0.85, aspect="auto")
    fig.colorbar(mesh, ax=ax, label="xT (probability of eventually scoring)", fraction=0.03)
    ax.set_title("Position-based xT — 2017/18 Premier League", color="white", fontsize=12)
    st.pyplot(fig)
    st.caption(
        f"Fit on {len(moves):,} successful passes and {n_events:,} total events from real matches. "
        f"Peak value: {xt.max():.3f}, right in front of goal — the same shape as the reference probability surface at the top of this lesson."
    )

    st.markdown("---")
    st.header("2. Try it yourself: the xT pitch explorer")
    st.markdown(
        """
        Once the grid above is fitted, valuing any pass or dribble is just subtraction: the xT of where the ball ends up, minus the xT of where it started. Pick a start and end point on the pitch below to see it directly, using the exact grid fitted live above — no separate model, just a lookup and a subtraction.
        """
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Pass start")
        start_x = st.slider("Start: % of the way up the pitch (0 = own goal line)", 0, 100, 40, key="start_x")
        start_y = st.slider("Start: % across the pitch", 0, 100, 50, key="start_y")
    with col2:
        st.subheader("Pass end")
        end_x = st.slider("End: % of the way up the pitch", 0, 100, 80, key="end_x")
        end_y = st.slider("End: % across the pitch", 0, 100, 50, key="end_y")

    start_cell = int(cellify(np.array([start_x]), np.array([start_y]))[0])
    end_cell = int(cellify(np.array([end_x]), np.array([end_y]))[0])
    start_value = float(xt[start_cell])
    end_value = float(xt[end_cell])
    delta = end_value - start_value
    arrow_color = "#22c55e" if delta >= 0 else "#ff4b4b"

    fig_explore, ax_explore = plt.subplots(figsize=(9, 6))
    pitch_explore = Pitch(pitch_type="statsbomb", pitch_color="#0e1117", line_color="#4b4c52")
    pitch_explore.draw(ax=ax_explore)
    fig_explore.patch.set_alpha(0)
    ax_explore.imshow(xt_grid, extent=(0, 120, 80, 0), cmap="Reds", alpha=0.5, aspect="auto")
    start_plot = (start_x / 100 * 120, start_y / 100 * 80)
    end_plot = (end_x / 100 * 120, end_y / 100 * 80)
    ax_explore.annotate("", xy=end_plot, xytext=start_plot, arrowprops={"arrowstyle": "->", "color": arrow_color, "linewidth": 2.5})
    ax_explore.scatter(*start_plot, color="white", s=90, zorder=5, edgecolors="black")
    ax_explore.scatter(*end_plot, color=arrow_color, s=110, zorder=5, edgecolors="black")
    st.pyplot(fig_explore)

    metric_col1, metric_col2, metric_col3 = st.columns(3)
    with metric_col1:
        st.metric("xT at start", f"{start_value:.3f}")
    with metric_col2:
        st.metric("xT at end", f"{end_value:.3f}")
    with metric_col3:
        st.metric("Value added (ΔxT)", f"{delta:+.3f}")

    st.markdown("---")
    st.header("3. Watching the value ripple backward")
    st.markdown(
        """
        The heatmap above is the *converged* answer, after enough iterations that it stops changing. Watching the intermediate steps is more instructive: at iteration 1, only cells with a direct shooting threat have any value at all — everywhere else is still exactly zero, because the update has only had one chance to look one step ahead. Each further iteration lets the value from the box "ripple" one step further back through the pass network, until the whole pitch has a stable answer.
        """
    )
    iteration = st.slider("Iterations completed", 0, N_ITERATIONS, 1)
    fig_ripple, ax_ripple = plt.subplots(figsize=(9, 6))
    pitch_ripple = Pitch(pitch_type="statsbomb", pitch_color="#0e1117", line_color="#4b4c52")
    pitch_ripple.draw(ax=ax_ripple)
    fig_ripple.patch.set_alpha(0)
    ripple_grid = xt_history[iteration].reshape(N_ROWS, N_COLS)
    mesh_ripple = ax_ripple.imshow(ripple_grid, extent=(0, 120, 80, 0), cmap="Oranges", alpha=0.9, aspect="auto", vmin=0, vmax=xt.max())
    fig_ripple.colorbar(mesh_ripple, ax=ax_ripple, label="xT", fraction=0.03)
    ax_ripple.set_title(f"Expected Threat after {iteration} iteration{'s' if iteration != 1 else ''}", color="white", fontsize=12)
    st.pyplot(fig_ripple)
    st.caption(f"Non-zero cells at this iteration: {(ripple_grid > 0).sum()} of {N_ROWS * N_COLS}. Drag the slider back to 0 to see the flat, all-zero starting point.")

    st.markdown("---")
    st.header("4. Checking for a hidden Henderson")
    st.markdown(
        """
        This course doesn't have Rudd's original 2010-11 data, so her exact Henderson/Bent result can't be reproduced. What can be checked is whether the same *kind* of finding shows up independently in a completely different season and model: crediting every player for the value their own passing added, adjusted for minutes played and for how much of the ball their own team had — the same possession-adjustment method from the Radar Plots page, applied here to xT instead of raw counts.
        """
    )

    with open(os.path.join(DATA_DIR, "players.json"), encoding="utf-8") as f:
        players_data = json.load(f)
    name_map = {p["wyId"]: fix_name(p["shortName"]) for p in players_data}
    role_map = {p["wyId"]: p["role"]["name"] for p in players_data}
    valid_ids = set(name_map.keys())

    minutes_possession = load_minutes_and_possession()
    player_xt = moves.groupby("playerId")["xt_added"].sum()
    player_table = pd.DataFrame({"xt_added": player_xt}).join(minutes_possession, how="inner")
    player_table["name"] = player_table.index.map(name_map)
    player_table["role"] = player_table.index.map(role_map)
    player_table = player_table.loc[player_table.index.isin(valid_ids) & (player_table["minutes_played"] > 400)]
    player_table["xt_adj_per90"] = (player_table["xt_added"] / player_table["possession"]) * 90 / player_table["minutes_played"]
    ranked = player_table.sort_values("xt_adj_per90", ascending=False).reset_index(drop=True)
    ranked.index = ranked.index + 1

    top10 = ranked[["name", "role", "xt_adj_per90"]].head(10).round({"xt_adj_per90": 2})
    top10.columns = ["Player", "Position", "Possession-adjusted xT / 90"]
    st.dataframe(top10, width="stretch")
    st.caption(f"2017/18 Premier League, players with 400+ minutes played ({len(ranked)} qualifying players).")

    top_names = ", ".join(ranked["name"].head(3).tolist())
    book_top5 = ["Fàbregas", "De Bruyne", "Pogba", "Özil", "Shelvey"]
    reappearing = []
    for name in book_top5:
        matches_found = ranked.loc[ranked["name"].str.contains(name, na=False, regex=False)]
        if not matches_found.empty and matches_found.index[0] <= 20:
            reappearing.append(name)
    st.markdown(
        f"""
        This course's own source material, applying this exact method to the same dataset, found **Fàbregas, De Bruyne, Pogba, Özil** and **Shelvey** at the very top of this ranking. The top three independently found here are **{top_names}** — a genuine re-derivation, not a copy, so an exact match was never the expectation. Of the book's original top 5, {len(reappearing)} still land in the top 20 here ({', '.join(reappearing) if reappearing else 'none'}) — a realistic outcome for reproducing someone else's analysis from scratch: the same broad picture, not pixel-identical numbers, because dozens of small implementation choices (exactly which pass types count, how possession is measured, which minutes threshold is used) all nudge the result slightly.
        """
    )

    henderson_row = ranked.loc[ranked["name"].str.contains("Henderson", na=False)]
    if not henderson_row.empty:
        henderson_rank = henderson_row.index[0]
        st.markdown(
            f"""
            **Jordan Henderson** — the exact player Rudd's model flagged as a top-25 hidden contributor back in 2010-11 — sits at **#{henderson_rank}** of {len(ranked)} qualifying players here, seven years later, at a different club, under a completely independently-fitted model on a different dataset.
            """
        )

    st.subheader("The other side of the coin")
    st.markdown(
        "Rudd's model penalised Darren Bent — a 17-goal striker — for how little his passing contributed once his miscontrols and failed link-up play were counted. The same shape shows up here in a genuinely low contributor with a recognised scoring reputation:"
    )

    strikers_to_check = ["Giroud", "Morata", "Gabriel Jesus", "Kane", "Salah", "Lukaku"]
    compare_rows = []
    for name_fragment in strikers_to_check:
        row = ranked.loc[ranked["name"].str.contains(name_fragment, na=False)]
        if not row.empty:
            compare_rows.append(
                {"Player": row.iloc[0]["name"], "Rank": row.index[0], "Possession-adjusted xT / 90": round(row.iloc[0]["xt_adj_per90"], 2)}
            )
    compare_df = pd.DataFrame(compare_rows).sort_values("Rank")
    st.dataframe(compare_df, width="stretch", hide_index=True)
    st.caption(f"Out of {len(ranked)} qualifying outfield players, sorted by rank.")

    lowest = compare_df.iloc[-1]
    st.markdown(
        f"""
        **{lowest['Player']}** ranks **#{int(lowest['Rank'])}** of {len(ranked)} — despite a recognised reputation as a goalscorer. That's the same pattern Rudd's model found in Bent: goals on the scoresheet say nothing about whether a player's *other* touches on the ball are helping or hurting their team's underlying threat, and a position-based model built on nothing but pass and shot locations surfaces it directly.
        """
    )

st.markdown("---")
st.markdown(
    """
    This model still has the same blind spot flagged at the start of the previous page: every pass is valued purely by its start and end cell, with no way to know if it split two defenders or was rolled five yards into empty space. **Action-based xT** — the next model in this lesson — fixes exactly that, by valuing an action using qualifiers about the action itself, not just its coordinates.
    """
)

st.markdown("---")
col1, col2 = st.columns(2)
with col1:
    if st.button("Back to Markov Chains: Three Ways to Solve xT", key="back_bottom"):
        st.switch_page("pages/04c_Markov_Chains_Three_Ways.py")
with col2:
    if st.button("Next: Expected Threat - Action-Based"):
        st.switch_page("pages/04d_Action_Based_xT.py")
