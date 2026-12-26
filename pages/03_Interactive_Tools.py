import math

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from utils.xt_model import N_COLS, N_ITERATIONS, N_ROWS, load_xt_grid


def poisson_pmf(k: int, lam: float) -> float:
    return (lam**k * math.exp(-lam)) / math.factorial(k)


st.title("Interactive tools")

# --- Match goal simulator ---
st.subheader("Poisson goal simulator")

lambda_goal = st.slider("Average goals per match (λ)", 0.5, 5.0, 2.8, step=0.1)
num_matches = st.slider("Matches to simulate", 10, 5000, 380, step=10)

if st.button("Run a new simulation"):
    st.session_state["sim_seed"] = st.session_state.get("sim_seed", 42) + 1

seed = st.session_state.get("sim_seed", 42)
rng = np.random.default_rng(seed)

values = np.arange(0, 11)
goals_per_match = rng.binomial(90, lambda_goal / 90, size=num_matches)
observed = np.bincount(np.minimum(goals_per_match, 10), minlength=11).astype(float)

poisson_vals = np.array([poisson_pmf(k, lambda_goal) for k in values])
poisson_obs = observed / observed.sum() * 100
poisson_theory = poisson_vals * 100

sim_df = pd.DataFrame({"Goals": values, "Simulated matches": poisson_obs, "Theoretical Poisson": poisson_theory})

col1, col2 = st.columns(2)
with col1:
    st.metric("Average goals in the sample", round(float(observed @ values) / num_matches, 3))
with col2:
    st.metric("Most common goal count", int(values[np.argmax(observed)]))

st.line_chart(sim_df.set_index("Goals"), y=["Simulated matches", "Theoretical Poisson"], use_container_width=True)

# --- Match odds calculator ---
st.subheader("Match odds calculator")

home_xg = st.slider("Home team xG", 0.1, 4.0, 1.5, step=0.1)
away_xg = st.slider("Away team xG", 0.1, 4.0, 1.1, step=0.1)

max_goals = 5
matrix = []
for home_goals in range(max_goals + 1):
    for away_goals in range(max_goals + 1):
        p = poisson_pmf(home_goals, home_xg) * poisson_pmf(away_goals, away_xg)
        matrix.append({"Home": home_goals, "Away": away_goals, "Probability": p})

score_df = pd.DataFrame(matrix).pivot(index="Home", columns="Away", values="Probability")
score_df = score_df.reindex(range(max_goals + 1), axis=0).reindex(range(max_goals + 1), axis=1)

home_prob = score_df.where(np.triu(np.ones((max_goals + 1, max_goals + 1), dtype=bool), k=1)).sum().sum()
away_prob = score_df.where(np.tril(np.ones((max_goals + 1, max_goals + 1), dtype=bool), k=-1)).sum().sum()
draw_prob = score_df.where(np.eye(max_goals + 1, dtype=bool)).sum().sum()

# This is an approximation to make the result probability display mathematically coherent.
total_prob = home_prob + draw_prob + away_prob
prob_home = home_prob / total_prob
prob_draw = draw_prob / total_prob
prob_away = away_prob / total_prob

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Home win", f"{prob_home * 100:.1f}%")
with col2:
    st.metric("Draw", f"{prob_draw * 100:.1f}%")
with col3:
    st.metric("Away win", f"{prob_away * 100:.1f}%")

st.dataframe(score_df.round(4), use_container_width=True)

st.caption("This scoreline matrix uses independent Poisson distributions for the home and away sides.")

# --- xT pitch explorer ---
st.markdown("---")
st.subheader("xT pitch explorer")
st.markdown(
    """
    Tap a cell to look up its Expected Threat, or set a pass start and end to see the value it adds — using the exact position-based xT grid fit live on the Building a Position-Based xT Model page's 2017/18 Premier League data. Column 0 is the defending team's own goal line; column 15 is the attacking goal.
    """
)

xt_result = load_xt_grid()

if xt_result is None:
    st.info("This tool needs `data/Wyscout/events_England.parquet` and `players.json`.")
else:
    xt, xt_history, _, _ = xt_result
    xt_grid = xt.reshape(N_ROWS, N_COLS)

    cell_df = pd.DataFrame(
        [{"col": c, "row": r, "xt": float(xt_grid[r, c])} for r in range(N_ROWS) for c in range(N_COLS)]
    )

    mode = st.radio("Interaction", ["Explore Zone xT", "Calculate Pass Threat"], horizontal=True, key="xt_explorer_mode")

    cell_selection = alt.selection_point(name="select_cell", fields=["col", "row"])
    heatmap = (
        alt.Chart(cell_df)
        .mark_rect(stroke="#0e1117", strokeWidth=1)
        .encode(
            x=alt.X("col:O", title="Column (0 = own goal, 15 = attacking goal)", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("row:O", title="Row", sort="descending"),
            color=alt.Color("xt:Q", title="xT", scale=alt.Scale(scheme="reds")),
            opacity=alt.condition(cell_selection, alt.value(1.0), alt.value(0.8)),
            tooltip=[alt.Tooltip("col:O", title="Column"), alt.Tooltip("row:O", title="Row"), alt.Tooltip("xt:Q", title="xT", format=".3f")],
        )
        .add_params(cell_selection)
        .properties(width="container", height=380)
    )

    event = st.altair_chart(heatmap, on_select="rerun", selection_mode=["select_cell"], key="xt_pitch_chart", width="stretch")

    clicked = None
    if event and event.get("selection", {}).get("select_cell"):
        point = event["selection"]["select_cell"][0]
        clicked = (int(point["col"]), int(point["row"]))

    if mode == "Explore Zone xT":
        if "xt_explore_cell" not in st.session_state:
            st.session_state["xt_explore_cell"] = None
        if clicked:
            st.session_state["xt_explore_cell"] = clicked

        selected = st.session_state["xt_explore_cell"]
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Zone selected", f"[C:{selected[0]}, R:{selected[1]}]" if selected else "Tap a cell")
        with col2:
            zone_value = xt_grid[selected[1], selected[0]] if selected else 0.0
            st.metric("Expected Threat", f"{zone_value:.3f} xT")

    else:
        target = st.radio("Tap the pitch to set:", ["Pass start", "Pass end"], horizontal=True, key="xt_pass_target")
        if "xt_pass_start" not in st.session_state:
            st.session_state["xt_pass_start"] = None
        if "xt_pass_end" not in st.session_state:
            st.session_state["xt_pass_end"] = None
        if clicked:
            if target == "Pass start":
                st.session_state["xt_pass_start"] = clicked
            else:
                st.session_state["xt_pass_end"] = clicked

        pass_start = st.session_state["xt_pass_start"]
        pass_end = st.session_state["xt_pass_end"]
        start_value = xt_grid[pass_start[1], pass_start[0]] if pass_start else None
        end_value = xt_grid[pass_end[1], pass_end[0]] if pass_end else None

        col1, col2, col3 = st.columns(3)
        with col1:
            start_label = f"[C:{pass_start[0]}, R:{pass_start[1]}] ({start_value:.3f})" if pass_start else "Select origin"
            st.metric("Pass start", start_label)
        with col2:
            end_label = f"[C:{pass_end[0]}, R:{pass_end[1]}] ({end_value:.3f})" if pass_end else "Select target"
            st.metric("Pass end", end_label)
        with col3:
            delta_label = f"{end_value - start_value:+.3f} xT" if start_value is not None and end_value is not None else "—"
            st.metric("Threat delta", delta_label)

        if start_value is not None and end_value is not None:
            st.caption(f"Path value: {start_value:.3f} ➔ {end_value:.3f}")

# --- Bellman equation propagation ---
st.markdown("---")
st.subheader("Watching the Bellman equation converge")
st.markdown(
    """
    The xT grid above is solved by repeating one update — *this cell's value is its own shot threat, plus the threat of wherever the ball is passed next* — until the numbers stop changing. Drag the slider to see exactly how that value spreads backward from the goal, one pass-chain at a time, across this course's real fitted grid.
    """
)

BELLMAN_STEPS = {
    0: "Initialising local 'immediate threat'. Non-zero only where shots are actually taken from — concentrated in and around the penalty area.",
    1: "Calculating 1-pass sequences. Adjacent zones absorb value from the threat zone via the transition probability of a single pass reaching them.",
    2: "2-pass sequences simulated. Threat begins to flow further backwards, reaching into the middle third.",
    3: "3-pass dynamics. Value starts to reach the centre circle as the Markov chain compounds longer sequences.",
    4: "4-pass threat propagation. Values are now clearly established across the attacking and middle thirds.",
    5: "Multi-pass stabilisation. The backward flow reaches deep into the defensive third.",
    6: "Expected Threat (xT) convergence. A full spatial value is established across the entire pitch.",
}

if xt_result is not None:
    step = st.slider("Bellman iterations completed", 0, 6, 0, key="bellman_step")
    st.markdown(f"**Step {step}.** {BELLMAN_STEPS[step]}")

    step_grid = xt_history[step + 1].reshape(N_ROWS, N_COLS)
    step_df = pd.DataFrame(
        [{"col": c, "row": r, "xt": float(step_grid[r, c])} for r in range(N_ROWS) for c in range(N_COLS)]
    )
    step_chart = (
        alt.Chart(step_df)
        .mark_rect(stroke="#0e1117", strokeWidth=1)
        .encode(
            x=alt.X("col:O", title="Column (0 = own goal, 15 = attacking goal)", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("row:O", title="Row", sort="descending"),
            color=alt.Color("xt:Q", title="xT", scale=alt.Scale(scheme="oranges", domain=[0, float(xt.max())])),
            tooltip=[alt.Tooltip("col:O", title="Column"), alt.Tooltip("row:O", title="Row"), alt.Tooltip("xt:Q", title="xT", format=".3f")],
        )
        .properties(width="container", height=380)
    )
    st.altair_chart(step_chart, width="stretch")
    st.caption(f"Non-zero cells at this step: {(step_grid > 0).sum()} of {N_ROWS * N_COLS}.")
