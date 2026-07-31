import math

import numpy as np
import pandas as pd
import streamlit as st


def poisson_pmf(k: int, lam: float) -> float:
    return (lam**k * math.exp(-lam)) / math.factorial(k)


st.title("Interactive tools")

# --- Match goal simulator ---
st.subheader("Poisson goal simulator")

lambda_goal = st.slider("Average goals per match (λ)", 0.5, 5.0, 2.8, step=0.1)
num_matches = st.slider("Matches to simulate", 10, 5000, 380, step=10)

if st.button("Run a new simulation"):
    st.session_state["simulated"] = True

# Use a deterministic-looking random seed per session for stable visuals
if "simulated" not in st.session_state:
    st.session_state["simulated"] = True

rng = np.random.default_rng(42)

values = np.arange(0, 11)
observed = np.zeros(11, dtype=float)
for _ in range(num_matches):
    total_goals = 0
    for _ in range(90):
        if rng.random() < lambda_goal / 90:
            total_goals += 1
    index = min(total_goals, 10)
    observed[index] += 1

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
