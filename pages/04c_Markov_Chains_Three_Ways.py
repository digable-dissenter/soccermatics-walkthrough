import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Markov chains: three ways to solve xT")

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

st.title("Markov chains: three ways to solve xT")

st.markdown(
    """
    [Watch the video](https://youtu.be/5ESij-MDKl4?si=WlPGl4t5gPd1UEpD)

    The Expected Threat (xT) page solved Sarah Rudd's toy Midfield/Box/Wing example by inverting a matrix. That's the exact, closed-form answer — but it's one of three genuinely different ways to arrive at the same numbers, and the other two matter for different reasons: one is what actually scales to a full pitch grid with hundreds of cells, and the other is a useful lesson in how badly a simulation can mislead you if you don't run it for long enough.
    """
)
if st.button("Back to Expected Threat (xT)"):
    st.switch_page("pages/04a_Expected_Threat.py")

STATE_LABELS = ["Midfield", "Box", "Wing"]
A = np.array(
    [
        [0.25, 0.20, 0.10],
        [0.10, 0.25, 0.20],
        [0.10, 0.10, 0.25],
    ]
)
G = np.array([0.05, 0.15, 0.05])

st.markdown("---")
st.header("Setting up the matrix")
st.markdown(
    """
    Split the transition table from the previous page into two pieces: the **pass matrix** $A$, holding only the probabilities of staying in play (moving between Midfield, Box and Wing), and the **goal vector** $g$, the probability of scoring directly from each state in a single step:
    """
)
st.code(
    """
import numpy as np

A = np.array([[0.25, 0.20, 0.10],
              [0.10, 0.25, 0.20],
              [0.10, 0.10, 0.25]])
g = np.array([0.05, 0.15, 0.05])
    """,
    language="python",
)
st.markdown("The value of each state satisfies $\\vec{xT} = A\\,\\vec{xT} + \\vec{g}$ — the value of being in a state is the immediate chance of scoring from it, plus the chance of moving somewhere else and inheriting *that* state's value. Three different ways to solve for $\\vec{xT}$ follow directly from that one equation.")

st.markdown("---")
st.header("Method 1: Linear algebra")
st.markdown("Rearranging $\\vec{xT} = A\\vec{xT} + \\vec{g}$ gives $(I-A)\\vec{xT} = \\vec{g}$ — a standard linear system, solved exactly and instantly:")
st.code(
    """
xT_linalg = np.linalg.solve(np.identity(3) - A, g)
    """,
    language="python",
)
xt_linalg = np.linalg.solve(np.identity(3) - A, G)
st.dataframe(pd.DataFrame({"State": STATE_LABELS, "xT": xt_linalg.round(5)}), width="stretch", hide_index=True)
st.caption("The exact answer — no approximation, no iteration.")

st.markdown("---")
st.header("Method 2: Iteration")
st.markdown(
    """
    The same equation, $\\vec{xT}_{t+1} = A\\,\\vec{xT}_t + \\vec{g}$, run forward from an initial guess of zero. Each pass through the update pushes the value estimate one step further down every possible chain of play a possession could take:
    """
)
st.code(
    """
xT_iter = np.zeros(3)
for _ in range(10):
    xT_iter = A @ xT_iter + g
    """,
    language="python",
)

n_iterations = st.slider("Number of iterations", 1, 15, 10)
xt_iter_history = [np.zeros(3)]
for _ in range(n_iterations):
    xt_iter_history.append(A @ xt_iter_history[-1] + G)
xt_iter_history = np.array(xt_iter_history)

fig_conv, ax_conv = plt.subplots(figsize=(7, 4))
colors = ["#00c2ff", "#ff4b4b", "#22c55e"]
for i, (label, color) in enumerate(zip(STATE_LABELS, colors)):
    ax_conv.plot(range(n_iterations + 1), xt_iter_history[:, i], color=color, marker="o", markersize=4, label=label)
    ax_conv.axhline(xt_linalg[i], color=color, linewidth=1, linestyle=":", alpha=0.6)
ax_conv.set_xlabel("Iteration")
ax_conv.set_ylabel("xT estimate")
ax_conv.legend(frameon=False)
ax_conv.spines["top"].set_visible(False)
ax_conv.spines["right"].set_visible(False)
st.pyplot(fig_conv)
st.caption(f"Solid lines: the iterative estimate after each step. Dotted lines: the exact linear-algebra answer. After {n_iterations} iterations: {', '.join(f'{l} = {v:.4f}' for l, v in zip(STATE_LABELS, xt_iter_history[-1]))}.")

st.markdown(
    """
    With only 3 states, inverting the matrix is trivial, so iteration doesn't buy anything here — it's slightly *less* accurate for the same effort. But the moment the grid grows to the hundreds of cells used to build a real position-based xT model on the next page, inverting a matrix that size becomes slow and numerically unstable, while running this same update a handful of times stays fast and stable. That's not a minor implementation detail — it's the actual reason the next page's real model is built by iterating, not inverting.
    """
)

st.markdown("---")
st.header("Method 3: Monte Carlo simulation")
st.markdown(
    """
    The third approach skips the algebra entirely: simulate thousands of random possessions using the same probabilities, and count how often each starting state actually ends in a goal. No matrix, no iteration — just repeatedly rolling the dice on what happens next, exactly as a real match would.
    """
)
st.code(
    """
def simulate_possession(start_state, A, g, rng):
    s = start_state
    while True:
        r = rng.random()
        cumulative = np.cumsum(A[s, :])
        next_s = int(np.sum(r > cumulative))
        if next_s > 2:  # left the pitch: either a goal or a turnover
            return r < g[s] + cumulative[2]
        s = next_s
    """,
    language="python",
)


def simulate_possession(start_state, rng):
    s = start_state
    while True:
        r = rng.random()
        cumulative = np.cumsum(A[s, :])
        next_s = int(np.sum(r > cumulative))
        if next_s > 2:
            return r < G[s] + cumulative[2]
        s = next_s


def run_simulation(num_sims, rng):
    return [
        sum(simulate_possession(state, rng) for _ in range(num_sims)) / num_sims for state in range(3)
    ]


rng = np.random.default_rng()
small_n = 10
small_result = run_simulation(small_n, rng)
large_n = 20_000
large_result = run_simulation(large_n, rng)

col1, col2 = st.columns(2)
with col1:
    st.subheader(f"{small_n} simulations per state")
    st.dataframe(pd.DataFrame({"State": STATE_LABELS, "Simulated xT": np.round(small_result, 3)}), width="stretch", hide_index=True)
with col2:
    st.subheader(f"{large_n:,} simulations per state")
    st.dataframe(pd.DataFrame({"State": STATE_LABELS, "Simulated xT": np.round(large_result, 3)}), width="stretch", hide_index=True)

st.caption("Freshly simulated on every page load — re-run this page and the numbers, especially the 10-simulation column, will move around.")

worst_state = int(np.argmax(np.abs(np.array(small_result) - xt_linalg)))
st.markdown(
    f"""
    With only {small_n} simulated possessions per state, the estimate for **{STATE_LABELS[worst_state]}** came out at **{small_result[worst_state]:.2f}** against a true value of **{xt_linalg[worst_state]:.3f}** — a single lucky or unlucky run of the dice, in a sample far too small to average it out. This is exactly the kind of number that would end a punditry argument if quoted without the sample size attached. At {large_n:,} simulations, every state lands close to the exact linear-algebra answer, because there are finally enough repetitions for the law of large numbers to actually apply.
    """
)

st.markdown("---")
st.markdown(
    """
    All three methods are solving the identical equation. Which one to reach for depends entirely on the situation: linear algebra for a small, well-defined state space where an exact answer is cheap; iteration for a state space too large to invert cleanly; and simulation for exploring situations — like a specific tactical scenario, or a "what if" — that are easier to describe as a sequence of random events than to write down as a transition matrix at all.
    """
)

st.markdown("---")
col1, col2 = st.columns(2)
with col1:
    if st.button("Back to Expected Threat (xT)", key="back_bottom"):
        st.switch_page("pages/04a_Expected_Threat.py")
with col2:
    if st.button("Next: Building a Position-Based xT Model"):
        st.switch_page("pages/04b_Position_Based_xT.py")
