import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Expected Threat (xT)")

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

st.title("Expected Threat (xT)")

st.markdown(
    """
    Up to now, this course has looked at ways of giving context to actions and comparing them between players. This chapter looks at methods — most involving some form of machine learning — to assign a *value* to an action, where value means one specific thing:

    > **How does an action increase or decrease the probability of a team scoring?**

    For shots, this is already solved: expected goals *is* that probability, measured at the moment the shot is taken. For every other action — a pass, a dribble, a tackle — it's harder, for a purely technical reason this page works through, before an even harder problem (event data alone can't distinguish a pass that puts a striker through on goal from a pass into a crowded box, since both can share identical start and end coordinates) that a later lesson on tracking data addresses.
    """
)

st.markdown("---")
st.header("1. Different names for the same thing")
st.markdown(
    """
    This idea has been reinvented, and renamed, several times: [Goals Added](https://www.americansocceranalysis.com/what-are-goals-added), [VAEP](https://dtai.cs.kuleuven.be/sports/vaep), [On-Ball Value](https://statsbomb.com/articles/soccer/unpacking-ball-progression/), [Expected Possession Value](https://theanalyst.com/eu/2021/03/what-is-possession-value/), and more. All of them are solving the same problem stated above. This course uses one name throughout:

    - **Expected Threat (xT)** — for attacking actions: passes, dribbles, carries.
    - **Expected Defence (xD)** — for defending actions: interceptions, blocks, tackles.

    There are two major families of implementation, covered across this and the next page:

    - **Position-based xT**: assign a value to every *position* on the pitch, and measure an action by how much it changes the value of the team's position.
    - **Action-based xT**: assign a value to every *action*, based on its start and end position and qualifiers describing it (a cross, a through-ball, under pressure, and so on).

    Both are normally fit on event data, as they will be here — but the same approach extends to tracking and fitness data too, covered in a later lesson.
    """
)

st.markdown("---")
st.header("2. History: Sarah Rudd's Markov model")
st.markdown(
    """
    Expected Threat was invented by Sarah Rudd in 2011 — although she didn't call it that, or anything in particular. She had the underlying mathematical insight, built on **Markov chains**, and presented it as a "framework for tactical analysis and individual offensive production assessment in soccer" at the New England Symposium on Statistics in Sports at Harvard. It was the very early days of football analytics: most club analysts hadn't got as far as sorting a spreadsheet by tackles yet, let alone talking about expected goals. Rudd was working in territory nobody else had reached.

    Her model divides a match into **states**: where the attacking team has the ball, and how the defending team is arranged. A simplified version — not measured from real data, just illustrative — divides the pitch into three active states (**Midfield**, **Wing**, **Box**) plus two terminal states (**Goal**, the sequence ends in a goal; **Lost**, the attacking team loses the ball):
    """
)

STATES = ["Midfield", "Box", "Wing", "Goal", "Lost"]
TRANSITION_TABLE = pd.DataFrame(
    [
        [0.25, 0.20, 0.10, 0.05, 0.40],
        [0.10, 0.25, 0.20, 0.15, 0.30],
        [0.10, 0.10, 0.25, 0.05, 0.50],
        [0.00, 0.00, 0.00, 1.00, 0.00],
        [0.00, 0.00, 0.00, 0.00, 1.00],
    ],
    index=STATES,
    columns=STATES,
)
st.dataframe(TRANSITION_TABLE, width="stretch")
st.caption("Rows are the current state; columns are the next state. Each entry is the probability of moving from one to the other in a single step.")

st.markdown(
    """
    A **Markov chain** makes one simplifying assumption: the probability of moving to the next state depends only on the *current* state, not on anything that happened before it. If the attacking team has the ball in midfield, the probability of it reaching the box is the same whether they arrived there after a 20-pass build-up or the ball just ricocheted off a defender — the history is thrown away, only the present state matters. That assumption doesn't always hold in football, but it's a reasonable starting point, and it's what makes the maths tractable.

    **Goal** and **Lost** are *absorbing states* — once the sequence reaches either one, it stays there (their row is 100% "stay put"). Everything about the value of possession comes from one question: starting in a given active state, what's the probability of *eventually* reaching Goal rather than Lost, accounting for every possible path — including the ones that loop back through Midfield or Wing several times first?
    """
)

Q = TRANSITION_TABLE.loc[["Midfield", "Box", "Wing"], ["Midfield", "Box", "Wing"]].to_numpy()
R = TRANSITION_TABLE.loc[["Midfield", "Box", "Wing"], ["Goal", "Lost"]].to_numpy()

st.subheader("Solving it: the fundamental matrix")
st.markdown(
    """
    This is a standard result for absorbing Markov chains. Split the transition table into the block between active states ($Q$) and the block from active states into the absorbing ones ($R$). The **fundamental matrix** $N = (I - Q)^{-1}$ gives the expected number of times the chain visits each active state before being absorbed — summing the geometric series of every possible path length:
    """
)
st.latex(r"N = (I-Q)^{-1} = I + Q + Q^2 + Q^3 + \cdots")
st.markdown("Multiplying by $R$ converts that into the actual absorption probabilities — the long-run chance of ending in **Goal** versus **Lost**, from each starting state:")
st.latex(r"B = N R = (I-Q)^{-1}R")

st.code(
    """
import numpy as np

Q = transition_table.loc[["Midfield", "Box", "Wing"], ["Midfield", "Box", "Wing"]].to_numpy()
R = transition_table.loc[["Midfield", "Box", "Wing"], ["Goal", "Lost"]].to_numpy()

N = np.linalg.inv(np.eye(3) - Q)
B = N @ R  # columns: [P(eventually Goal), P(eventually Lost)]
    """,
    language="python",
)

N = np.linalg.inv(np.eye(3) - Q)
B = N @ R
value_table = pd.DataFrame({"P(eventually Goal)": B[:, 0], "P(eventually Lost)": B[:, 1]}, index=["Midfield", "Box", "Wing"])
st.dataframe((value_table * 100).round(1).astype(str) + "%", width="stretch")
st.caption("Computed live from the transition table above via real matrix inversion — not read off the diagram.")

goal_probs = {state: B[i, 0] for i, state in enumerate(["Midfield", "Box", "Wing"])}
st.markdown(
    f"""
    These three numbers — **Midfield {goal_probs['Midfield'] * 100:.0f}%, Box {goal_probs['Box'] * 100:.0f}%, Wing {goal_probs['Wing'] * 100:.0f}%** — are the *value* of possession in each state: the probability that having the ball there eventually turns into a goal, accounting for every possible route through the state graph. That's the entire idea xT is built on, computed here from nothing but the transition table itself.
    """
)

st.markdown("---")
st.header("3. Assigning credit for a goal")
st.markdown(
    """
    With a value attached to every state, crediting a passage of play becomes simple arithmetic: whoever's action moved the ball from a lower-value state to a higher-value one gets the *increase* in probability as their credit for that action.

    Consider a central midfielder, a winger and a striker combining for a goal: the winger cuts the ball back to midfield, the midfielder threads a through-ball to the striker, and the striker finishes. The usual instinct is to give the striker all the credit for the goal and the midfielder an assist — which shortchanges the winger who started the move entirely.
    """
)

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Winger's pass: Wing → Midfield", f"+{(goal_probs['Midfield'] - goal_probs['Wing']) * 100:.0f} pts")
with col2:
    st.metric("Midfielder's pass: Midfield → Box", f"+{(goal_probs['Box'] - goal_probs['Midfield']) * 100:.0f} pts")
with col3:
    st.metric("Striker's shot: Box → Goal", f"+{(1 - goal_probs['Box']) * 100:.0f} pts")

st.markdown(
    """
    Crediting *every* action this way, not just the ones in the sequence that actually scored, is what makes the method useful rather than just a fairer way to split one goal. Imagine the winger completes 10 passes back to midfield and 5 into the box over a match, none of them leading directly to a goal that day:
    """
)
winger_points = 10 * (goal_probs["Midfield"] - goal_probs["Wing"]) * 100 + 5 * (goal_probs["Box"] - goal_probs["Wing"]) * 100
st.latex(
    rf"10 \times {(goal_probs['Midfield'] - goal_probs['Wing']) * 100:.0f} + 5 \times {(goal_probs['Box'] - goal_probs['Wing']) * 100:.0f} = {winger_points:.0f} \text{{ points}}"
)
st.markdown(
    f"""
    The winger accumulates **{winger_points:.0f} points** across the match without a single assist to their name. The method also works in reverse — it punishes actions that make scoring *less* likely. A midfielder receiving the ball centrally and playing a slow, sideways ball out to the wing (Midfield {goal_probs['Midfield'] * 100:.0f}% → Wing {goal_probs['Wing'] * 100:.0f}%) scores **{(goal_probs['Wing'] - goal_probs['Midfield']) * 100:.0f} points** for that pass — a negative number, because on average that pass made their own team's position worse, not better.
    """
)

st.markdown("---")
st.header("4. What this predicted")
st.markdown(
    """
    Applied to real 2010-11 Premier League data, Rudd's ranking made a genuinely striking prediction: it placed **Jordan Henderson** — then a 20-year-old at a struggling Sunderland side, about to be signed by Liverpool — in the top 25 players in the league, ahead of most of the division's recognised creative talents. **Darren Bent**, a recognised 17-goal striker that same season, ranked among the *worst* offensive contributors in the league, despite the goals column looking perfectly healthy. Bent was sold to Aston Villa for a reported £24 million that summer; Henderson moved to Liverpool for less than £20 million. Rudd was recruited to Arsenal, and now runs a leading sports analytics company.

    This course doesn't have access to the 2010-11 season data Rudd's original model used, so that specific result can't be reproduced here. What can be built, live, on this course's own data, is the real thing the toy example above was a simplified stand-in for: a full **position-based xT model**, fit on actual match data rather than five illustrative states — and a check for the same kind of hidden contributor Rudd's model found in Henderson.
    """
)

st.markdown("---")
if st.button("Next: Markov Chains — Three Ways to Solve xT"):
    st.switch_page("pages/04c_Markov_Chains_Three_Ways.py")
