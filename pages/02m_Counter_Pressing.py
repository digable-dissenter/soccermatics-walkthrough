import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from utils.glossary import term_tooltip

st.set_page_config(page_title="Counter-pressing")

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

st.title("Case study: the 5-second rule")

st.markdown(
    """
    Here we describe the implementation of a Key Performance Indicator (KPI) at Hammarby: the **5-second rule**, usually attributed to Pep Guardiola's Barcelona of 2008-12, and now a widespread idea in the game — *"if you lose the ball when attacking then regain it within five seconds; if not, fall back into a more traditional defence."*

    That gives a very natural KPI: how often do we get the ball back within 5 seconds of losing it? Position matters too — the rule is mainly used in attack, so regains in the final third are more valuable (and more dangerous for the opponent to concede) than regains in a team's own half.
    """
)

st.header("1. Defining a recovery window")
st.markdown(
    """
    Turning that footballing principle into a data pipeline means fixing precise rules for what counts:
    """
)
st.markdown(
    """
    1. **The trigger event** — the team loses possession: an incomplete pass, a lost tackle, a failed dribble, a miscontrol.
    2. **The temporal window** — scan forward from that moment. If the team wins the ball back within $\\Delta t \\le 5.0$ seconds, flag it a **successful** counter-press.
    3. **The possession boundary** — if the opponent keeps the ball beyond 5 seconds, or strings together a clear sequence of passes, the chain resets and is logged as a **failed** recovery.
    """
)
term_tooltip(
    "Approximating this from open StatsBomb data",
    """
    StatsBomb's public event data doesn't carry an explicit "regained possession" tag the way a club's internal tracking pipeline might. The closest open-data approximation uses the `possession` and `possession_team_id` columns already used elsewhere in this course: a turnover is the boundary between one possession owned by your team and the next possession owned by the opponent. You'd then check whether a *later* possession, owned by your team again, starts within 5 seconds of that boundary — using the location of the turnover event to assign it to a pitch zone.

    This is an approximation, not a perfect reconstruction — a club's own pipeline (built on their own tracking/event feed) can define "regain" far more precisely than public possession-chain boundaries allow.
    """,
)
st.code(
    """
# Isolate turnovers where possession transitioned away from the team
turnovers = df_events[
    (df_events['team_name'] == 'Hammarby') &
    (df_events['type_name'].isin(['Pass', 'Dribble'])) &
    (df_events['outcome_name'].isin(['Incomplete', 'Lost Out']))
]
    """,
    language="python",
)

st.markdown("---")
st.header("2. Hammarby's tactical shift, 2020 season")
st.markdown(
    """
    Hammarby divided the pitch into nine zones and tracked recovery rate — the percentage of turnovers won back within 5 seconds — in each one. Orange means a poor recovery rate, green means a good one; the number underneath is the same rate as a fraction, so you can see both how good the pressing was *and* how often the ball was actually lost there.
    """
)


def draw_zone_grid(ax: plt.Axes, percentages: np.ndarray, fractions: list[list[str]]) -> None:
    pitch_len, pitch_wid = 105, 68
    col_w, row_h = pitch_len / 3, pitch_wid / 3

    ax.set_xlim(0, pitch_len)
    ax.set_ylim(0, pitch_wid)
    ax.set_aspect("equal")
    ax.add_patch(plt.Rectangle((0, 0), pitch_len, pitch_wid, fill=False, edgecolor="black", linewidth=1.5))
    ax.axvline(pitch_len / 2, color="black", linewidth=1)
    ax.add_patch(plt.Circle((pitch_len / 2, pitch_wid / 2), 9.15, fill=False, edgecolor="black", linewidth=1))
    for gx in (0, pitch_len):
        ax.add_patch(plt.Rectangle((gx - (1 if gx else 0), pitch_wid / 2 - 3.66), 1, 7.32, color="black"))

    cmap = plt.get_cmap("RdYlGn")
    for row in range(3):
        for col in range(3):
            pct = percentages[row, col]
            cell_color = cmap(pct / 40)  # 40% treated as "very good" ceiling, matching the original shading
            x0, y0 = col * col_w, row * row_h
            ax.add_patch(plt.Rectangle((x0, y0), col_w, row_h, facecolor=cell_color, edgecolor="grey", alpha=0.85, zorder=0))
            cx, cy = x0 + col_w / 2, y0 + row_h / 2
            ax.text(cx, cy + 4, f"{pct:.0f} %", ha="center", va="center", fontsize=15, weight="bold",
                     bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 3})
            ax.text(cx, cy - 8, fractions[row][col], ha="center", va="center", fontsize=10,
                     bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 2})

    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


first10_pct = np.array([[12, 28, 32], [27, 31, 10], [32, 32, 28]], dtype=float)
first10_frac = [["4 / 33", "17 / 60", "31 / 97"], ["12 / 44", "11 / 35", "8 / 83"], ["13 / 41", "26 / 82", "30 / 107"]]

last10_pct = np.array([[8, 28, 25], [33, 27, 20], [35, 29, 32]], dtype=float)
last10_frac = [["2 / 26", "21 / 75", "26 / 102"], ["18 / 55", "13 / 49", "20 / 102"], ["14 / 40", "25 / 85", "36 / 112"]]

col1, col2 = st.columns(2)
with col1:
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    draw_zone_grid(ax1, first10_pct, first10_frac)
    ax1.set_title("First 10 matches, 2020", fontsize=13)
    st.pyplot(fig1)
with col2:
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    draw_zone_grid(ax2, last10_pct, last10_frac)
    ax2.set_title("Last 10 matches, 2020", fontsize=13)
    st.pyplot(fig2)

st.markdown(
    """
    In the first 10 matches, the numbers were disappointing — a big drop from the season before, when pressing and recovering the ball had been central to the game plan. In the most dangerous zone, right in front of the opponent's goal, Hammarby lost the ball 83 times and won it back within 5 seconds only **8** times — a 10% recovery rate.

    By the last 10 matches of the season, turnovers in that same zone had actually *increased* to 102 (more time spent attacking deep — itself a good sign), but successful recoveries **doubled to 20**, taking the rate to 20%. Hammarby's ball recoveries in front of the opponent's goal had genuinely improved — the team had worked together to fix a specific, named weakness.
    """
)

st.markdown("---")
st.header("3. Why this KPI works")
st.markdown(
    """
    Presented this way, the statistic becomes something a squad can work on together. Instead of "we haven't scored enough goals" — an outcome, and a noisy one over any short run of matches — the team can look at one concrete feature of their play and improve it directly.

    The 5-second rule is grounded in a real footballing principle, not invented for the sake of having a number: working together to win the ball back quickly is something players already understand and can coach each other on, verbally, on the pitch, without needing a data department to explain it first.
    """
)

term_tooltip(
    "Goodhart's Law",
    """
    **"When a measure becomes a target, it ceases to be a good measure."**

    Set a rigid target on an *outcome* metric — goals, or even xG — and players can end up chasing the number itself: forcing low-quality shots just to hit a volume target, rather than actually playing better. A KPI built around *process* (like the 5-second rule) is harder to game this way, because improving it genuinely requires the underlying behaviour — compact rest-defence shape, immediate pressure the instant the ball is lost — that the KPI is trying to encourage in the first place.
    """,
)

st.markdown(
    """
    Setting a target purely on goals or expected goals is dangerous for exactly this reason — it focuses everyone on the outcome, not the process that produces it. A good KPI instead tries to capture something the whole squad already implicitly agrees is worth doing well: here, collectively squeezing the space around the ball the instant it's lost, which naturally suffocates counter-attacks closer to the opponent's goal and, downstream, creates more danger going forward.

    Other KPIs in the same spirit — process-oriented, not just outcome-chasing — include entries into the final third, passing tempo, decentralised passing, off-the-ball space creation, and variation in attacking style.
    """
)
if st.button("See decentralised passing on the Passing Networks page"):
    st.switch_page("pages/02j_Passing_Networks.py")

st.markdown("---")
col1, col2 = st.columns(2)
with col1:
    if st.button("Back to Case Study - Attacking Play"):
        st.switch_page("pages/02p_Case_Study_Attacking_Play.py")
with col2:
    if st.button("Next: Improving Your Visuals"):
        st.switch_page("pages/02n_Improving_Visuals.py")
