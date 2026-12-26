import matplotlib.pyplot as plt
import streamlit as st
from mplsoccer import Pitch, Sbopen

from utils.glossary import term_tooltip

st.set_page_config(page_title="Pass heat maps")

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

st.title("Pass heat maps")

st.markdown(
    """
    A passing network is a great summary when a handful of thick edges tell most of the story. It breaks down once a player has made 60+ passes scattered across a third of the pitch: individual arrows overlap into an unreadable tangle, and averaging everything into one node (as the passing network does) throws away exactly the spatial spread you wanted to see.

    Heat maps solve this differently: instead of drawing every event, they show a continuous surface of *where activity concentrates*.
    """
)

MATCH_ID = 69301  # England Women's vs Sweden Women's


@st.cache_data
def load_match():
    parser = Sbopen()
    df, _, _, _ = parser.event(MATCH_ID)
    return df


df = load_match()
team1, team2 = df["team_name"].unique()

st.header("1. Two ways to build a heat map")
st.markdown(
    """
    `mplsoccer` gives you both of the standard approaches:
    """
)
term_tooltip(
    "Binned counts vs. KDE",
    """
    **Binned counts** (`pitch.bin_statistic` + `pitch.heatmap`) divide the pitch into a grid and count events per cell — simple, exact, but the picture changes noticeably depending on where you draw the grid lines, and looks blocky with few bins.

    **Kernel density estimation** (`pitch.kdeplot`) instead sums a small smooth "bump" centred on every point, producing a continuous surface with no artificial bin edges — but it depends on a bandwidth choice (how wide each bump is), and can imply activity in areas with only one or two nearby events.

    Neither is strictly "more correct" — binned counts are easier to reason about statistically (you can literally read off a count), KDE reads better visually and doesn't hide structure inside sparse bins.
    """,
)
st.code(
    """
from mplsoccer import Pitch

pitch = Pitch(line_color='black')

# Binned counts
stats = pitch.bin_statistic(passes.x, passes.y, statistic='count', bins=(6, 5))
fig, ax = pitch.draw()
pitch.heatmap(stats, ax=ax, cmap='Reds')

# Kernel density estimate
fig, ax = pitch.draw()
pitch.kdeplot(passes.x, passes.y, ax=ax, cmap='Reds', fill=True, levels=100)
    """,
    language="python",
)

lucy_passes = df.loc[(df["type_name"] == "Pass") & (df["player_name"] == "Lucy Bronze")]

col1, col2 = st.columns(2)
with col1:
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    pitch1 = Pitch(line_color="black", pitch_color="#0e1117")
    pitch1.draw(ax=ax1)
    stats = pitch1.bin_statistic(lucy_passes["x"], lucy_passes["y"], statistic="count", bins=(6, 5))
    pitch1.heatmap(stats, ax=ax1, cmap="Reds", edgecolor="#0e1117")
    ax1.set_title("Binned counts (6x5 grid)", color="white", fontsize=12)
    fig1.patch.set_alpha(0)
    st.pyplot(fig1)
with col2:
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    pitch2 = Pitch(line_color="black", pitch_color="#0e1117")
    pitch2.draw(ax=ax2)
    pitch2.kdeplot(lucy_passes["x"], lucy_passes["y"], ax=ax2, cmap="Reds", fill=True, levels=100, alpha=0.85)
    ax2.set_title("Kernel density estimate", color="white", fontsize=12)
    fig2.patch.set_alpha(0)
    st.pyplot(fig2)
st.caption(f"Lucy Bronze's {len(lucy_passes)} passes, shown both ways. Same data, two different visual stories.")

st.markdown("---")
st.header("2. Bin count is a real choice, not a default")
st.markdown(
    """
    Move the slider to feel the trade-off: too few bins and everything blurs into one blob; too many and half the grid is empty, one stray pass away from looking "hot".
    """
)

bins_x = st.slider("Bins across the pitch (x)", 3, 20, 6)
bins_y = st.slider("Bins up the pitch (y)", 2, 14, 5)

fig3, ax3 = plt.subplots(figsize=(9, 5.5))
pitch3 = Pitch(line_color="black", pitch_color="#0e1117")
pitch3.draw(ax=ax3)
stats3 = pitch3.bin_statistic(lucy_passes["x"], lucy_passes["y"], statistic="count", bins=(bins_x, bins_y))
pitch3.heatmap(stats3, ax=ax3, cmap="Reds", edgecolor="#0e1117")
pitch3.label_heatmap(stats3, color="white", fontsize=9, ax=ax3, ha="center", va="center")
ax3.set_title(f"Lucy Bronze passes — {bins_x}×{bins_y} bins", color="white", fontsize=13)
fig3.patch.set_alpha(0)
st.pyplot(fig3)

st.markdown("---")
st.header("3. Team comparison")
st.markdown(
    """
    The same technique scales up to a full team: where does each side actually build their passing game from?
    """
)


def team_heatmap(team_name: str, ax: plt.Axes, cmap: str) -> None:
    pitch = Pitch(line_color="black", pitch_color="#0e1117")
    pitch.draw(ax=ax)
    team_passes = df.loc[(df["type_name"] == "Pass") & (df["team_name"] == team_name)]
    pitch.kdeplot(team_passes["x"], team_passes["y"], ax=ax, cmap=cmap, fill=True, levels=100, alpha=0.85)
    ax.set_title(f"{team_name} — all passes", color="white", fontsize=12)


fig4, axes4 = plt.subplots(1, 2, figsize=(11, 5.5))
fig4.patch.set_alpha(0)
team_heatmap(team1, axes4[0], "Reds")
team_heatmap(team2, axes4[1], "Blues")
st.pyplot(fig4)
st.caption(
    "England's passing concentrates on the left side of their own half — matching what the passing network "
    "already told us: McManus, Bronze and Houghton, all deep, doing most of the work."
)

st.markdown("---")
st.header("4. Passes made vs. passes received")
st.markdown(
    """
    A subtler use: comparing where a player **starts** their passes against where they **receive** the ball reveals their role more precisely than either the raw pass map or the passing-network node (which, as the previous page's "False False-Nine" trap showed, only gives you one averaged point).
    """
)

player = st.selectbox("Player", sorted(df.loc[df["team_name"] == team1, "player_name"].dropna().unique()))
made = df.loc[(df["type_name"] == "Pass") & (df["player_name"] == player), ["x", "y"]]
received = df.loc[(df["type_name"] == "Pass") & (df["pass_recipient_name"] == player), ["end_x", "end_y"]]

col1, col2 = st.columns(2)
with col1:
    fig5, ax5 = plt.subplots(figsize=(6, 4))
    pitch5 = Pitch(line_color="black", pitch_color="#0e1117")
    pitch5.draw(ax=ax5)
    if len(made) >= 3:
        pitch5.kdeplot(made["x"], made["y"], ax=ax5, cmap="Oranges", fill=True, levels=100, alpha=0.85)
    else:
        pitch5.scatter(made["x"], made["y"], ax=ax5, color="orange")
    ax5.set_title(f"{player} — passes made ({len(made)})", color="white", fontsize=11)
    fig5.patch.set_alpha(0)
    st.pyplot(fig5)
with col2:
    fig6, ax6 = plt.subplots(figsize=(6, 4))
    pitch6 = Pitch(line_color="black", pitch_color="#0e1117")
    pitch6.draw(ax=ax6)
    if len(received) >= 3:
        pitch6.kdeplot(received["end_x"], received["end_y"], ax=ax6, cmap="Purples", fill=True, levels=100, alpha=0.85)
    else:
        pitch6.scatter(received["end_x"], received["end_y"], ax=ax6, color="purple")
    ax6.set_title(f"{player} — passes received ({len(received)})", color="white", fontsize=11)
    fig6.patch.set_alpha(0)
    st.pyplot(fig6)

st.markdown("---")
st.header("Going further")
st.markdown(
    """
    - **Small samples lie.** A 3-pass sample plotted as a KDE can look just as confident and smooth as a 300-pass one — always check (or show) the underlying count alongside a heat map, the way the labelled bin grid above does.
    - **Bandwidth is the KDE's version of bin count.** `pitch.kdeplot` picks a default automatically (via `seaborn`, which it wraps); for genuinely rigorous comparison between two heat maps, fix the bandwidth explicitly rather than trusting two different automatic choices to agree.
    - **Normalise before comparing across matches.** A team that dominates possession will out-touch an opponent everywhere by sheer event count. If the question is "where does this team *concentrate relative to their own overall activity*", normalise each heat map to sum to 1 (density, not raw count) before comparing — `pitch.bin_statistic(..., normalize=True)` does this directly.
    """
)

st.markdown("---")
col1, col2 = st.columns(2)
with col1:
    if st.button("Back to Passing Networks"):
        st.switch_page("pages/02j_Passing_Networks.py")
with col2:
    if st.button("Next: Danger Passes"):
        st.switch_page("pages/02l_Danger_Passes.py")
