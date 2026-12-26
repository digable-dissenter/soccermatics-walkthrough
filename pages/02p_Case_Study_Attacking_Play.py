import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from mplsoccer import Pitch, Sbopen

from utils.glossary import term_tooltip

st.set_page_config(page_title="Case study: attacking play")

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

st.title("Case study: attacking play")

MATCH_ID = 69301  # England Women's vs Sweden Women's


@st.cache_data
def load_match():
    parser = Sbopen()
    df, _, _, _ = parser.event(MATCH_ID)
    return df


df = load_match()

st.markdown(
    """
    Adding one more layer to a heat map — an arrow per cell showing the *average direction* passes take from there — turns a density plot into something that reveals a player's role, not just their location. This is drawn from a Soccermatics article comparing six 2016-17 Premier League attacking midfielders/wingers this way, using per-90-minute normalised heat maps with directional arrows overlaid: **Philippe Coutinho**, whose dark zone just in front of the box and forward-pointing arrows showed him progressing the ball into danger from the inside-left half-space; **Adam Lallana**, playing a more mobile connecting role, many of his passes feeding into the exact zone Coutinho occupied; **Eden Hazard**, active from a similar area to Coutinho but taking the ball central rather than forward, reflecting Chelsea's greater reliance on dribbling to finish attacks; **Mesut Özil**, whose consistent, ultra-dense central strip and near-vertical arrows into the box made him arguably the Premier League's most reliable line-breaker from that zone; **Dimitri Payet**, generating longer crosses from wide for a counter-attacking side rather than combination play through the middle; and **Riyad Mahrez**, pinned to the right touchline, cutting inside off his favoured left foot.

    Heat maps like these are spatial histograms — each square shows the volume of passes made from that cell, normalised **per 90 minutes**:
    """
)
st.latex(r"\text{Normalised bin value} = \frac{\text{Raw count in bin}}{\text{Minutes played}} \times 90")
st.markdown(
    """
    so that a player who's started every match doesn't simply look more creative than a talented squad player who's featured off the bench.
    """
)

term_tooltip(
    "The bimodal-averaging trap",
    """
    A single average direction can be seriously misleading. Averaging is only a faithful summary when the underlying passes cluster around one direction — if a player actually has **two** distinct passing options from a zone (say, a long diagonal switch and a short ball down the line), the *average* of those two vectors points somewhere in between, into a gap the player essentially never actually passes into.

    Concretely: a switch of $(\\Delta x, \\Delta y) = (10, -30)$ averaged with a line-breaker of $(20, 0)$ gives a mean vector of $(15, -15)$ — a diagonal into the corner of the box that doesn't represent either real pass. This is a version of the **ecological fallacy**: a summary statistic computed over a mixed population describes neither subgroup accurately. Fixing it properly means clustering the directions within each cell (e.g. k-means, or keeping the top-2 directions by variance) rather than collapsing straight to one mean arrow.
    """,
)

st.markdown(
    """
    Building the arrows: compute each pass's displacement, then average the displacement — not just the count — per bin, and draw one arrow per non-empty cell from the bin centre.
    """
)
st.code(
    """
passes['dx'] = passes['end_x'] - passes['x']
passes['dy'] = passes['end_y'] - passes['y']

pitch = Pitch(line_color='black')
count_stat = pitch.bin_statistic(passes.x, passes.y, statistic='count', bins=(6, 5))
dx_stat = pitch.bin_statistic(passes.x, passes.y, values=passes.dx, statistic='mean', bins=(6, 5))
dy_stat = pitch.bin_statistic(passes.x, passes.y, values=passes.dy, statistic='mean', bins=(6, 5))

fig, ax = pitch.draw()
pitch.heatmap(count_stat, ax=ax, cmap='Reds', edgecolor='grey')

# One arrow per non-empty cell, from its centre, in the average pass direction
cx, cy = count_stat['cx'], count_stat['cy']
mask = ~np.isnan(dx_stat['statistic'])
pitch.arrows(
    cx[mask], cy[mask],
    cx[mask] + dx_stat['statistic'][mask], cy[mask] + dy_stat['statistic'][mask],
    color='blue', width=2, ax=ax,
)
plt.show()
    """,
    language="python",
)

bronze_passes = df.loc[(df["type_name"] == "Pass") & (df["player_name"] == "Lucy Bronze")].copy()
bronze_passes["dx"] = bronze_passes["end_x"] - bronze_passes["x"]
bronze_passes["dy"] = bronze_passes["end_y"] - bronze_passes["y"]

fig7, ax7 = plt.subplots(figsize=(9, 5.5))
pitch7 = Pitch(line_color="black", pitch_color="#0e1117")
pitch7.draw(ax=ax7)
count_stat = pitch7.bin_statistic(bronze_passes["x"], bronze_passes["y"], statistic="count", bins=(6, 5))
dx_stat = pitch7.bin_statistic(bronze_passes["x"], bronze_passes["y"], values=bronze_passes["dx"], statistic="mean", bins=(6, 5))
dy_stat = pitch7.bin_statistic(bronze_passes["x"], bronze_passes["y"], values=bronze_passes["dy"], statistic="mean", bins=(6, 5))
pitch7.heatmap(count_stat, ax=ax7, cmap="Reds", edgecolor="#0e1117")

cx, cy = count_stat["cx"], count_stat["cy"]
mask = ~np.isnan(dx_stat["statistic"])
pitch7.arrows(
    cx[mask], cy[mask], cx[mask] + dx_stat["statistic"][mask], cy[mask] + dy_stat["statistic"][mask],
    color="#4c8bf5", width=2, ax=ax7,
)
ax7.set_title("Lucy Bronze — pass volume and average direction per cell", color="white", fontsize=12)
fig7.patch.set_alpha(0)
st.pyplot(fig7)
st.caption(
    "This is one match, not a per-90 season average like the case study above — but the same technique. "
    "Bronze's arrows point forward and inward from deep on the right, consistent with the 'inverted playmaker' "
    "read from her danger-pass numbers earlier in this lesson series."
)

st.markdown("---")
col1, col2 = st.columns(2)
with col1:
    if st.button("Back to Danger Passes"):
        st.switch_page("pages/02l_Danger_Passes.py")
with col2:
    if st.button("Next: Case Study - 5-Second Rule"):
        st.switch_page("pages/02m_Counter_Pressing.py")
