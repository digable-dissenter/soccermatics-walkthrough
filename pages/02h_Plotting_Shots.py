import matplotlib.pyplot as plt
import streamlit as st
from mplsoccer import Pitch, Sbopen, VerticalPitch

st.set_page_config(page_title="Plotting shots")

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

st.title("Plotting shots")

st.markdown(
    """
    [Watch the video](https://youtu.be/GWsK_KWKCas), then work through building a shot map yourself below — live, against the same real match the original tutorial uses.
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

st.header("1. Opening the dataset")
st.markdown(
    """
    We use the `Sbopen` parser from `mplsoccer`. Passing a match id to its `event` method loads the data; the event dataframe `df` is what we'll mostly work with. From it we take the two team names, then filter down to shots.
    """
)
st.code(
    """
from mplsoccer import Pitch, Sbopen, VerticalPitch

parser = Sbopen()
df, related, freeze, tactics = parser.event(69301)

# Get team names
team1, team2 = df.team_name.unique()

# A dataframe of shots
shots = df.loc[df['type_name'] == 'Shot'].set_index('id')
    """,
    language="python",
)

PITCH_LEN_X, PITCH_WIDTH_Y = 120, 80
shots = df.loc[df["type_name"] == "Shot"].set_index("id")

st.markdown("---")
st.header("2. Full-pitch shot map: two approaches")
st.markdown(
    """
    Both teams shoot toward the opposing goal, so raw event coordinates always attack left-to-right. To draw a classic two-team graphic — each side on its own half, facing inward — the away team's coordinates need a 180-degree rotation:
    """
)
st.latex(r"x_{\text{rotated}} = \text{pitchLengthX} - x_{\text{raw}}, \qquad y_{\text{rotated}} = \text{pitchWidthY} - y_{\text{raw}}")

st.subheader("The manual iterative method")
st.markdown(
    """
    The direct approach loops through every shot with `shots.iterrows()`, drawing a `plt.Circle` patch for each one — solid and labelled for goals, translucent otherwise.
    """
)
st.code(
    """
pitch = Pitch(line_color='black')
fig, ax = pitch.draw(figsize=(10, 7))

pitchLengthX, pitchWidthY = 120, 80

for i, shot in shots.iterrows():
    x, y = shot['x'], shot['y']
    goal = shot['outcome_name'] == 'Goal'
    team_name = shot['team_name']
    circleSize = 2

    if team_name == team1:
        shotCircle = plt.Circle((x, y), circleSize, color="red")
        if goal:
            plt.text(x + 1, y - 2, shot['player_name'])
        else:
            shotCircle.set_alpha(.2)
    else:
        # Reverse coordinates so Sweden's shots land on the left half
        shotCircle = plt.Circle((pitchLengthX - x, pitchWidthY - y), circleSize, color="blue")
        if goal:
            plt.text(pitchLengthX - x + 1, pitchWidthY - y - 2, shot['player_name'])
        else:
            shotCircle.set_alpha(.2)
    ax.add_patch(shotCircle)

fig.suptitle("England (red) and Sweden (blue) shots", fontsize=24)
plt.show()
    """,
    language="python",
)
st.markdown(
    """
    **The pitfall:** `iterrows()` is a notoriously slow way to walk a DataFrame — it materialises a new `Series` object on every single iteration. Fine for the ~20-30 shots in one match; a real bottleneck if you scale this to plot thousands of shots across a season.
    """
)

st.subheader("The vectorized `pitch.scatter` method")
st.markdown(
    """
    `pitch.scatter()` takes whole coordinate columns at once, using NumPy under the hood instead of a Python-level loop. Note the shift from a radius-based `circleSize` to an area-based pixel marker size (`s=500`) — the same convention used later when marker size is mapped to xG.
    """
)
st.code(
    """
pitch = Pitch(line_color='black')
fig, ax = pitch.grid(grid_height=0.9, title_height=0.06, axis=False,
                      endnote_height=0.04, title_space=0, endnote_space=0)

mask_england = (df.type_name == 'Shot') & (df.team_name == team1)
df_england = df.loc[mask_england, ['x', 'y', 'outcome_name', 'player_name']]

for i, row in df_england.iterrows():
    if row['outcome_name'] == 'Goal':
        pitch.scatter(row.x, row.y, alpha=1, s=500, color="red", ax=ax['pitch'])
        pitch.annotate(row['player_name'], (row.x + 1, row.y - 2), ax=ax['pitch'], fontsize=12)
    else:
        pitch.scatter(row.x, row.y, alpha=0.2, s=500, color="red", ax=ax['pitch'])

# ... same pattern for Sweden, reversing coordinates: 120 - row.x, 80 - row.y
    """,
    language="python",
)

df_england = df.loc[(df["type_name"] == "Shot") & (df["team_name"] == team1), ["x", "y", "outcome_name", "player_name"]]
df_sweden = df.loc[(df["type_name"] == "Shot") & (df["team_name"] == team2), ["x", "y", "outcome_name", "player_name"]]

pitch = Pitch(line_color="black", pitch_color="#0e1117")
fig, ax = pitch.grid(grid_height=0.9, title_height=0.06, axis=False, endnote_height=0.04, title_space=0, endnote_space=0)
fig.patch.set_alpha(0)

for _, row in df_england.iterrows():
    if row["outcome_name"] == "Goal":
        pitch.scatter(row.x, row.y, alpha=1, s=500, color="red", ax=ax["pitch"])
        pitch.annotate(row["player_name"], (row.x + 1, row.y - 2), ax=ax["pitch"], fontsize=10, color="white")
    else:
        pitch.scatter(row.x, row.y, alpha=0.2, s=500, color="red", ax=ax["pitch"])

for _, row in df_sweden.iterrows():
    rx, ry = PITCH_LEN_X - row.x, PITCH_WIDTH_Y - row.y
    if row["outcome_name"] == "Goal":
        pitch.scatter(rx, ry, alpha=1, s=500, color="#4c8bf5", ax=ax["pitch"])
        pitch.annotate(row["player_name"], (rx + 1, ry - 2), ax=ax["pitch"], fontsize=10, color="white")
    else:
        pitch.scatter(rx, ry, alpha=0.2, s=500, color="#4c8bf5", ax=ax["pitch"])

fig.suptitle(f"{team1} (red) and {team2} (blue) shots", fontsize=20, color="white")
st.pyplot(fig)

st.markdown("---")
st.header("3. Shots on one half")
st.markdown(
    """
    Since shots occur almost exclusively in the attacking third, `VerticalPitch(half=True)` clips the canvas to just that end — a standard shot-map layout that avoids wasting space on the defensive half. This time all shots are plotted in one call, no loop needed.
    """
)
st.code(
    """
pitch = VerticalPitch(line_color='black', half=True)
fig, ax = pitch.grid(grid_height=0.9, title_height=0.06, axis=False,
                      endnote_height=0.04, title_space=0, endnote_space=0)

pitch.scatter(df_england.x, df_england.y, alpha=1, s=500, color="red", ax=ax['pitch'], edgecolors="black")
fig.suptitle("England shots against Sweden", fontsize=30)
plt.show()
    """,
    language="python",
)

vpitch = VerticalPitch(line_color="black", pitch_color="#0e1117", half=True)
fig2, ax2 = vpitch.grid(grid_height=0.9, title_height=0.06, axis=False, endnote_height=0.04, title_space=0, endnote_space=0)
fig2.patch.set_alpha(0)
vpitch.scatter(df_england.x, df_england.y, alpha=1, s=500, color="red", ax=ax2["pitch"], edgecolors="white")
fig2.suptitle(f"{team1} shots against {team2}", fontsize=20, color="white")
st.pyplot(fig2)

st.markdown("---")
st.header("Solving the challenge: Caroline Seger pass map")
st.markdown(
    """
    The original challenge: extract all passes, isolate Caroline Seger's, and plot arrows instead of static markers — fully vectorized, no `for` loop.
    """
)
st.code(
    """
seger_pass_mask = (df['type_name'] == 'Pass') & (df['player_name'] == 'Sara Caroline Seger')
df_seger_passes = df.loc[seger_pass_mask, ['x', 'y', 'end_x', 'end_y', 'outcome_name']]

pitch = Pitch(line_color='black', pitch_color='#f8f9fa')
fig, ax = pitch.grid(grid_height=0.85, title_height=0.06, axis=False,
                      endnote_height=0.04, title_space=0, endnote_space=0)

# In StatsBomb, successful passes have a missing (NaN) outcome_name
completed_mask = df_seger_passes['outcome_name'].isna()

pitch.arrows(
    df_seger_passes.loc[completed_mask, 'x'], df_seger_passes.loc[completed_mask, 'y'],
    df_seger_passes.loc[completed_mask, 'end_x'], df_seger_passes.loc[completed_mask, 'end_y'],
    width=2, headwidth=4, headlength=5, color='#2ec4b6', ax=ax['pitch'], label='Completed',
)
pitch.arrows(
    df_seger_passes.loc[~completed_mask, 'x'], df_seger_passes.loc[~completed_mask, 'y'],
    df_seger_passes.loc[~completed_mask, 'end_x'], df_seger_passes.loc[~completed_mask, 'end_y'],
    width=1.5, headwidth=3, headlength=4, color='#e71d36', alpha=0.6, ax=ax['pitch'], label='Incomplete',
)

ax['pitch'].legend(loc='lower left', facecolor='white', edgecolor='none', fontsize=12)
fig.suptitle("Caroline Seger Pass Map vs England", fontsize=24, y=0.95)
plt.show()
    """,
    language="python",
)

seger_mask = (df["type_name"] == "Pass") & (df["player_name"] == "Sara Caroline Seger")
df_seger = df.loc[seger_mask, ["x", "y", "end_x", "end_y", "outcome_name"]]
completed_mask = df_seger["outcome_name"].isna()

pitch3 = Pitch(line_color="black", pitch_color="#0e1117")
fig3, ax3 = pitch3.grid(grid_height=0.85, title_height=0.06, axis=False, endnote_height=0.04, title_space=0, endnote_space=0)
fig3.patch.set_alpha(0)
pitch3.arrows(
    df_seger.loc[completed_mask, "x"], df_seger.loc[completed_mask, "y"],
    df_seger.loc[completed_mask, "end_x"], df_seger.loc[completed_mask, "end_y"],
    width=2, headwidth=4, headlength=5, color="#2ec4b6", ax=ax3["pitch"], label="Completed",
)
pitch3.arrows(
    df_seger.loc[~completed_mask, "x"], df_seger.loc[~completed_mask, "y"],
    df_seger.loc[~completed_mask, "end_x"], df_seger.loc[~completed_mask, "end_y"],
    width=1.5, headwidth=3, headlength=4, color="#e71d36", alpha=0.6, ax=ax3["pitch"], label="Incomplete",
)
ax3["pitch"].legend(loc="lower left", facecolor="white", edgecolor="none", fontsize=10)
fig3.suptitle(f"Caroline Seger pass map vs {team1}", fontsize=18, color="white")
st.pyplot(fig3)
st.caption(f"{completed_mask.sum()} completed, {(~completed_mask).sum()} incomplete, out of {len(df_seger)} total passes.")

st.markdown("---")
st.header("Going further: a pass heat map")
st.markdown(
    """
    Individual arrows get cluttered fast for a player with a busy game. A kernel density estimate of every pass origin gives a cleaner picture of where Seger — and Sweden as a whole — actually operated from.
    """
)
st.code(
    """
pitch = Pitch(line_color='black')
fig, ax = pitch.draw(figsize=(8, 5))
pitch.kdeplot(df_seger_passes.x, df_seger_passes.y, ax=ax, cmap='Reds', fill=True, levels=100)
    """,
    language="python",
)

col1, col2 = st.columns(2)
with col1:
    fig4, ax4 = plt.subplots(figsize=(6, 4))
    pitch4 = Pitch(line_color="black", pitch_color="#0e1117")
    pitch4.draw(ax=ax4)
    pitch4.kdeplot(df_seger["x"], df_seger["y"], ax=ax4, cmap="Reds", fill=True, levels=100, alpha=0.85)
    ax4.set_title("Caroline Seger's passes", color="white", fontsize=12)
    fig4.patch.set_alpha(0)
    st.pyplot(fig4)
with col2:
    sweden_passes = df.loc[(df["type_name"] == "Pass") & (df["team_name"] == team2)]
    fig5, ax5 = plt.subplots(figsize=(6, 4))
    pitch5 = Pitch(line_color="black", pitch_color="#0e1117")
    pitch5.draw(ax=ax5)
    pitch5.kdeplot(sweden_passes["x"], sweden_passes["y"], ax=ax5, cmap="Blues", fill=True, levels=100, alpha=0.85)
    ax5.set_title(f"{team2} — all passes", color="white", fontsize=12)
    fig5.patch.set_alpha(0)
    st.pyplot(fig5)

st.caption(
    "Seger's passes cluster centrally in Sweden's own half — consistent with a deep-lying playmaker role, "
    "echoing the Expected Threat discussion on the Resources page."
)

st.markdown("---")
col1, col2 = st.columns(2)
with col1:
    if st.button("Back to Visualising Football"):
        st.switch_page("pages/02f_Visualising_Football.py")
with col2:
    if st.button("Next: Plotting Passes"):
        st.switch_page("pages/02i_Plotting_Passes.py")
