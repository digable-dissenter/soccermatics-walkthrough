import matplotlib.pyplot as plt
import streamlit as st
from mplsoccer import Pitch, Sbopen

st.set_page_config(page_title="Plotting passes")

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

st.title("Plotting passes")
st.subheader("Making a pass map using StatsBomb data")

MATCH_ID = 69301  # England Women's vs Sweden Women's


@st.cache_data
def load_match():
    parser = Sbopen()
    df, _, _, _ = parser.event(MATCH_ID)
    return df


df = load_match()

st.header("1. Opening the dataset")
st.markdown(
    """
    We open the data with `Sbopen`, then filter the dataframe down to passes — removing throw-ins, which are technically tagged as a pass sub-type but aren't the open-play passing we're interested in here.
    """
)
st.code(
    """
import matplotlib.pyplot as plt
from mplsoccer import Pitch, Sbopen

parser = Sbopen()
df, related, freeze, tactics = parser.event(69301)

passes = df.loc[df['type_name'] == 'Pass'].loc[df['sub_type_name'] != 'Throw-in'].set_index('id')
    """,
    language="python",
)

passes = df.loc[df["type_name"] == "Pass"].loc[df["sub_type_name"] != "Throw-in"].set_index("id")

st.markdown("---")
st.header("2. The iterative solution")
st.markdown(
    """
    Draw the pitch, then loop through every pass. If it was made by Lucy Bronze, plot a translucent circle at the start point, and an arrow from start to end — the arrow's direction and length come from the difference between end and start coordinates.
    """
)
st.code(
    """
pitch = Pitch(line_color='black')
fig, ax = pitch.draw(figsize=(10, 7))

for i, thepass in passes.iterrows():
    if thepass['player_name'] == 'Lucy Bronze':
        x, y = thepass['x'], thepass['y']

        passCircle = plt.Circle((x, y), 2, color="blue")
        passCircle.set_alpha(.2)
        ax.add_patch(passCircle)

        dx = thepass['end_x'] - x
        dy = thepass['end_y'] - y
        passArrow = plt.Arrow(x, y, dx, dy, width=3, color="blue")
        ax.add_patch(passArrow)

ax.set_title("Lucy Bronze passes against Sweden", fontsize=24)
plt.show()
    """,
    language="python",
)

st.markdown("---")
st.header("3. The `mplsoccer` solution")
st.markdown(
    """
    Filter down to Lucy Bronze's passes and keep only the coordinate columns needed. `pitch.arrows()` draws every pass in one vectorized call; `pitch.scatter()` draws the start-point circles the same way.
    """
)
st.code(
    """
mask_bronze = (df.type_name == 'Pass') & (df.player_name == "Lucy Bronze")
df_pass = df.loc[mask_bronze, ['x', 'y', 'end_x', 'end_y']]

pitch = Pitch(line_color='black')
fig, ax = pitch.grid(grid_height=0.9, title_height=0.06, axis=False,
                      endnote_height=0.04, title_space=0, endnote_space=0)

pitch.arrows(df_pass.x, df_pass.y, df_pass.end_x, df_pass.end_y, color="blue", ax=ax['pitch'])
pitch.scatter(df_pass.x, df_pass.y, alpha=0.2, s=500, color="blue", ax=ax['pitch'])

fig.suptitle("Lucy Bronze passes against Sweden", fontsize=30)
plt.show()
    """,
    language="python",
)

mask_bronze = (df["type_name"] == "Pass") & (df["player_name"] == "Lucy Bronze")
df_pass = df.loc[mask_bronze, ["x", "y", "end_x", "end_y"]]

pitch = Pitch(line_color="black", pitch_color="#0e1117")
fig, ax = pitch.grid(grid_height=0.9, title_height=0.06, axis=False, endnote_height=0.04, title_space=0, endnote_space=0)
fig.patch.set_alpha(0)
pitch.arrows(df_pass.x, df_pass.y, df_pass.end_x, df_pass.end_y, color="#4c8bf5", ax=ax["pitch"])
pitch.scatter(df_pass.x, df_pass.y, alpha=0.2, s=500, color="#4c8bf5", ax=ax["pitch"])
fig.suptitle("Lucy Bronze passes against Sweden", fontsize=20, color="white")
st.pyplot(fig)
st.caption(f"{len(df_pass)} open-play passes made by Lucy Bronze against Sweden.")

st.markdown("---")
st.header("4. Plotting multiple pass maps on one figure")
st.markdown(
    """
    `mplsoccer` can draw multiple pitches on one figure via `pitch.grid(ncols=..., nrows=...)`. Here we plot a small pass map for every England player in a 4×4 grid — filter out England's non-throw-in passes, get the unique list of passers, then loop over `(name, ax)` pairs, plotting each player's passes on their own axis. Any unused grid cells (there were only 14 passers, not 16) get removed at the end.
    """
)
st.code(
    """
mask_england = (df.type_name == 'Pass') & (df.team_name == "England Women's") & (df.sub_type_name != "Throw-in")
df_passes = df.loc[mask_england, ['x', 'y', 'end_x', 'end_y', 'player_name']]
names = df_passes['player_name'].unique()

pitch = Pitch(line_color='black', pad_top=20)
fig, axs = pitch.grid(ncols=4, nrows=4, grid_height=0.85, title_height=0.06, axis=False,
                       endnote_height=0.04, title_space=0.04, endnote_space=0.01)

for name, ax in zip(names, axs['pitch'].flat[:len(names)]):
    ax.text(60, -10, name, ha='center', va='center', fontsize=14)
    player_df = df_passes.loc[df_passes["player_name"] == name]
    pitch.scatter(player_df.x, player_df.y, alpha=0.2, s=50, color="blue", ax=ax)
    pitch.arrows(player_df.x, player_df.y, player_df.end_x, player_df.end_y, color="blue", ax=ax, width=1)

# During the 2019 World Cup only 3 substitutions were allowed, so fewer than 16 players pass the ball
for ax in axs['pitch'][-1, 16 - len(names):]:
    ax.remove()

axs['title'].text(0.5, 0.5, 'England passes against Sweden', ha='center', va='center', fontsize=30)
plt.show()
    """,
    language="python",
)

mask_england = (df["type_name"] == "Pass") & (df["team_name"] == "England Women's") & (df["sub_type_name"] != "Throw-in")
df_passes = df.loc[mask_england, ["x", "y", "end_x", "end_y", "player_name"]]
names = df_passes["player_name"].unique()

pitch2 = Pitch(line_color="black", pitch_color="#0e1117", pad_top=20)
fig2, axs2 = pitch2.grid(
    ncols=4, nrows=4, grid_height=0.85, title_height=0.06, axis=False,
    endnote_height=0.04, title_space=0.04, endnote_space=0.01,
)
fig2.patch.set_alpha(0)

for name, pax in zip(names, axs2["pitch"].flat[: len(names)]):
    pax.text(60, -10, name, ha="center", va="center", fontsize=11, color="white")
    player_df = df_passes.loc[df_passes["player_name"] == name]
    pitch2.scatter(player_df.x, player_df.y, alpha=0.2, s=50, color="#4c8bf5", ax=pax)
    pitch2.arrows(player_df.x, player_df.y, player_df.end_x, player_df.end_y, color="#4c8bf5", ax=pax, width=1)

for pax in axs2["pitch"].flat[len(names) :]:
    pax.remove()

axs2["title"].text(0.5, 0.5, "England passes against Sweden", ha="center", va="center", fontsize=22, color="white")
st.pyplot(fig2)
st.caption(
    "Only 14 grid cells are filled — during the 2019 World Cup only 3 substitutions were allowed per team, "
    "so fewer than 16 players ever touched the ball."
)

st.markdown("---")
col1, col2 = st.columns(2)
with col1:
    if st.button("Back to Plotting Shots"):
        st.switch_page("pages/02h_Plotting_Shots.py")
with col2:
    if st.button("Next: Passing Networks"):
        st.switch_page("pages/02j_Passing_Networks.py")
