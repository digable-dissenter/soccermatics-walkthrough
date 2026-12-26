import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from mplsoccer import Pitch, Sbopen

from utils.glossary import term_tooltip

st.set_page_config(page_title="Passing networks")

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

st.title("Passing networks")

st.markdown(
    """
    Here we look at how to create a passing network and measure centralisation — is one player hogging the ball?

    [Watch the video](https://youtu.be/dwJAZY1oJzA)
    """
)

MATCH_ID = 69301  # England Women's vs Sweden Women's


@st.cache_data
def load_match():
    parser = Sbopen()
    df, _, _, _ = parser.event(MATCH_ID)
    return df


df = load_match()

st.header("1. Opening the dataset and preparing the data")
st.markdown(
    """
    For passing networks we use only accurate/successful passes made by a team **up to the first substitution** — this is one reasonable starting point; there are several possible variations. We need pass start/end location and the passer/recipient names. To keep the plot readable we annotate players by surname only.

    **Careful with this simplification:** it works for this England Women's side because every surname is single-barrelled. It breaks down elsewhere — Lionel Messi's full StatsBomb name is *Lionel Andrés Messi Cuccittini*, so this exact code would label him "Cuccittini" on his own passing network.
    """
)
st.code(
    """
import numpy as np
import pandas as pd
from mplsoccer import Pitch, Sbopen

parser = Sbopen()
df, related, freeze, tactics = parser.event(69301)

# Index of England's first substitution
sub = df.loc[df["type_name"] == "Substitution"].loc[df["team_name"] == "England Women's"].iloc[0]["index"]

# Successful England passes before that substitution
mask_england = (
    (df.type_name == 'Pass') & (df.team_name == "England Women's") &
    (df.index < sub) & (df.outcome_name.isnull()) & (df.sub_type_name != "Throw-in")
)
df_pass = df.loc[mask_england, ['x', 'y', 'end_x', 'end_y', "player_name", "pass_recipient_name"]]

df_pass["player_name"] = df_pass["player_name"].apply(lambda x: str(x).split()[-1])
df_pass["pass_recipient_name"] = df_pass["pass_recipient_name"].apply(lambda x: str(x).split()[-1])
    """,
    language="python",
)

sub_idx = df.loc[df["type_name"] == "Substitution"].loc[df["team_name"] == "England Women's"].iloc[0]["index"]
mask_england = (
    (df["type_name"] == "Pass")
    & (df["team_name"] == "England Women's")
    & (df["index"] < sub_idx)
    & (df["outcome_name"].isnull())
    & (df["sub_type_name"] != "Throw-in")
)
df_pass = df.loc[mask_england, ["x", "y", "end_x", "end_y", "player_name", "pass_recipient_name"]].copy()
df_pass["player_name"] = df_pass["player_name"].apply(lambda x: str(x).split()[-1])
df_pass["pass_recipient_name"] = df_pass["pass_recipient_name"].apply(lambda x: str(x).split()[-1])

st.markdown("---")
st.header("2. Node location and size")
st.markdown(
    """
    Each node's position is the average of every location a player passed *from* and received a pass *at*. Node size is proportional to the number of passes made.
    """
)
st.code(
    """
scatter_df = pd.DataFrame()
for i, name in enumerate(df_pass["player_name"].unique()):
    passx = df_pass.loc[df_pass["player_name"] == name]["x"].to_numpy()
    recx = df_pass.loc[df_pass["pass_recipient_name"] == name]["end_x"].to_numpy()
    passy = df_pass.loc[df_pass["player_name"] == name]["y"].to_numpy()
    recy = df_pass.loc[df_pass["pass_recipient_name"] == name]["end_y"].to_numpy()

    scatter_df.at[i, "player_name"] = name
    scatter_df.at[i, "x"] = np.mean(np.concatenate([passx, recx]))
    scatter_df.at[i, "y"] = np.mean(np.concatenate([passy, recy]))
    scatter_df.at[i, "no"] = df_pass.loc[df_pass["player_name"] == name].count().iloc[0]

scatter_df['marker_size'] = (scatter_df['no'] / scatter_df['no'].max() * 1500)
    """,
    language="python",
)


def build_scatter_df(pass_df: pd.DataFrame) -> pd.DataFrame:
    scatter_df = pd.DataFrame()
    for i, name in enumerate(pass_df["player_name"].unique()):
        passx = pass_df.loc[pass_df["player_name"] == name]["x"].to_numpy()
        recx = pass_df.loc[pass_df["pass_recipient_name"] == name]["end_x"].to_numpy()
        passy = pass_df.loc[pass_df["player_name"] == name]["y"].to_numpy()
        recy = pass_df.loc[pass_df["pass_recipient_name"] == name]["end_y"].to_numpy()

        scatter_df.at[i, "player_name"] = name
        scatter_df.at[i, "x"] = np.mean(np.concatenate([passx, recx])) if len(passx) + len(recx) else np.nan
        scatter_df.at[i, "y"] = np.mean(np.concatenate([passy, recy])) if len(passy) + len(recy) else np.nan
        scatter_df.at[i, "no"] = pass_df.loc[pass_df["player_name"] == name].shape[0]

    scatter_df = scatter_df.dropna()
    scatter_df["marker_size"] = scatter_df["no"] / scatter_df["no"].max() * 1500
    return scatter_df


def build_lines_df(pass_df: pd.DataFrame, threshold: int = 2) -> pd.DataFrame:
    pass_df = pass_df.copy()
    pass_df["pair_key"] = pass_df.apply(
        lambda x: "_".join(sorted([x["player_name"], x["pass_recipient_name"]])), axis=1
    )
    lines_df = pass_df.groupby(["pair_key"]).x.count().reset_index()
    lines_df.rename({"x": "pass_count"}, axis="columns", inplace=True)
    return lines_df[lines_df["pass_count"] > threshold]


scatter_df = build_scatter_df(df_pass)

fig1, ax1 = plt.subplots(figsize=(9, 6))
pitch1 = Pitch(line_color="grey", pitch_color="#0e1117")
pitch1.draw(ax=ax1)
pitch1.scatter(
    scatter_df.x, scatter_df.y, s=scatter_df.marker_size, color="red", edgecolors="grey",
    linewidth=1, alpha=1, ax=ax1, zorder=3,
)
for _, row in scatter_df.iterrows():
    pitch1.annotate(row.player_name, xy=(row.x, row.y), c="white", va="center", ha="center", weight="bold", size=13, ax=ax1, zorder=4)
fig1.suptitle("Nodes location — England", fontsize=20, color="white")
fig1.patch.set_alpha(0)
st.pyplot(fig1)

st.markdown("---")
st.header("3. Edge width")
st.markdown(
    """
    Group passes by the sorted pair of (passer, recipient), count them, and keep only pairs above a threshold — here, more than 2 passes between them. Try different thresholds; the right one depends on the message you want the visual to carry.
    """
)
st.code(
    """
df_pass["pair_key"] = df_pass.apply(
    lambda x: "_".join(sorted([x["player_name"], x["pass_recipient_name"]])), axis=1
)
lines_df = df_pass.groupby(["pair_key"]).x.count().reset_index()
lines_df.rename({'x': 'pass_count'}, axis='columns', inplace=True)
lines_df = lines_df[lines_df['pass_count'] > 2]
    """,
    language="python",
)

threshold = st.slider("Minimum passes between a pair to draw an edge", 1, 10, 2)
lines_df = build_lines_df(df_pass, threshold=threshold)

fig2, ax2 = plt.subplots(figsize=(9, 6))
pitch2 = Pitch(line_color="grey", pitch_color="#0e1117")
pitch2.draw(ax=ax2)
for _, row in lines_df.iterrows():
    player1, player2 = row["pair_key"].split("_")
    if player1 not in scatter_df["player_name"].values or player2 not in scatter_df["player_name"].values:
        continue
    p1 = scatter_df.loc[scatter_df["player_name"] == player1].iloc[0]
    p2 = scatter_df.loc[scatter_df["player_name"] == player2].iloc[0]
    line_width = row["pass_count"] / lines_df["pass_count"].max() * 10
    pitch2.lines(p1.x, p1.y, p2.x, p2.y, alpha=1, lw=line_width, zorder=2, color="red", ax=ax2)
pitch2.scatter(
    scatter_df.x, scatter_df.y, s=scatter_df.marker_size, color="red", edgecolors="grey",
    linewidth=1, alpha=1, ax=ax2, zorder=3,
)
for _, row in scatter_df.iterrows():
    pitch2.annotate(row.player_name, xy=(row.x, row.y), c="white", va="center", ha="center", weight="bold", size=13, ax=ax2, zorder=4)
fig2.suptitle("England passing network against Sweden", fontsize=20, color="white")
fig2.patch.set_alpha(0)
st.pyplot(fig2)

st.markdown("---")
st.header("4. Centralisation")
st.markdown(
    """
    The centralisation index asks: how much does this team's passing structure depend on one player? We sum, for every player, the gap between the busiest passer's count and their own count, then divide by a fixed denominator.
    """
)
st.code(
    """
no_passes = df_pass.groupby(['player_name']).x.count().reset_index()
no_passes.rename({'x': 'pass_count'}, axis='columns', inplace=True)

max_no = no_passes["pass_count"].max()
denominator = 10 * no_passes["pass_count"].sum()  # 10 = (11 players) - 1
nominator = (max_no - no_passes["pass_count"]).sum()

centralisation_index = nominator / denominator
print("Centralisation index is ", centralisation_index)
    """,
    language="python",
)
term_tooltip(
    "Why the denominator is fixed at 10, not (N-2)",
    """
    Some write-ups of this index show the denominator as $(N-2) \\cdot \\sum P_i$. That doesn't match the code above, and doesn't reproduce its own stated result.

    The code hardcodes `10`, i.e. $(N-1)$ for an 11-player side — and $(N-1)$ is exactly what the index's original source, Grund (2012), specifies. Recomputed on this match's real data: $N=11$ players actually made a pass, $(N-1) \\times \\sum P_i$ reproduces the stated **0.07** exactly, while $(N-2) \\times \\sum P_i$ gives **0.078** — a different number.
    """,
)

no_passes = df_pass.groupby(["player_name"]).x.count().reset_index()
no_passes.rename({"x": "pass_count"}, axis="columns", inplace=True)
max_no = no_passes["pass_count"].max()
denominator = 10 * no_passes["pass_count"].sum()
nominator = (max_no - no_passes["pass_count"]).sum()
centralisation_index = nominator / denominator

col1, col2 = st.columns(2)
with col1:
    st.metric("Centralisation index", f"{centralisation_index:.3f}")
with col2:
    st.metric("Busiest passer", f"{no_passes.loc[no_passes['pass_count'].idxmax(), 'player_name']} ({int(max_no)} passes)")

st.markdown(
    """
    An index this low (7%) is a highly decentralised, democratic passing structure — the ball-progression burden is spread across McManus, Bronze, Kirby and Houghton rather than funnelled through one playmaker. Run the same code on 2012 Italy and the index climbs sharply, reflecting a network built almost entirely around Andrea Pirlo — a clear single point of failure if an opponent manages to mark him out of the game.
    """
)

st.markdown("---")
st.header("Solving the challenge: forward-only passing network")
st.markdown(
    """
    A pass is structurally "forward" if it ends further up the pitch than it started: `end_x > x`. Filtering to just those passes, before building nodes and edges the same way as above, shows who's actually responsible for driving the team upfield rather than just recycling possession sideways or backward.
    """
)
st.code(
    """
df_forward_pass = df_pass.loc[df_pass['end_x'] > df_pass['x']]
# ... pass df_forward_pass into the same node/edge/plotting code as above
    """,
    language="python",
)

df_forward = df_pass.loc[df_pass["end_x"] > df_pass["x"]]
forward_scatter = build_scatter_df(df_forward)
forward_lines = build_lines_df(df_forward, threshold=1)

fig3, ax3 = plt.subplots(figsize=(9, 6))
pitch3 = Pitch(line_color="grey", pitch_color="#0e1117")
pitch3.draw(ax=ax3)
for _, row in forward_lines.iterrows():
    player1, player2 = row["pair_key"].split("_")
    if player1 not in forward_scatter["player_name"].values or player2 not in forward_scatter["player_name"].values:
        continue
    p1 = forward_scatter.loc[forward_scatter["player_name"] == player1].iloc[0]
    p2 = forward_scatter.loc[forward_scatter["player_name"] == player2].iloc[0]
    line_width = row["pass_count"] / forward_lines["pass_count"].max() * 10
    pitch3.lines(p1.x, p1.y, p2.x, p2.y, alpha=1, lw=line_width, zorder=2, color="#2ec4b6", ax=ax3)
pitch3.scatter(
    forward_scatter.x, forward_scatter.y, s=forward_scatter.marker_size, color="#2ec4b6", edgecolors="grey",
    linewidth=1, alpha=1, ax=ax3, zorder=3,
)
for _, row in forward_scatter.iterrows():
    pitch3.annotate(row.player_name, xy=(row.x, row.y), c="black", va="center", ha="center", weight="bold", size=13, ax=ax3, zorder=4)
fig3.suptitle("England forward-passing network against Sweden", fontsize=18, color="white")
fig3.patch.set_alpha(0)
st.pyplot(fig3)
st.caption(
    f"{len(df_forward)} of {len(df_pass)} passes were forward. McManus, Bronze and Houghton — all from deep — "
    "supply most of the team's forward progression, not the front players."
)

st.markdown("---")
st.header("Going further")

st.subheader("The temporal boundary rule")
st.markdown(
    """
    A passing network maps the structural chemistry of one specific tactical grouping. Once a substitution happens, responsibilities and positions shift — aggregating across substitutions pulls nodes toward the pitch centre as different players rotate through the same role, blurring the team's actual shape. For a full 90 minutes, compute separate networks per **tactical epoch** (e.g. starting XI up to the first sub, then post-sub) rather than lumping everything into one graphic.
    """
)

st.subheader("The 'False False-Nine' trap and z-ordering")
st.markdown(
    """
    A node is a spatial average over the whole window, so it hides dispersion: a striker who splits time between dropping deep and staying on the last defender's shoulder gets a node sitting in the centre circle — falsely suggesting a False-Nine role they didn't really play.

    Separately, notice the explicit `zorder` values above: lines at 2, nodes at 3, labels at 4. Skip this and matplotlib draws elements in script order, which can bury player names under thick red edges.
    """
)

st.subheader("Undirected vs. directed graphs")
st.markdown(
    """
    `sorted([player_name, pass_recipient_name])` merges `Bronze → Scott` and `Scott → Bronze` into one shared edge — an **undirected** graph. That's simpler to read but hides asymmetry: a wing-back might frequently pass back to a centre-back under pressure while rarely receiving the ball back. To expose that, skip the `sorted()` call and draw each direction separately with `pitch.arrows()` instead of `pitch.lines()`.
    """
)
st.code(
    """
# Directed version: keep passer -> recipient order instead of sorting it away
directed = df_pass.groupby(['player_name', 'pass_recipient_name']).size().reset_index(name='pass_count')
directed = directed[directed['pass_count'] > 2]

for _, row in directed.iterrows():
    p1 = scatter_df.loc[scatter_df['player_name'] == row['player_name']].iloc[0]
    p2 = scatter_df.loc[scatter_df['player_name'] == row['pass_recipient_name']].iloc[0]
    pitch.arrows(p1.x, p1.y, p2.x, p2.y, width=row['pass_count'] / directed['pass_count'].max() * 6, color='red', ax=ax)
    """,
    language="python",
)

st.markdown(
    """
    Draw that literally, though, and it looks broken: the two arrows for any two-way pair (`Bronze → Scott` and `Scott → Bronze`) sit exactly on top of each other, so it just reads as one thick, unreadable double-line rather than two distinguishable directions.

    The fix is a small piece of geometry: nudge each arrow of a pair sideways, perpendicular to the line between the two players, so the two directions run as visibly parallel channels instead of overlapping. Whether to offset along x or y depends on whether the pair sits mostly vertically or mostly horizontally on the pitch — a steep pair (like a centre-back to a holding midfielder) needs a horizontal nudge; a flat, sideways pair (two centre-backs) needs a vertical one.
    """
)
term_tooltip(
    "Why node placement doesn't need this same fix",
    """
    You might wonder why the node position itself — `build_scatter_df` above — doesn't have the equivalent bug some write-ups warn about: a striker's node collapsing deep because it's built only from where they *started* passes, never where they *received* them.

    It doesn't apply here because `build_scatter_df` already averages **both** `x`/`y` (pass origins) *and* `end_x`/`end_y` for every pass a player is the recipient of — origins and receptions combined, not origins alone. A forward who mostly receives the ball high and rarely passes from deep still gets pulled toward where they actually operate. Worth checking this explicitly on any passing-network code you didn't write yourself, since getting it wrong silently drags every forward's node too deep.
    """,
)
st.code(
    """
def offset_directed_arrows(pass_df, scatter_df, min_passes=2, shift=1.5):
    directed = pass_df.groupby(['player_name', 'pass_recipient_name']).size().reset_index(name='pass_count')
    directed = directed[directed['pass_count'] > min_passes]

    arrows = []
    for _, row in directed.iterrows():
        p1 = scatter_df.loc[scatter_df['player_name'] == row['player_name']].iloc[0]
        p2 = scatter_df.loc[scatter_df['player_name'] == row['pass_recipient_name']].iloc[0]
        dx, dy = p2.x - p1.x, p2.y - p1.y
        slope = abs(dy / dx) if dx != 0 else float('inf')

        if slope > 0.5:  # mostly vertical interaction -> separate the two arrows sideways
            off_x, off_y = (shift if dy > 0 else -shift), 0
        else:  # mostly horizontal interaction -> separate them vertically
            off_x, off_y = 0, (shift if dx > 0 else -shift)

        arrows.append((p1.x + off_x, p1.y + off_y, p2.x + off_x, p2.y + off_y, row['pass_count']))
    return arrows
    """,
    language="python",
)


def offset_directed_arrows(pass_df: pd.DataFrame, scatter_df: pd.DataFrame, min_passes: int = 2, shift: float = 1.5):
    directed = pass_df.groupby(["player_name", "pass_recipient_name"]).size().reset_index(name="pass_count")
    directed = directed[directed["pass_count"] > min_passes]

    arrows = []
    for _, row in directed.iterrows():
        if row["player_name"] not in scatter_df["player_name"].values or row["pass_recipient_name"] not in scatter_df["player_name"].values:
            continue
        p1 = scatter_df.loc[scatter_df["player_name"] == row["player_name"]].iloc[0]
        p2 = scatter_df.loc[scatter_df["player_name"] == row["pass_recipient_name"]].iloc[0]
        dx, dy = p2.x - p1.x, p2.y - p1.y
        slope = abs(dy / dx) if dx != 0 else float("inf")

        if slope > 0.5:
            off_x, off_y = (shift if dy > 0 else -shift), 0
        else:
            off_x, off_y = 0, (shift if dx > 0 else -shift)

        arrows.append((p1.x + off_x, p1.y + off_y, p2.x + off_x, p2.y + off_y, row["pass_count"]))
    return arrows


directed_arrows = offset_directed_arrows(df_pass, scatter_df)

fig9, ax9 = plt.subplots(figsize=(9, 6))
pitch9 = Pitch(line_color="grey", pitch_color="#0e1117")
pitch9.draw(ax=ax9)
max_directed = max(a[4] for a in directed_arrows) if directed_arrows else 1
for x1, y1, x2, y2, count in directed_arrows:
    pitch9.arrows(x1, y1, x2, y2, width=count / max_directed * 6, color="#ff6b6b", ax=ax9, zorder=2)
pitch9.scatter(
    scatter_df.x, scatter_df.y, s=scatter_df.marker_size, color="red", edgecolors="grey",
    linewidth=1, alpha=1, ax=ax9, zorder=3,
)
for _, row in scatter_df.iterrows():
    pitch9.annotate(row.player_name, xy=(row.x, row.y), c="white", va="center", ha="center", weight="bold", size=13, ax=ax9, zorder=4)
fig9.suptitle("England's directed passing network, offset arrows", fontsize=16, color="white")
fig9.patch.set_alpha(0)
st.pyplot(fig9)
st.caption(
    f"{len(directed_arrows)} directed edges (>2 passes each direction), each pair's two arrows nudged apart so both "
    "directions stay readable instead of overlapping into one line."
)

st.subheader("Node position: median vs. mean")
st.markdown(
    """
    The average-position node has a second, subtler failure mode beyond the False False-Nine trap above: **outliers drag the mean**. A player who passes almost exclusively from their own third, but strays into the final third for two or three passes, gets pulled noticeably further upfield than where they actually spent the match. A **median** coordinate is far less sensitive to a handful of stray passes — swap `np.mean` for `np.median` in `build_scatter_df` above and the node snaps back to where the player actually operated most of the time.
    """
)

st.subheader("From counting passes to valuing them")
st.markdown(
    """
    Everything above treats every completed pass as worth the same: one edge, one unit. Modern passing-network templates instead colour nodes and edges by how much a pass actually *helped* — using a few different value models, in roughly this order of sophistication:
    """
)
st.markdown(
    """
    - **xGChain** — credits every player involved in a possession with the full xG of whatever shot ended it. Simple, but a sideways pass between two centre-backs gets the same credit as the line-breaking ball that actually unlocked the defence, as long as they're in the same possession.
    - **Expected Threat (xT)** — a Markov-chain model (covered later in this course) that grids the pitch and values a pass by the change in scoring probability between its start and end zone. A backwards pass in your own half scores close to zero; a pass that breaks into zone 14 spikes. This is what StatsBomb's OBV, The Athletic's Possession Value (PV, built by Stats Perform), and most modern "value-layer" pass maps are built on.
    - **OBV / PV / VAEP** — machine-learned possession-value models. Conceptually similar to xT (value = probability shift), but learned from far more context than just start/end grid cell, and typically evaluated over a short forward window (StatsBomb's OBV) or a longer trailing context window (PV, which looks back over the last 10 actions).
    """
)
term_tooltip(
    "Why edge-thickness normalisation can mislead",
    """
    Industry templates often cap edge thickness at a historical percentile — e.g. StatsBomb normalises pairwise pass counts against five seasons of top-five-league data, where the 99th percentile sits at just **16 passes between a pair**. Set that as your visual maximum and even a genuinely huge single-match connection (20+ passes between two players, as below) reads as merely "thick", not "off the charts" — the percentile was calibrated for a *typical* match, not necessarily this one.
    """,
)

st.subheader("Percentile-based edge filtering")
st.markdown(
    """
    Section 3 above used a fixed, manually-chosen pass-count threshold. A more principled version sets the threshold from the data itself — draw an edge only if that pair's pass count clears a high percentile of *all* pairs in the match, rather than an arbitrary round number.

    **One honest limitation:** the real templates above compute that percentile from five seasons of top-five-league data — tens of thousands of matches. We only have this one match, so the percentile below is relative to *this match's own* pair distribution, not a league-wide historical baseline. The shape of the idea is identical; the reference population is much smaller.
    """
)
st.code(
    """
import numpy as np

all_pairs = build_lines_df(df_pass, threshold=0)  # every pair, no filtering
percentile_cutoff = np.percentile(all_pairs['pass_count'], 90)

lines_df = all_pairs[all_pairs['pass_count'] >= percentile_cutoff]
    """,
    language="python",
)

all_pairs = build_lines_df(df_pass, threshold=0)
percentile_cutoff = float(np.percentile(all_pairs["pass_count"], 90))
percentile_lines = all_pairs[all_pairs["pass_count"] >= percentile_cutoff]

col1, col2 = st.columns(2)
with col1:
    st.metric("90th-percentile pass-count cutoff", f"{percentile_cutoff:.1f}")
with col2:
    st.metric("Pairs surviving the filter", f"{len(percentile_lines)} of {len(all_pairs)}")

fig8, ax8 = plt.subplots(figsize=(9, 6))
pitch8 = Pitch(line_color="grey", pitch_color="#0e1117")
pitch8.draw(ax=ax8)
for _, row in percentile_lines.iterrows():
    player1, player2 = row["pair_key"].split("_")
    if player1 not in scatter_df["player_name"].values or player2 not in scatter_df["player_name"].values:
        continue
    p1 = scatter_df.loc[scatter_df["player_name"] == player1].iloc[0]
    p2 = scatter_df.loc[scatter_df["player_name"] == player2].iloc[0]
    line_width = row["pass_count"] / percentile_lines["pass_count"].max() * 10
    pitch8.lines(p1.x, p1.y, p2.x, p2.y, alpha=1, lw=line_width, zorder=2, color="#ffb703", ax=ax8)
pitch8.scatter(
    scatter_df.x, scatter_df.y, s=scatter_df.marker_size, color="red", edgecolors="grey",
    linewidth=1, alpha=1, ax=ax8, zorder=3,
)
for _, row in scatter_df.iterrows():
    pitch8.annotate(row.player_name, xy=(row.x, row.y), c="white", va="center", ha="center", weight="bold", size=13, ax=ax8, zorder=4)
fig8.suptitle("England's top-decile pass pairs, this match", fontsize=18, color="white")
fig8.patch.set_alpha(0)
st.pyplot(fig8)
st.caption(
    f"Only the {len(percentile_lines)} pairs at or above the {percentile_cutoff:.0f}-pass, 90th-percentile mark survive — "
    "a stricter, data-derived version of the same edge-filtering idea, rather than the manually-picked threshold above."
)

st.markdown("---")
col1, col2 = st.columns(2)
with col1:
    if st.button("Back to Plotting Passes"):
        st.switch_page("pages/02i_Plotting_Passes.py")
with col2:
    if st.button("Next: Case Study - Decentralised Football"):
        st.switch_page("pages/02o_Case_Study_Decentralised_Football.py")
