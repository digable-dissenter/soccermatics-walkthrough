import os
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import streamlit as st
from mplsoccer import Pitch

from utils.glossary import term_tooltip

st.set_page_config(page_title="Expected Goals (xG)")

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

st.title("Expected Goals (xG)")

st.markdown(
    """
    Expected Goals breaks down cleanly into geometry. By calculating the angle between the shot location and the goalposts — and the distance to goal — you can estimate a probability that any given shot results in a goal.

    Spectacular long-range strikes from players like Gareth Bale or Cristiano Ronaldo make great highlight reels, but the data below shows they go in far less often than a close-range tap-in. The secret to elite scorers like Messi, Neymar and Mané isn't a magic shooting boot — it's generating shots from the high-probability zones close to goal in the first place.
    """
)

PITCH_LEN, PITCH_WID = 105.0, 68.0
GOAL_WIDTH = 7.32


def to_meters(x_pct, y_pct):
    return x_pct / 100 * PITCH_LEN, y_pct / 100 * PITCH_WID


def distance_and_angle(x_m, y_m):
    dx = PITCH_LEN - x_m
    dy = y_m - PITCH_WID / 2
    distance = np.sqrt(dx**2 + dy**2)

    post1_y = PITCH_WID / 2 - GOAL_WIDTH / 2
    post2_y = PITCH_WID / 2 + GOAL_WIDTH / 2
    v1 = np.array([dx, post1_y - y_m])
    v2 = np.array([dx, post2_y - y_m])
    cos_theta = np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1, 1)
    angle = np.arccos(cos_theta)
    return distance, angle


st.header("1. The geometry")
st.markdown(
    """
    Two numbers matter for a first-pass model: how far the shot is from goal, and how wide an angle of the goal mouth is visible from the shot location. A shot from the penalty spot sees almost the whole goal; a shot from a tight angle by the byline sees a sliver of it, however close it is.
    """
)

example_x, example_y = 88.0, 62.0
ex_m_x, ex_m_y = to_meters(example_x, example_y)
ex_dist, ex_angle = distance_and_angle(ex_m_x, ex_m_y)

fig0, ax0 = plt.subplots(figsize=(6, 4))
pitch0 = Pitch(pitch_type="statsbomb", pitch_color="#0e1117", line_color="#4b4c52", half=True)
pitch0.draw(ax=ax0)
goal_y_m = PITCH_WID / 2
post1 = (PITCH_LEN, goal_y_m - GOAL_WIDTH / 2)
post2 = (PITCH_LEN, goal_y_m + GOAL_WIDTH / 2)
ax0.plot([ex_m_x, post1[0]], [ex_m_y, post1[1]], color="#00ff88", linewidth=1.5)
ax0.plot([ex_m_x, post2[0]], [ex_m_y, post2[1]], color="#00ff88", linewidth=1.5)
ax0.scatter([ex_m_x], [ex_m_y], color="white", s=60, zorder=5)
ax0.annotate(
    f"distance = {ex_dist:.1f}m\nangle = {np.degrees(ex_angle):.0f}°",
    (ex_m_x, ex_m_y), textcoords="offset points", xytext=(-90, 10), color="white", fontsize=9,
)
fig0.patch.set_alpha(0)
st.pyplot(fig0)

st.markdown(
    """
    Notice the angle formula uses the two vectors from the shot location to each goalpost, then the angle between them — the same shot can be far from goal but still see a wide angle if it's central, or close to goal but see almost nothing if it's tight to the byline.
    """
)

DATA_DIR = os.path.join(str(pathlib.Path(__file__).resolve().parent.parent), "data", "Wyscout")


@st.cache_data
def load_shot_features():
    events_path = os.path.join(DATA_DIR, "events_England.parquet")
    if not os.path.exists(events_path):
        return None

    events = pd.read_parquet(events_path)
    shots = events.loc[events["subEventName"] == "Shot"].copy()

    def tag_ids(tags):
        if len(tags) == 0:
            return set()
        return {int(x) for x in str(tags[0]).split(",") if x}

    shots["tag_ids"] = shots["tags"].apply(tag_ids)
    shots["is_goal"] = shots["tag_ids"].apply(lambda s: 101 in s).astype(int)

    x_m = shots["origin_x"] / 100 * PITCH_LEN
    y_m = shots["origin_y"] / 100 * PITCH_WID
    dx = PITCH_LEN - x_m
    dy = y_m - PITCH_WID / 2
    shots["distance"] = np.sqrt(dx**2 + dy**2)

    post1_y = PITCH_WID / 2 - GOAL_WIDTH / 2
    post2_y = PITCH_WID / 2 + GOAL_WIDTH / 2
    v1x, v1y = dx, post1_y - y_m
    v2x, v2y = dx, post2_y - y_m
    dot = v1x * v2x + v1y * v2y
    mag1 = np.sqrt(v1x**2 + v1y**2)
    mag2 = np.sqrt(v2x**2 + v2y**2)
    cos_theta = np.clip(dot / (mag1 * mag2), -1, 1)
    shots["angle"] = np.arccos(cos_theta)

    return shots[["distance", "angle", "is_goal"]]


shot_features = load_shot_features()

st.markdown("---")
st.header("2. Fitting a real logistic regression xG model")
st.markdown(
    """
    Rather than guessing a formula, we can fit one: for every shot in the 2017/18 Premier League Wyscout data, take its distance and angle, and use logistic regression to find the coefficients that best predict whether it became a goal.
    """
)
term_tooltip(
    "Logistic regression",
    """
    **Logistic regression** predicts the probability of a binary outcome (goal / no goal) from one or more numeric features, by fitting a straight line on the *log-odds* scale and squashing it back into a 0-1 probability with the sigmoid function:
    """
    r"""

    $$P(\text{goal}) = \frac{1}{1 + e^{-(\beta_0 + \beta_1 \cdot \text{distance} + \beta_2 \cdot \text{angle})}}$$

    Each coefficient tells you the direction and strength of that feature's effect on log-odds: a negative distance coefficient means shots further out are less likely to score; a positive angle coefficient means a wider view of goal increases the odds.
    """,
)

if shot_features is None:
    st.info("This section needs `data/Wyscout/events_England.parquet`.")
else:
    X = sm.add_constant(shot_features[["distance", "angle"]])
    model = sm.Logit(shot_features["is_goal"], X).fit(disp=0)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Shots in dataset", f"{len(shot_features):,}")
    with col2:
        st.metric("Goal conversion rate", f"{shot_features['is_goal'].mean() * 100:.1f}%")
    with col3:
        st.metric("Pseudo R²", f"{model.prsquared:.3f}")

    coef_df = pd.DataFrame(
        {
            "Coefficient": ["Intercept", "Distance", "Angle"],
            "Value": model.params.values,
            "p-value": model.pvalues.values,
        }
    )
    st.dataframe(coef_df, width="stretch")

    st.write(
        f"Both coefficients are highly significant: distance has a **negative** effect on scoring probability "
        f"({model.params['distance']:.3f} per metre) and angle has a **positive** effect "
        f"({model.params['angle']:.3f} per radian) — exactly as the geometry predicts."
    )

    st.code(
        """
import statsmodels.api as sm

X = sm.add_constant(shots[['distance', 'angle']])
model = sm.Logit(shots['is_goal'], X).fit()
print(model.summary())
        """,
        language="python",
    )

    st.subheader("The xG surface")
    st.markdown(
        """
        Plugging every point in the attacking half into the fitted model produces a full probability surface — the closer to goal and the more central, the brighter the zone.
        """
    )

    grid_x = np.linspace(60, 105, 60)
    grid_y = np.linspace(0, PITCH_WID, 50)
    gx, gy = np.meshgrid(grid_x, grid_y)
    dx_grid = PITCH_LEN - gx
    dy_grid = gy - PITCH_WID / 2
    dist_grid = np.sqrt(dx_grid**2 + dy_grid**2)

    post1_y = PITCH_WID / 2 - GOAL_WIDTH / 2
    post2_y = PITCH_WID / 2 + GOAL_WIDTH / 2
    v1x, v1y = dx_grid, post1_y - gy
    v2x, v2y = dx_grid, post2_y - gy
    dot = v1x * v2x + v1y * v2y
    mag1 = np.sqrt(v1x**2 + v1y**2)
    mag2 = np.sqrt(v2x**2 + v2y**2)
    cos_theta = np.clip(dot / (mag1 * mag2), -1, 1)
    angle_grid = np.arccos(cos_theta)

    logit_vals = model.params["const"] + model.params["distance"] * dist_grid + model.params["angle"] * angle_grid
    prob_grid = 1 / (1 + np.exp(-logit_vals))

    fig1, ax1 = plt.subplots(figsize=(7, 5))
    pitch1 = Pitch(pitch_type="statsbomb", pitch_color="#0e1117", line_color="#4b4c52", half=True)
    pitch1.draw(ax=ax1)
    mesh = ax1.pcolormesh(gx, gy, prob_grid, cmap="Greens", shading="auto", alpha=0.9)
    fig1.colorbar(mesh, ax=ax1, label="P(goal)", fraction=0.03)
    fig1.patch.set_alpha(0)
    st.pyplot(fig1)

    st.markdown("---")
    st.header("3. Try it yourself")
    st.markdown("Pick a shot location on the pitch and see the model's estimated probability of scoring.")

    col1, col2 = st.columns(2)
    with col1:
        pick_x = st.slider("x (0 = halfway line, 100 = goal line)", 50, 100, 88)
    with col2:
        pick_y = st.slider("y (0 = left touchline, 100 = right touchline)", 0, 100, 60)

    pick_m_x, pick_m_y = to_meters(pick_x, pick_y)
    pick_dist, pick_angle = distance_and_angle(pick_m_x, pick_m_y)
    pick_logit = model.params["const"] + model.params["distance"] * pick_dist + model.params["angle"] * pick_angle
    pick_prob = 1 / (1 + np.exp(-pick_logit))

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Distance", f"{pick_dist:.1f}m")
    with col2:
        st.metric("Angle", f"{np.degrees(pick_angle):.0f}°")
    with col3:
        st.metric("Estimated xG", f"{pick_prob:.3f}")

    st.markdown("---")
    st.header("4. Checking the long-range claim")
    st.markdown(
        """
        The video's claim that spectacular long-range specialists like Bale and Ronaldo score roughly 1 in 30 attempts holds up against this dataset too:
        """
    )

    long_range = shot_features.loc[shot_features["distance"] > 20]
    very_long = shot_features.loc[shot_features["distance"] > 25]

    col1, col2 = st.columns(2)
    with col1:
        st.metric(
            "Shots > 20m from goal",
            f"1 in {len(long_range) / long_range['is_goal'].sum():.0f}",
            help=f"{len(long_range):,} shots, {long_range['is_goal'].sum()} goals",
        )
    with col2:
        st.metric(
            "Shots > 25m from goal",
            f"1 in {len(very_long) / very_long['is_goal'].sum():.0f}",
            help=f"{len(very_long):,} shots, {very_long['is_goal'].sum()} goals",
        )

st.markdown("---")
col1, col2 = st.columns(2)
with col1:
    if st.button("Back to Visualising Football"):
        st.switch_page("pages/02f_Visualising_Football.py")
with col2:
    if st.button("Next: Explore Wyscout Data Format"):
        st.switch_page("pages/02b_Working_with_Wyscout_Data.py")
