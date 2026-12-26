import json
import os
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import streamlit as st
from mplsoccer import VerticalPitch

from utils.glossary import term_tooltip
from utils.wyscout import fix_name

st.set_page_config(page_title="Fitting the xG model")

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

st.title("Fitting the xG model")

st.markdown(
    """
    The Expected Goals (xG) page fits a model in a few lines and gets straight to the result. This page slows that process down to see every step: where the shot data actually comes from, why a straight line can't be the right shape for a probability, what "fitting" a logistic regression is actually doing to the data, and how to tell whether the resulting model is any good.

    [Watch part 1](https://youtu.be/bpjLyFyLlXs?si=RycpKwERUts5DGQM) · [Watch part 2](https://youtu.be/wHOgINJ5g54?si=uxyJeTfqwzlkuNq4) — these use an older version of the code, but the steps are the same.
    """
)
if st.button("Back to the concise Expected Goals (xG) page"):
    st.switch_page("pages/02g_Expected_Goals.py")

DATA_DIR = os.path.join(str(pathlib.Path(__file__).resolve().parent.parent), "data", "Wyscout")
GOAL_WIDTH = 7.32


def tag_ids(tags):
    if len(tags) == 0:
        return set()
    return {int(x) for x in str(tags[0]).split(",") if x}


@st.cache_data
def load_shots_and_penalties():
    path = os.path.join(DATA_DIR, "events_England.parquet")
    if not os.path.exists(path):
        return None, None

    events = pd.read_parquet(path)
    shots = events.loc[events["subEventName"] == "Shot"].copy()
    penalties = events.loc[events["subEventName"] == "Penalty"].copy()

    shots["tag_ids"] = shots["tags"].apply(tag_ids)
    shots["Goal"] = shots["tag_ids"].apply(lambda s: 1 if 101 in s else 0)
    shots["is_header"] = shots["tag_ids"].apply(lambda s: 403 in s)

    # Wyscout's 100 x 100 pitch, converted to metres, goal placed at X = 0
    shots["X"] = (100 - shots["origin_x"]) * 105 / 100
    shots["Y"] = shots["origin_y"] * 68 / 100
    shots["C"] = (shots["origin_y"] - 50).abs() * 68 / 100
    shots["Distance"] = np.sqrt(shots["X"] ** 2 + shots["C"] ** 2)
    raw_angle = np.arctan(
        GOAL_WIDTH * shots["X"] / (shots["X"] ** 2 + shots["C"] ** 2 - (GOAL_WIDTH / 2) ** 2)
    )
    shots["Angle"] = np.where(raw_angle > 0, raw_angle, raw_angle + np.pi)
    shots["D2"] = shots["Distance"] ** 2
    shots["X2"] = shots["X"] ** 2
    shots["C2"] = shots["C"] ** 2
    shots["AX"] = shots["Angle"] * shots["X"]

    return shots, penalties


@st.cache_data
def load_player_names():
    path = os.path.join(DATA_DIR, "players.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        players = json.load(f)
    return {p["wyId"]: fix_name(p["shortName"]) for p in players}


shots, penalties = load_shots_and_penalties()

if shots is None:
    st.info("This page needs `data/Wyscout/events_England.parquet`.")
    st.stop()

goals = shots.loc[shots["Goal"] == 1]

st.markdown("---")
st.header("1. Preparing the data")
st.markdown(
    """
    The model is built only from `subEventName == 'Shot'` — note this quietly **excludes penalties**, which Wyscout logs under their own `subEventName`. That's deliberate: penalties are converted at a roughly constant rate regardless of geometry, so mixing them in would corrupt a model that's meant to explain shots *by* geometry. They come back into the picture in the challenge at the end of this page.

    Every shot's Wyscout coordinate (0-100% of the pitch) is converted to real distances in metres, with the goal placed at $X=0$:
    """
)
st.code(
    """
shots["X"] = (100 - shots["origin_x"]) * 105 / 100
shots["Y"] = shots["origin_y"] * 68 / 100
shots["C"] = (shots["origin_y"] - 50).abs() * 68 / 100          # lateral distance from the centre line
shots["Distance"] = np.sqrt(shots["X"] ** 2 + shots["C"] ** 2)
shots["Angle"] = np.arctan(7.32 * shots["X"] / (shots["X"] ** 2 + shots["C"] ** 2 - (7.32 / 2) ** 2))
# ...with pi added back on whenever that arctan comes out negative — shots taken from
# an acute angle very close to the goal line flip the sign of the denominator.
shots["Goal"] = shots["tags"].apply(lambda tags: 1 if 101 in parse_tag_ids(tags) else 0)
    """,
    language="python",
)
st.write(f"This gives **{len(shots):,}** shots, of which **{int(shots['Goal'].sum())}** were goals — a **{shots['Goal'].mean() * 100:.1f}%** conversion rate.")

with st.expander("Where does the angle formula actually come from?"):
    st.markdown(
        """
        Place the shot at $P(x, y)$, with the goal line along $x=0$ and the goal centred at the origin. The posts sit at $A(0, -3.66)$ and $B(0, 3.66)$ — half of the 7.32m goal width either side of centre. Let $\\alpha$ be the angle line $PA$ makes with the goal line, and $\\beta$ the angle $PB$ makes with it:
        """
    )
    st.latex(r"\tan(\alpha) = \frac{y+3.66}{x} \qquad \tan(\beta) = \frac{y-3.66}{x}")
    st.markdown("The visible angle $\\theta$ is the difference between them, $\\theta = \\alpha - \\beta$. Expanding with the tangent subtraction identity:")
    st.latex(r"\tan(\theta) = \tan(\alpha-\beta) = \frac{\tan\alpha - \tan\beta}{1+\tan\alpha\tan\beta}")
    st.markdown("Substituting the two fractions above and simplifying — the $y$ terms cancel in the numerator, and the denominator collapses to a difference of squares:")
    st.latex(
        r"\tan(\theta) = \frac{\frac{y+3.66}{x} - \frac{y-3.66}{x}}{1 + \frac{(y+3.66)(y-3.66)}{x^2}} = \frac{7.32/x}{1 + \frac{y^2 - 3.66^2}{x^2}} = \frac{7.32\,x}{x^2+y^2-3.66^2}"
    )
    st.markdown("...which, with $y \\to C$ (this page's lateral-distance column), is exactly the `Angle` formula above. The denominator can go negative for shots taken from a very acute angle right next to the goal line — geometrically the point has moved *past* where the two goalpost vectors cross — which is exactly why the code adds $\\pi$ back on whenever that happens, to keep the angle continuous instead of flipping sign.")

st.markdown("---")
st.header("2. Where do shots and goals come from?")
st.markdown(
    """
    Before fitting anything, it's worth just looking at where shots happen, and where the ones that go in happen — three heatmaps built by binning every shot location into a 50x50 grid across the attacking half.
    """
)


def draw_bin_heatmap(bin_statistic, title, vmin=None, vmax=None):
    pitch = VerticalPitch(line_color="black", half=True, pitch_type="custom", pitch_length=105, pitch_width=68, line_zorder=2)
    fig, ax = pitch.grid(grid_height=0.9, title_height=0.06, axis=False, endnote_height=0.04, title_space=0, endnote_space=0)
    pcm = pitch.heatmap(bin_statistic, ax=ax["pitch"], cmap="Reds", edgecolor="white", linewidth=0.01, vmin=vmin, vmax=vmax)
    ax_cbar = fig.add_axes((0.95, 0.05, 0.04, 0.8))
    fig.colorbar(pcm, cax=ax_cbar)
    fig.suptitle(title, fontsize=16)
    return fig


heat_pitch = VerticalPitch(line_color="black", half=True, pitch_type="custom", pitch_length=105, pitch_width=68, line_zorder=2)
bin_shots = heat_pitch.bin_statistic(105 - shots["X"], shots["Y"], bins=50)
bin_goals = heat_pitch.bin_statistic(105 - goals["X"], goals["Y"], bins=50)

col1, col2 = st.columns(2)
with col1:
    st.pyplot(draw_bin_heatmap(bin_shots, "Shot map — 2017/18 Premier League"))
with col2:
    st.pyplot(draw_bin_heatmap(bin_goals, "Goal map — 2017/18 Premier League"))

st.markdown("Dividing the two — goals per bin over shots per bin — gives the empirical probability of scoring from each part of the pitch:")
with np.errstate(divide="ignore", invalid="ignore"):
    bin_prob = dict(bin_shots)
    bin_prob["statistic"] = bin_goals["statistic"] / bin_shots["statistic"]
st.pyplot(draw_bin_heatmap(bin_prob, "Probability of scoring", vmin=0, vmax=0.6))
st.caption("Bins with very few shots produce noisy 0% or 100% estimates — exactly the kind of overfitting a proper model needs to smooth over.")

st.markdown(
    """
    Notice that heatmap isn't a clean set of concentric rings around the goal — it's squashed, wide and shallow rather than circular. Distance and angle don't contribute equally everywhere, and the reason is physical rather than statistical. Research by Ajax sports scientist Vosse de Boode on goalkeeper reaction times found that inside roughly **16 metres**, a cleanly struck shot aimed at the top corner arrives faster than a keeper can read it, decide, and complete the dive — the goalkeeper is essentially chanceless regardless of where exactly the shot comes from. Outside that radius, the extra flight time hands the initiative back to the keeper, and distance starts to matter a great deal. Angle, meanwhile, matters everywhere — but it matters *most* in combination with being close, since a wide-open header from the halfway line is still a halfway-line shot. That interaction between "close enough that reaction time stops helping the keeper" and "wide enough to have a real target" is what carves the probability surface into a squashed dome rather than a bullseye.
    """
)

st.markdown("---")
st.header("3. Why a logistic curve")
st.markdown(
    """
    A goal is binary — it happened, or it didn't — so the model needs an output squeezed between 0 and 1 at every input, however extreme. A straight line can't do that; a **sigmoid** can:
    """
)
st.latex(r"y = \frac{1}{1+e^{-(\beta_0+\beta_1 x)}}")

fig_sig, ax_sig = plt.subplots()
b_demo = [3, -3]
x_demo = np.arange(5, step=0.1)
y_demo = 1 / (1 + np.exp(b_demo[0] + b_demo[1] * x_demo))
ax_sig.plot(x_demo, y_demo, color="black")
ax_sig.set_ylim(-0.05, 1.05)
ax_sig.set_xlim(0, 5)
ax_sig.set_xlabel("x")
ax_sig.set_ylabel("y")
ax_sig.spines["top"].set_visible(False)
ax_sig.spines["right"].set_visible(False)
st.pyplot(fig_sig)

st.subheader("Does angle actually relate to scoring?")
shots_200 = shots.iloc[:200]
fig_raw, ax_raw = plt.subplots()
ax_raw.plot(shots_200["Angle"] * 180 / np.pi, shots_200["Goal"], linestyle="none", marker=".", markersize=10, color="black")
ax_raw.set_ylabel("Goal scored")
ax_raw.set_xlabel("Shot angle (degrees)")
ax_raw.set_ylim(-0.05, 1.05)
ax_raw.set_yticks([0, 1])
ax_raw.set_yticklabels(["No", "Yes"])
ax_raw.spines["top"].set_visible(False)
ax_raw.spines["right"].set_visible(False)
st.pyplot(fig_raw)
st.caption("First 200 shots. A wall of 0s and 1s like this is uninterpretable on its own — it needs binning to reveal a trend.")

shot_hist, angle_edges = np.histogram(shots["Angle"] * 180 / np.pi, bins=40, range=[0, 150])
goal_hist, _ = np.histogram(goals["Angle"] * 180 / np.pi, bins=40, range=[0, 150])
with np.errstate(divide="ignore", invalid="ignore"):
    prob_by_angle = goal_hist / shot_hist
mid_angle = (angle_edges[:-1] + angle_edges[1:]) / 2

fig_bin, ax_bin = plt.subplots()
ax_bin.plot(mid_angle, prob_by_angle, linestyle="none", marker=".", markersize=10, color="black")
ax_bin.set_ylabel("Probability chance scored")
ax_bin.set_xlabel("Shot angle (degrees)")
ax_bin.spines["top"].set_visible(False)
ax_bin.spines["right"].set_visible(False)
st.pyplot(fig_bin)
st.caption("Same shots, binned into 40 angle buckets — the upward trend that the raw scatter above hid is now obvious.")

st.subheader("A logistic curve with guessed parameters")
b_guess = [-3, 3]
x_guess = np.arange(150, step=0.1)
y_guess = 1 / (1 + np.exp(-(b_guess[0] + b_guess[1] * x_guess * np.pi / 180)))
fig_guess, ax_guess = plt.subplots()
ax_guess.plot(mid_angle, prob_by_angle, linestyle="none", marker=".", markersize=10, color="black")
ax_guess.plot(x_guess, y_guess, color="black")
ax_guess.set_ylabel("Probability chance scored")
ax_guess.set_xlabel("Shot angle (degrees)")
ax_guess.spines["top"].set_visible(False)
ax_guess.spines["right"].set_visible(False)
st.pyplot(fig_guess)
st.markdown("Intercept $=-3$, angle coefficient $=3$ — picked by eye, not fitted. It's roughly the right shape, but nothing says it's the *best* shape.")

st.markdown("---")
st.header("4. What \"fitting\" means: log-likelihood")
st.markdown(
    """
    The guessed curve above assigns every shot a probability. **Log-likelihood** scores how well those probabilities match what actually happened: for a goal, take $\\ln(\\hat p)$; for a miss, take $\\ln(1-\\hat p)$; sum across shots. A perfect model scores 0; every wrong or uncertain prediction drags the total further negative. Fitting a model is nothing more than searching for the parameters that make this number as large (closest to 0) as possible.
    """
)

shots_40 = shots.iloc[:40].copy()
shots_40["xG_guess"] = 1 / (1 + np.exp(-(b_guess[0] + b_guess[1] * shots_40["Angle"])))

fig_ll, ax_ll = plt.subplots()
ax_ll.plot(shots_40["Angle"] * 180 / np.pi, shots_40["Goal"], linestyle="none", marker=".", markersize=10, color="black", zorder=3)
ax_ll.plot(x_guess, y_guess, linestyle=":", color="black", zorder=2)
ax_ll.plot(x_guess, 1 - y_guess, color="black", zorder=2)

log_likelihood = 0.0
for _, shot in shots_40.iterrows():
    ang = shot["Angle"] * 180 / np.pi
    if shot["Goal"] == 1:
        log_likelihood += np.log(shot["xG_guess"])
        ax_ll.plot([ang, ang], [shot["Goal"], 1 - shot["xG_guess"]], color="red", zorder=1)
    else:
        log_likelihood += np.log(1 - shot["xG_guess"])
        ax_ll.plot([ang, ang], [shot["Goal"], 1 - shot["xG_guess"]], color="blue", zorder=1)

ax_ll.set_ylabel("Goal scored")
ax_ll.set_xlabel("Shot angle (degrees)")
ax_ll.set_ylim(-0.05, 1.05)
ax_ll.set_xlim(0, 180)
ax_ll.text(120, 0.5, "Log-likelihood:")
ax_ll.text(120, 0.4, f"{log_likelihood:.2f}")
ax_ll.set_yticks([0, 1])
ax_ll.spines["top"].set_visible(False)
ax_ll.spines["right"].set_visible(False)
st.pyplot(fig_ll)
st.caption("The 40th shot's log-likelihood, using the guessed (-3, 3) curve rather than a fitted one. Every red/blue line is one shot's contribution to the total.")

st.markdown("---")
st.header("5. Fitting logistic regression")
st.markdown("`statsmodels` finds the maximum-likelihood parameters directly, rather than guessing and checking:")
st.code(
    """
angle_model = smf.glm(formula="Goal ~ Angle", data=shots, family=sm.families.Binomial()).fit()
    """,
    language="python",
)

angle_model = smf.glm("Goal ~ Angle", data=shots, family=sm.families.Binomial()).fit()
angle_coef_df = pd.DataFrame(
    {"Coefficient": angle_model.params.index, "Value": angle_model.params.values, "p-value": angle_model.pvalues.values}
)
st.dataframe(angle_coef_df, width="stretch", hide_index=True)

angle_prob_fit = 1 / (1 + np.exp(-(angle_model.params["Intercept"] + angle_model.params["Angle"] * mid_angle * np.pi / 180)))
fig_fit, ax_fit = plt.subplots()
ax_fit.plot(mid_angle, prob_by_angle, linestyle="none", marker=".", markersize=10, color="black")
ax_fit.plot(mid_angle, angle_prob_fit, color="black")
ax_fit.set_ylabel("Probability chance scored")
ax_fit.set_xlabel("Shot angle (degrees)")
ax_fit.spines["top"].set_visible(False)
ax_fit.spines["right"].set_visible(False)
st.pyplot(fig_fit)
st.write(f"The fitted curve tracks the binned data far more closely than the guessed one above — a positive, highly significant angle coefficient (p ≈ {angle_model.pvalues['Angle']:.1e}) confirms a wider angle really does mean a better chance.")

st.markdown("---")
st.header("6. Adding distance — and a parabolic paradox")
dist_model = smf.glm("Goal ~ Distance", data=shots, family=sm.families.Binomial()).fit()
dist2_model = smf.glm("Goal ~ Distance + D2", data=shots, family=sm.families.Binomial()).fit()

shot_hist_d, dist_edges = np.histogram(shots["Distance"], bins=40, range=[0, 70])
goal_hist_d, _ = np.histogram(goals["Distance"], bins=40, range=[0, 70])
with np.errstate(divide="ignore", invalid="ignore"):
    prob_by_dist = goal_hist_d / shot_hist_d
mid_dist = (dist_edges[:-1] + dist_edges[1:]) / 2

dist_prob_fit = 1 / (1 + np.exp(-(dist_model.params["Intercept"] + dist_model.params["Distance"] * mid_dist)))
dist2_prob_fit = 1 / (
    1
    + np.exp(
        -(dist2_model.params["Intercept"] + dist2_model.params["Distance"] * mid_dist + dist2_model.params["D2"] * mid_dist**2)
    )
)

col1, col2 = st.columns(2)
with col1:
    fig_d1, ax_d1 = plt.subplots()
    ax_d1.plot(mid_dist, prob_by_dist, linestyle="none", marker=".", color="black")
    ax_d1.plot(mid_dist, dist_prob_fit, color="black")
    ax_d1.set_ylabel("Probability chance scored")
    ax_d1.set_xlabel("Distance from goal (metres)")
    ax_d1.spines["top"].set_visible(False)
    ax_d1.spines["right"].set_visible(False)
    st.pyplot(fig_d1)
    st.caption("Distance alone.")
with col2:
    fig_d2, ax_d2 = plt.subplots()
    ax_d2.plot(mid_dist, prob_by_dist, linestyle="none", marker=".", color="black")
    ax_d2.plot(mid_dist, dist2_prob_fit, color="black")
    ax_d2.set_ylabel("Probability chance scored")
    ax_d2.set_xlabel("Distance from goal (metres)")
    ax_d2.spines["top"].set_visible(False)
    ax_d2.spines["right"].set_visible(False)
    st.pyplot(fig_d2)
    st.caption("Distance + distance².")

d2_coef_df = pd.DataFrame(
    {"Coefficient": dist2_model.params.index, "Value": dist2_model.params.values, "p-value": dist2_model.pvalues.values}
)
st.dataframe(d2_coef_df, width="stretch", hide_index=True)
st.markdown(
    f"""
    Notice the squared term's coefficient is **positive** (+{dist2_model.params['D2']:.4f}) while the linear term is **negative** ({dist2_model.params['Distance']:.4f}). That doesn't mean shots get easier again from 60 metres out — it's a **decay-rate dampening effect**. Past about 25-30m, scoring probability has already collapsed toward zero; the positive quadratic term curves the tail of the sigmoid back up just enough to stop it mathematically overshooting into negative probability, keeping the far tail low and flat rather than impossibly negative.
    """
)

st.markdown("---")
st.header("7. A full multi-variable model")
model_variables = ["Angle", "Distance", "X", "C", "X2", "C2", "AX"]
formula = "Goal ~ " + " + ".join(model_variables)
st.code(f'full_model = smf.glm("{formula}", data=shots, family=sm.families.Binomial()).fit()', language="python")

full_model = smf.glm(formula, data=shots, family=sm.families.Binomial()).fit()
full_coef_df = pd.DataFrame(
    {"Coefficient": full_model.params.index, "Value": full_model.params.values, "p-value": full_model.pvalues.values}
)
st.dataframe(full_coef_df, width="stretch", hide_index=True)

null_model = smf.glm("Goal ~ 1", data=shots, family=sm.families.Binomial()).fit()
mcfadden_full = 1 - full_model.llf / null_model.llf
mcfadden_angle = 1 - angle_model.llf / null_model.llf

insignificant = full_coef_df.loc[full_coef_df["p-value"] > 0.05, "Coefficient"].tolist()
st.markdown(
    f"""
    McFadden's pseudo-$R^2$ climbs from **{mcfadden_angle:.3f}** (angle alone) to **{mcfadden_full:.3f}** with all seven features — but individually, {', '.join(f'`{c}`' for c in insignificant)} are **not** statistically significant (p > 0.05). `Angle`, `X`, `X2` and `AX` all encode overlapping information about how central and how close a shot is, so the model can't cleanly credit any single one of them — the combination still predicts well, even though no individual coefficient in that overlapping group can be read on its own.
    """
)


def calculate_xg(row, params):
    z = params["Intercept"]
    for v in model_variables:
        z += params[v] * row[v]
    return 1 / (1 + np.exp(-z))


@st.cache_data
def full_model_surface(params_tuple):
    params = dict(params_tuple)
    grid = np.zeros((68, 68))
    for gx in range(68):
        for gy in range(68):
            c = abs(gy - 34)
            a = np.arctan(GOAL_WIDTH * gx / (gx**2 + c**2 - (GOAL_WIDTH / 2) ** 2))
            if a < 0:
                a += np.pi
            row = {"Angle": a, "Distance": np.sqrt(gx**2 + c**2), "X": gx, "C": c, "X2": gx**2, "C2": c**2, "AX": gx * a}
            grid[gx, gy] = calculate_xg(row, params)
    return grid


surface = full_model_surface(tuple(full_model.params.items()))
pitch_full = VerticalPitch(line_color="black", half=True, pitch_type="custom", pitch_length=105, pitch_width=68, line_zorder=2)
fig_surf, ax_surf = pitch_full.draw()
pos = ax_surf.imshow(surface, extent=(-1, 68, 68, -1), aspect="auto", cmap=plt.cm.Reds, vmin=0, vmax=0.3, zorder=1)
fig_surf.colorbar(pos, ax=ax_surf)
ax_surf.set_title("Probability of goal")
ax_surf.set_xlim(0, 68)
ax_surf.set_ylim(0, 60)
st.pyplot(fig_surf)

st.markdown("---")
st.header("8. Is the model any good?")
st.markdown(
    """
    Two standard diagnostics for a binary classifier. McFadden's pseudo-$R^2$ is on a very different scale from ordinary $R^2$ — it compares log-likelihood against a model with no predictors at all, and values in the **0.10-0.20** range are considered a strong fit for something as inherently noisy as whether a single shot goes in.
    """
)
st.metric("McFadden's pseudo-R² (full model)", f"{mcfadden_full:.3f}")

st.markdown(
    """
    The **ROC curve** sweeps a decision threshold from 0 to 1 and, at each one, plots the true-positive rate against the false-positive rate. A model with no skill traces the diagonal; a good one bows toward the top-left. The book's version loops over 8,451 shots for each of 100 thresholds in plain Python — below is the same calculation, vectorised for a responsive page:
    """
)
st.code(
    """
xg = full_model.predict(shots)
thresholds = np.arange(0, 1, 1 / 100)
TP = np.array([((xg > t) & (shots['Goal'] == 1)).sum() for t in thresholds])
FP = np.array([((xg > t) & (shots['Goal'] == 0)).sum() for t in thresholds])
FN = np.array([((xg <= t) & (shots['Goal'] == 1)).sum() for t in thresholds])
TN = np.array([((xg <= t) & (shots['Goal'] == 0)).sum() for t in thresholds])
    """,
    language="python",
)

xg_full = full_model.predict(shots)
goal_arr = shots["Goal"].values
thresholds = np.arange(0, 1, 1 / 100)
tp = np.array([((xg_full > t) & (goal_arr == 1)).sum() for t in thresholds])
fp = np.array([((xg_full > t) & (goal_arr == 0)).sum() for t in thresholds])
fn = np.array([((xg_full <= t) & (goal_arr == 1)).sum() for t in thresholds])
tn = np.array([((xg_full <= t) & (goal_arr == 0)).sum() for t in thresholds])
tpr, fpr = tp / (tp + fn), fp / (fp + tn)

fig_roc, ax_roc = plt.subplots()
ax_roc.plot(fpr, tpr, color="black")
ax_roc.plot([0, 1], [0, 1], linestyle="dotted", color="black")
ax_roc.set_ylabel("Predicted to score and did TP/(TP+FN)")
ax_roc.set_xlabel("Predicted to score but didn't FP/(FP+TN)")
ax_roc.set_ylim(0, 1)
ax_roc.set_xlim(0, 1)
ax_roc.spines["top"].set_visible(False)
ax_roc.spines["right"].set_visible(False)
st.pyplot(fig_roc)
st.caption("A clear bow above the diagonal: the model discriminates goals from misses far better than chance.")

st.markdown("---")
st.header("Challenges")

st.subheader("1. Separate models for headers and non-headers")
st.markdown(
    "Wyscout flags headers with tag `403`. Splitting the shot set and fitting `Goal ~ Distance + Angle` separately for each shows the two really are different shots, not just the same model with less data:"
)
headers = shots.loc[shots["is_header"]]
feet = shots.loc[~shots["is_header"]]
header_model = smf.glm("Goal ~ Distance + Angle", data=headers, family=sm.families.Binomial()).fit()
feet_model = smf.glm("Goal ~ Distance + Angle", data=feet, family=sm.families.Binomial()).fit()

compare_df = pd.DataFrame(
    {
        "Coefficient": header_model.params.index,
        f"Headers (n={len(headers):,})": header_model.params.values,
        f"Feet (n={len(feet):,})": feet_model.params.values,
    }
)
st.dataframe(compare_df, width="stretch", hide_index=True)
st.markdown(
    f"""
    Headers score less from any given angle than foot strikes do (angle coefficient **{header_model.params['Angle']:.2f}** vs **{feet_model.params['Angle']:.2f}**) — a wide-open header is still a much harder technique to execute cleanly than a wide-open first-time shot, and this pair of models is the direct statistical evidence for it.
    """
)

st.subheader("2. Penalties, and the season's top xG creator")
st.markdown(
    "Penalties were excluded from the model entirely — they get a fixed value instead, since geometry doesn't apply to a shot always taken from the same spot:"
)
st.code(
    """
penalties = events.loc[events["subEventName"] == "Penalty"].copy()
penalties["xG"] = 0.8
shots["xG"] = full_model.predict(shots)
combined = pd.concat([shots[["playerId", "xG"]], penalties[["playerId", "xG"]]])
season_totals = combined.groupby("playerId")["xG"].sum().sort_values(ascending=False)
    """,
    language="python",
)

if penalties is not None and len(penalties) > 0:
    penalties = penalties.copy()
    penalties["xG"] = 0.8
    shots_xg = shots.copy()
    shots_xg["xG"] = xg_full
    combined = pd.concat([shots_xg[["playerId", "xG"]], penalties[["playerId", "xG"]]])
    season_totals = combined.groupby("playerId")["xG"].sum().sort_values(ascending=False)

    player_names = load_player_names()
    top10 = season_totals.head(10).reset_index()
    top10["Player"] = top10["playerId"].map(player_names).fillna(top10["playerId"].astype(str))
    top10["xG"] = top10["xG"].round(2)
    st.dataframe(top10[["Player", "xG"]], width="stretch", hide_index=True)
    st.caption(f"{top10.iloc[0]['Player']} led the 2017/18 Premier League in cumulative xG, penalties included.")

term_tooltip(
    "Why not just fit a model for penalties too?",
    """
    Every penalty is taken from the same spot, so `Distance` and `Angle` are constants — there's no variation left for a logistic regression to explain, and the model would just collapse to the league's overall penalty conversion rate. A flat value (roughly the historical ~76-80% conversion rate for penalties) is simpler and equally accurate.
    """,
)

st.markdown("---")
col1, col2 = st.columns(2)
with col1:
    if st.button("Back to Expected Goals (xG)"):
        st.switch_page("pages/02g_Expected_Goals.py")
with col2:
    if st.button("Next: Case study — Geometry of Shooting"):
        st.switch_page("pages/02v_Case_Study_Geometry_of_Shooting.py")
