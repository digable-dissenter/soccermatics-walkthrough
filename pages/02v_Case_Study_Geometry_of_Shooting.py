from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import statsmodels.api as sm
import statsmodels.formula.api as smf
import streamlit as st
import xgboost as xgb
from matplotlib.patches import Polygon
from mplsoccer import Pitch, Sbopen

from utils.glossary import term_tooltip

st.set_page_config(page_title="Case study: the geometry of shooting")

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

st.title("Case study: the geometry of shooting")

st.markdown(
    """
    [Watch the video](https://youtu.be/Xc6IG9-Dt18?si=ZuJ2valCTI2HOtWF) — on how these principles connect to the way players themselves see the game.

    A recurring theme working with players and coaches: a few steps inward, toward the middle of the box, can turn a 1-3% chance into a 5-7% chance. This page works through why that's true — the goal angle, and a second, less obvious effect from goalkeeper reaction time — then checks it against two real datasets: do elite attackers actually shoot from different parts of the resulting probability surface, and what happens once opponents and the goalkeeper are added on top of pure geometry.
    """
)
if st.button("Back to Fitting the xG Model", key="back_top"):
    st.switch_page("pages/02u_Fitting_the_xG_Model.py")

GOAL_X, GOAL_Y, HALF_WIDTH = 120.0, 40.0, 4.0


def _signed_area(p1, p2, p3):
    return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])


def _point_in_triangle(pt, v1, v2, v3):
    d1, d2, d3 = _signed_area(pt, v1, v2), _signed_area(pt, v2, v3), _signed_area(pt, v3, v1)
    has_neg, has_pos = (d1 < 0 or d2 < 0 or d3 < 0), (d1 > 0 or d2 > 0 or d3 > 0)
    return not (has_neg and has_pos)


def _angle_at(sx, sy):
    post1, post2 = (GOAL_X, GOAL_Y - HALF_WIDTH), (GOAL_X, GOAL_Y + HALF_WIDTH)
    dx = GOAL_X - sx
    v1, v2 = (dx, post1[1] - sy), (dx, post2[1] - sy)
    cos_theta = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    return np.arccos(np.clip(cos_theta, -1, 1))


def _fetch_wc_match_shot_rows(match_id):
    post1, post2 = (GOAL_X, GOAL_Y - HALF_WIDTH), (GOAL_X, GOAL_Y + HALF_WIDTH)
    try:
        parser = Sbopen()
        df_event, _, _, _ = parser.event(match_id)
        frame_df, _ = parser.frame(match_id)
    except Exception:
        return []

    rows = []
    shots = df_event.loc[df_event["type_name"] == "Shot"]
    for shot in shots.itertuples():
        sx, sy = shot.x, shot.y
        dx, dy = GOAL_X - sx, sy - GOAL_Y
        distance = np.sqrt(dx**2 + dy**2)
        angle = _angle_at(sx, sy)

        frame = frame_df.loc[frame_df["id"] == shot.id]
        opponents = frame.loc[(~frame["teammate"]) & (~frame["keeper"])]
        n_opponents_in_cone = sum(
            _point_in_triangle((r.x, r.y), (sx, sy), post1, post2) for r in opponents.itertuples()
        )
        keeper = frame.loc[(~frame["teammate"]) & (frame["keeper"])]
        if len(keeper) == 0:
            continue
        kx, ky = keeper.iloc[0]["x"], keeper.iloc[0]["y"]
        keeper_dist = np.sqrt((GOAL_X - kx) ** 2 + (GOAL_Y - ky) ** 2)

        rows.append(
            {
                "match_id": match_id,
                "player_name": shot.player_name,
                "x": sx,
                "y": sy,
                "Distance": distance,
                "Angle": angle,
                "Opponents": n_opponents_in_cone,
                "KeeperDist": keeper_dist,
                "Goal": 1 if shot.outcome_name == "Goal" else 0,
            }
        )
    return rows


@st.cache_data(show_spinner="Fetching every 2022 World Cup match with 360 tracking data (first load only, then cached)...")
def load_wc2022_shot_features():
    parser = Sbopen()
    matches = parser.match(43, 106)  # FIFA World Cup, 2022
    match_ids = matches["match_id"].tolist()

    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(_fetch_wc_match_shot_rows, match_ids))

    rows = [row for match_rows in results for row in match_rows]
    return pd.DataFrame(rows)


wc_shots = load_wc2022_shot_features()

st.markdown("---")
st.header("1. The goal angle, and why the danger zone isn't a circle")
st.markdown(
    """
    The first thing to consider when evaluating a shot is how much of the goal the player can actually see. The angle $\\theta$ between the two lines drawn from the shot location to each post is the direct measure of that: the wider it is, the better the chance. Three real positions make the point — and show that stepping *wide* has almost exactly the same cost, in angle terms, as stepping *back*:
    """
)

ANGLE_EXAMPLES = [("Central, 12yd out", 108, 40), ("Wide, 12yd from goal line", 108, 53.6), ("Central, 26.8yd out", 93.2, 40)]


def draw_angle_panel(ax, sx, sy, title):
    pitch = Pitch(pitch_type="statsbomb", pitch_color="#0e1117", line_color="#4b4c52", half=True)
    pitch.draw(ax=ax)
    post1, post2 = (GOAL_X, GOAL_Y - HALF_WIDTH), (GOAL_X, GOAL_Y + HALF_WIDTH)
    wedge = Polygon([(sx, sy), post1, post2], closed=True, facecolor="#00c2ff", edgecolor="#00c2ff", alpha=0.35)
    ax.add_patch(wedge)
    ax.plot([sx, post1[0]], [sy, post1[1]], color="#00c2ff", linewidth=1.5)
    ax.plot([sx, post2[0]], [sy, post2[1]], color="#00c2ff", linewidth=1.5)
    ax.scatter([sx], [sy], color="white", s=50, zorder=5)
    angle_deg = np.degrees(_angle_at(sx, sy))
    ax.annotate(f"{angle_deg:.0f}°", (sx, sy), textcoords="offset points", xytext=(-10, 10), color="white", fontsize=11, weight="bold")
    ax.set_title(title, color="white", fontsize=10)


fig_angle, axes_angle = plt.subplots(1, 3, figsize=(12, 4.5))
fig_angle.patch.set_alpha(0)
for ax, (title, sx, sy) in zip(axes_angle, ANGLE_EXAMPLES):
    draw_angle_panel(ax, sx, sy, title)
st.pyplot(fig_angle)
st.caption("All three angles computed live from the same formula used throughout this course. Moving 13.6yd wide costs the same angle as moving 14.8yd further back.")

st.markdown(
    """
    That alone would suggest the danger zone around goal is a simple set of concentric rings — the closer, the better, symmetrically in every direction. It isn't, and the reason is physical rather than geometric. Research by Ajax sports scientist Vosse de Boode on goalkeeper reaction times found that inside roughly **16 metres**, a cleanly struck shot aimed at the top corner arrives faster than a keeper can read it, decide, and complete the dive — the keeper is essentially chanceless regardless of the exact distance. Outside that radius, the extra flight time hands the initiative back to the keeper, and distance starts to matter far more steeply. Angle, meanwhile, keeps mattering everywhere. The combination stretches the danger zone sideways near the byline (angle dominates) while compressing it lengthways further out (distance takes back over) — a squashed dome, not a circle.
    """
)
if st.button("See the full trigonometric derivation of the angle formula"):
    st.switch_page("pages/02u_Fitting_the_xG_Model.py")

if not wc_shots.empty:
    st.markdown("The same distortion shows up directly in real 2022 World Cup shot data. Fitting two quick models — one using distance alone, one adding angle — and mapping both across the pitch:")

    dist_only = smf.glm("Goal ~ Distance", data=wc_shots, family=sm.families.Binomial()).fit()
    dist_angle = smf.glm("Goal ~ Distance + Angle", data=wc_shots, family=sm.families.Binomial()).fit()

    grid_x, grid_y = np.meshgrid(np.linspace(60, 119, 60), np.linspace(0, 80, 50))
    grid_dx, grid_dy = GOAL_X - grid_x, grid_y - GOAL_Y
    grid_dist = np.sqrt(grid_dx**2 + grid_dy**2)
    post1_y, post2_y = GOAL_Y - HALF_WIDTH, GOAL_Y + HALF_WIDTH
    v1x, v1y = grid_dx, post1_y - grid_y
    v2x, v2y = grid_dx, post2_y - grid_y
    cos_grid = (v1x * v2x + v1y * v2y) / (np.sqrt(v1x**2 + v1y**2) * np.sqrt(v2x**2 + v2y**2) + 1e-9)
    grid_angle = np.arccos(np.clip(cos_grid, -1, 1))

    prob_dist_only = 1 / (1 + np.exp(-(dist_only.params["Intercept"] + dist_only.params["Distance"] * grid_dist)))
    prob_dist_angle = 1 / (
        1 + np.exp(-(dist_angle.params["Intercept"] + dist_angle.params["Distance"] * grid_dist + dist_angle.params["Angle"] * grid_angle))
    )

    fig_surf, axes_surf = plt.subplots(1, 2, figsize=(12, 5.5))
    fig_surf.patch.set_alpha(0)
    vmax = max(prob_dist_only.max(), prob_dist_angle.max())
    for ax, surf, title in [
        (axes_surf[0], prob_dist_only, "Distance alone: clean rings"),
        (axes_surf[1], prob_dist_angle, "Distance + angle: squashed"),
    ]:
        pitch = Pitch(pitch_type="statsbomb", pitch_color="#0e1117", line_color="#4b4c52", half=True)
        pitch.draw(ax=ax)
        mesh = ax.pcolormesh(grid_x, grid_y, surf, cmap="Reds", shading="auto", alpha=0.9, vmin=0, vmax=vmax)
        ax.set_title(title, color="white", fontsize=11)
    fig_surf.colorbar(mesh, ax=axes_surf, fraction=0.025, label="P(goal)")
    st.pyplot(fig_surf)
    st.caption("Same colour scale on both panels. Distance alone predicts perfect semicircles; adding angle stretches the high-probability zone across the goal mouth and compresses it going forward — matching the empirical heatmap on the Fitting the xG Model page.")

st.markdown("---")
st.header("2. Do elite attackers actually shoot differently?")
st.markdown(
    """
    Barcelona's 2015-16 front three built their reputation on shot *quality* — patient build-up ending in high-percentage chances close to goal. Real Madrid's, that same season, were often described as a volume operation, generating enough shots that the quality could average out lower. Rather than take that as received wisdom, here it is checked against live StatsBomb data: a sample of 10 league matches each for Barcelona and Real Madrid from La Liga 2015-16, every shot by Messi, Neymar and Suárez against every shot by Bale, Benzema and Ronaldo.
    """
)


def _fetch_team_shots(match_id, team_name):
    try:
        parser = Sbopen()
        df_event, _, _, _ = parser.event(match_id)
    except Exception:
        return None
    return df_event.loc[(df_event["type_name"] == "Shot") & (df_event["team_name"] == team_name)]


@st.cache_data(show_spinner="Fetching La Liga 2015-16 match data from StatsBomb (first load only, then cached)...")
def load_team_sample_shots(n_matches_per_team=10):
    parser = Sbopen()
    matches = parser.match(11, 27)  # La Liga, 2015-16

    def sample_shots(team_name):
        team_matches = matches.loc[
            (matches["home_team_name"] == team_name) | (matches["away_team_name"] == team_name)
        ]["match_id"].tolist()[:n_matches_per_team]
        with ThreadPoolExecutor(max_workers=10) as pool:
            results = list(pool.map(lambda mid: _fetch_team_shots(mid, team_name), team_matches))
        frames = [r for r in results if r is not None]
        return pd.concat(frames) if frames else pd.DataFrame()

    barca_shots = sample_shots("Barcelona")
    madrid_shots = sample_shots("Real Madrid")
    return barca_shots, madrid_shots


barca_shots, madrid_shots = load_team_sample_shots()

BARCA_TRIO = {
    "Lionel Andrés Messi Cuccittini": "Messi",
    "Neymar da Silva Santos Junior": "Neymar",
    "Luis Alberto Suárez Díaz": "Suárez",
}
MADRID_TRIO = {
    "Gareth Frank Bale": "Bale",
    "Karim Benzema": "Benzema",
    "Cristiano Ronaldo dos Santos Aveiro": "Ronaldo",
}


def draw_player_shots(ax, shots, full_name, short_name):
    pitch = Pitch(pitch_type="statsbomb", pitch_color="#0e1117", line_color="#4b4c52", half=True)
    pitch.draw(ax=ax)
    player_shots = shots.loc[shots["player_name"] == full_name]
    non_goals = player_shots.loc[player_shots["outcome_name"] != "Goal"]
    goals = player_shots.loc[player_shots["outcome_name"] == "Goal"]
    pitch.scatter(
        non_goals["x"], non_goals["y"], s=non_goals["shot_statsbomb_xg"] * 900 + 25,
        color="#ffb703", edgecolors="white", alpha=0.6, ax=ax,
    )
    pitch.scatter(
        goals["x"], goals["y"], s=goals["shot_statsbomb_xg"] * 900 + 60,
        color="#e63946", edgecolors="white", marker="*", ax=ax, zorder=3,
    )
    ax.set_title(short_name, color="white", fontsize=12)


if barca_shots.empty or madrid_shots.empty:
    st.info("Couldn't fetch La Liga match data from StatsBomb — this section needs network access.")
else:
    st.subheader("Barcelona: Messi, Neymar, Suárez")
    fig1, axes1 = plt.subplots(1, 3, figsize=(12, 5))
    fig1.patch.set_alpha(0)
    for ax, (full_name, short_name) in zip(axes1, BARCA_TRIO.items()):
        draw_player_shots(ax, barca_shots, full_name, short_name)
    st.pyplot(fig1)

    st.subheader("Real Madrid: Bale, Benzema, Ronaldo")
    fig2, axes2 = plt.subplots(1, 3, figsize=(12, 5))
    fig2.patch.set_alpha(0)
    for ax, (full_name, short_name) in zip(axes2, MADRID_TRIO.items()):
        draw_player_shots(ax, madrid_shots, full_name, short_name)
    st.pyplot(fig2)
    st.caption("Dot size scales with xG at the moment of the shot; stars mark goals. 10 sampled matches per team, not a full season.")

    def summarize(shots, roster):
        rows = []
        for full_name, short_name in roster.items():
            sub = shots.loc[shots["player_name"] == full_name]
            dist = 120 - sub["x"]
            rows.append(
                {
                    "Player": short_name,
                    "Shots": len(sub),
                    "Goals": int((sub["outcome_name"] == "Goal").sum()),
                    "Avg. xG/shot": round(sub["shot_statsbomb_xg"].mean(), 3),
                    "Avg. distance (yd)": round(dist.mean(), 1),
                    "% inside the box": round((dist < 18).mean() * 100),
                }
            )
        return pd.DataFrame(rows)

    barca_table = summarize(barca_shots, BARCA_TRIO)
    madrid_table = summarize(madrid_shots, MADRID_TRIO)
    combined_table = pd.concat([barca_table, madrid_table]).reset_index(drop=True)
    st.dataframe(combined_table, width="stretch", hide_index=True)

    messi_dist = barca_table.loc[barca_table["Player"] == "Messi", "Avg. distance (yd)"].iloc[0]
    others_dist = barca_table.loc[barca_table["Player"] != "Messi", "Avg. distance (yd)"].mean()
    ronaldo_shots = madrid_table.loc[madrid_table["Player"] == "Ronaldo", "Shots"].iloc[0]
    ronaldo_share = ronaldo_shots / madrid_table["Shots"].sum() * 100

    st.markdown(
        f"""
        The real numbers are more specific than a clean team-level split. Neymar and Suárez fit the "high-quality, close-range" description well — both convert over a fifth of their shots, and Suárez in particular barely leaves the box. Messi is the outlier *within* Barcelona's own trio: his average shot distance ({messi_dist:.1f}yd) is noticeably further out than Neymar's and Suárez's combined average ({others_dist:.1f}yd), exactly the pattern the book describes — Messi is the one who shoots from range, not the team as a whole.

        On the Real Madrid side, the "volume" story turns out to belong mostly to one player: Ronaldo alone accounts for **{ronaldo_share:.0f}%** of the trio's shots in this sample, while Benzema — despite playing in the same front three — puts almost all of his shots inside the box, statistically closer to a Suárez-style poacher than to Ronaldo. Team-level labels like "quality vs volume" are a reasonable first pass, but the player-level data shows the strategy really lives with individuals inside the team, not the team as a uniform block.
        """
    )

st.markdown("---")
st.header("3. Beyond geometry: opponents and the goalkeeper")
st.markdown(
    """
    Distance and angle describe the *space* a shot is taken from — they say nothing about who's standing in it. Twelve data scientist Jernej Flisar has used Shapley values (from cooperative game theory — see the box below) to quantify exactly how much defenders and the goalkeeper's positioning shift a shot's quality up or down from what geometry alone would predict.

    The same 2022 World Cup 360 freeze-frame data fetched above — the real x/y position of every player on the pitch at the moment of each shot — makes this possible to do live.
    """
)
term_tooltip(
    "What's a Shapley value?",
    """
    Originally from cooperative game theory: if several "players" (here, features like distance, angle, and defender count) jointly produce an outcome, a Shapley value fairly splits credit for that outcome among them, based on the average effect of adding each one across every possible order they could be considered in. Applied to a model's prediction for one specific shot, it answers: starting from the model's average prediction, how much did *this* shot's actual distance push the probability up or down, how much did *this* shot's actual angle, and so on — with the contributions guaranteed to add up exactly to the model's final prediction. **SHAP** (SHapley Additive exPlanations) is the standard library implementing this for machine learning models.
    """,
)

if wc_shots.empty:
    st.info("Couldn't fetch 2022 World Cup 360 data from StatsBomb — this section needs network access.")
else:
    st.write(
        f"**{len(wc_shots):,}** shots across every match of the tournament, each with a real, tracked snapshot of every player's position at the moment of the shot."
    )

    feature_cols = ["Distance", "Angle", "Opponents", "KeeperDist"]
    X = wc_shots[feature_cols]
    y = wc_shots["Goal"]

    model = xgb.XGBClassifier(n_estimators=150, max_depth=3, eval_metric="logloss", random_state=0)
    model.fit(X, y)
    wc_shots["xG"] = model.predict_proba(X)[:, 1]

    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X)

    st.subheader("Which features actually move the prediction?")
    mean_abs_shap = pd.Series(np.abs(shap_values.values).mean(axis=0), index=feature_cols).sort_values()
    fig_imp, ax_imp = plt.subplots(figsize=(7, 3))
    ax_imp.barh(mean_abs_shap.index, mean_abs_shap.values, color="#00c2ff")
    ax_imp.set_xlabel("Mean |SHAP value| (log-odds)")
    ax_imp.spines["top"].set_visible(False)
    ax_imp.spines["right"].set_visible(False)
    st.pyplot(fig_imp)
    st.caption("Averaged across every shot in the tournament — distance and angle still dominate, but the defensive features are far from negligible.")

    st.subheader("Three real shots, decomposed")
    st.markdown(
        "Each bar chart below starts from the model's average prediction and shows exactly how much each of *this* shot's real feature values pushed the goal probability up (red) or down (blue) — bars are on the model's internal log-odds scale, and the final number quoted is the resulting probability."
    )

    def show_waterfall(row_position, caption):
        shot = wc_shots.iloc[row_position]
        plt.close("all")
        shap.plots.waterfall(shap_values[row_position], show=False)
        fig = plt.gcf()
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            f"{caption} — {shot['player_name']}, {shot['Distance']:.1f}yd out, {shot['Opponents']:.0f} opponent(s) in the "
            f"shooting cone, keeper {shot['KeeperDist']:.1f}yd off centre. Predicted xG: **{shot['xG']:.2f}**."
        )

    scored = wc_shots.loc[wc_shots["Goal"] == 1]
    if len(scored) > 0:
        crowded_goal = scored["Opponents"].idxmax()
        show_waterfall(wc_shots.index.get_loc(crowded_goal), "Scored through the most traffic of any goal in the tournament")

        exposed_goal = scored["KeeperDist"].idxmax()
        show_waterfall(wc_shots.index.get_loc(exposed_goal), "Scored with the goalkeeper furthest out of position of any goal in the tournament")

        least_likely_goal = scored["xG"].idxmin()
        show_waterfall(wc_shots.index.get_loc(least_likely_goal), "The lowest pre-shot probability of any goal actually scored in the tournament")

st.markdown("---")
st.markdown(
    """
    None of this replaces the plain geometric model — distance and angle still do most of the explanatory work, which is exactly why the original page starts there. What tracking data and SHAP add is a way to say, for one specific shot, not just "this was a good chance" but *why*: how much of that came from where the shooter stood, and how much came from what everyone else on the pitch was doing at the same moment. That's the version of xG that's actually useful for a coach reviewing a specific passage of play, rather than as a season-long summary stat.
    """
)

st.markdown("---")
col1, col2 = st.columns(2)
with col1:
    if st.button("Back to Fitting the xG Model"):
        st.switch_page("pages/02u_Fitting_the_xG_Model.py")
with col2:
    if st.button("Next: Case study — Interpreting xG"):
        st.switch_page("pages/02t_Case_Study_Interpreting_xG.py")
