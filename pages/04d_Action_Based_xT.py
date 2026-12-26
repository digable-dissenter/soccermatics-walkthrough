import json
import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations_with_replacement

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb
from mplsoccer import Pitch, Sbopen
from sklearn.linear_model import LinearRegression

from utils.glossary import term_tooltip
from utils.minutes import load_minutes_and_possession
from utils.wyscout import fix_name
from utils.xg_model import fit_shot_xg_model
from utils.xt_model import DATA_DIR, MOVE_SUBTYPES, parse_tag_ids

st.set_page_config(page_title="Expected Threat - Action-Based")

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

st.title("Expected Threat - Action-Based")

st.markdown(
    """
    The position-based xT model on the previous page has a blind spot: it values a pass purely by the cell it *starts* and *ends* in, with no memory of how the ball got there or what kind of action moved it. This page builds the next model in the family — one that values the **action itself**, using the real start and end coordinates of every pass as inputs to a machine-learned model, fit live on this course's 2017/18 Premier League data.

    [Watch: possession chains](https://youtu.be/pSr8bs7-QZw?si=HRmICzUKURjQvPYP)
    """
)
if st.button("Back to Building a Position-Based xT model"):
    st.switch_page("pages/04b_Position_Based_xT.py")

st.markdown(
    """
    The philosophy shift matters. Football is dynamic: threat comes from *how* the ball is moved, not just *where* it sits. A cross-field switch doesn't advance the ball an inch towards goal, yet it can still be hugely valuable — it shifts the defence and opens space elsewhere. A back-pass to a centre-back can be the first step of a move that ends in a goal ten passes later. A position-only model, judged purely on start/end zone, has no way to reward either of those. An action-based model, judged on the specific vector of the pass, can.
    """
)

st.markdown("---")
st.header("1. The possession chain and xGChain")
st.markdown(
    """
    The building block for everything on this page is the **possession chain**: an unbroken sequence of events belonging to one team, from the moment they win the ball to the moment they lose it. Chains are the natural unit for action-based analysis, because it's the *chain* — not the isolated event — that eventually does or doesn't produce a shot.

    A chain carries statistics of its own: passes per sequence, number of events, how directly the ball moved towards goal versus how much time it took. These numbers say something about a team's style — a low-pass, high-directness chain is a counter-attack; a long, low-directness chain is patient possession football.
    """
)

term_tooltip(
    "The xGChain heuristic",
    """
    Before machine learning was applied to individual passes, analysts used a simpler heuristic: **xGChain**. Take a chain that ends in a shot, calculate that shot's xG, and credit that exact value to *every player* who touched the ball anywhere in the chain — not just the shooter or the assister.

    StatsBomb's canonical example: Messi drops deep, plays a defence-splitting pass to Jordi Alba, who crosses for Luis Suárez to score from a 0.50 xG chance. An xGChain model credits Messi with 0.50 xGChain too, recognising his role in the build-up even though he neither shot nor assisted. It's blunt — a five-yard sideways pass and a 40-yard defence-splitter in the same chain get the same credit — but it was a real step forward for valuing deep-lying playmakers and wing-backs whose contribution doesn't show up in goals or assists.
    """,
)

st.markdown("---")
st.header("2. Possession chains, built live")
st.markdown(
    """
    Applying the same rule as above (unbroken possession = an unbroken run of events by one team, within one half) to every event in this course's full 2017/18 Premier League dataset gives real chains to work with — no book example needed. A more refined version of this rule, where possession only changes hands after *two consecutive* touches by the other team, is used elsewhere in this course; the simpler single-touch break used here is enough to build and validate the action-value model below.
    """
)

MOVE_TAG_ACCURATE = 1801
GOAL_TAG = 101
WON_DUEL_TAG = 703
INTERCEPTION_TAG = 1401
FEATURE_VARS = ["x0", "x1", "c0", "c1"]


def _add_polynomial_features(df):
    """The tutorial's exact recipe: every 1, 2 and 3-way combination (with replacement) of
    x0, x1 (pass start/end x) and c0, c1 (pass start/end distance from the pitch's centre
    line), multiplied together. Returns the ordered list of feature column names added to df.
    """
    combos = []
    combos.extend(combinations_with_replacement(FEATURE_VARS, 1))
    combos.extend(combinations_with_replacement(FEATURE_VARS, 2))
    combos.extend(combinations_with_replacement(FEATURE_VARS, 3))
    feature_cols = []
    for combo in combos:
        name = "".join(combo)
        if name not in df.columns:
            value = 1.0
            for var in combo:
                value = value * df[var]
            df[name] = value
        feature_cols.append(name)
    return feature_cols


def predict_action_value(model_shot, model_xg, feature_cols, x0, y0, x1, y1):
    """Score one pass vector through the fitted two-stage model, building the same
    polynomial features live rather than looking anything up."""
    base = {"x0": x0, "x1": x1, "c0": abs(y0 - 50), "c1": abs(y1 - 50)}
    row = []
    for name in feature_cols:
        value = 1.0
        for i in range(0, len(name), 2):
            value *= base[name[i : i + 2]]
        row.append(value)
    row = np.array(row, dtype=float).reshape(1, -1)
    p_shot = float(model_shot.predict_proba(row)[0, 1])
    p_xg = float(np.clip(model_xg.predict(row)[0], 0, 1))
    return p_shot, p_xg, p_shot * p_xg


@st.cache_data(show_spinner="Building possession chains and fitting the action-based xT model on 2017/18 data (first load only, then cached)...")
def load_action_model():
    events_path = os.path.join(DATA_DIR, "events_England.parquet")
    players_path = os.path.join(DATA_DIR, "players.json")
    teams_path = os.path.join(DATA_DIR, "teams.json")
    if not all(os.path.exists(p) for p in (events_path, players_path, teams_path)):
        return None

    events = pd.read_parquet(events_path)
    events["tag_ids"] = events["tags"].apply(parse_tag_ids)

    # Reuse the exact Distance/Angle shot xG model fit on the "Fitting the xG Model" page,
    # so each chain's eventual shot gets a real, previously-validated xG value.
    shots_with_xg, _ = fit_shot_xg_model(events)
    shot_xg_by_id = shots_with_xg.set_index("id")["xG"]

    events_sorted = events.sort_values(["matchId", "matchPeriod", "eventSec"]).reset_index(drop=True)
    team_change = (
        (events_sorted["teamId"] != events_sorted["teamId"].shift())
        | (events_sorted["matchId"] != events_sorted["matchId"].shift())
        | (events_sorted["matchPeriod"] != events_sorted["matchPeriod"].shift())
    )
    events_sorted["chain_id"] = team_change.cumsum()
    events_sorted["is_shot"] = (events_sorted["eventName"] == "Shot").astype(int)
    events_sorted["is_goal_event"] = events_sorted["tag_ids"].apply(lambda t: 1 if GOAL_TAG in t else 0)
    events_sorted["chain_has_shot"] = events_sorted.groupby("chain_id")["is_shot"].transform("max")
    events_sorted["chain_is_goal"] = events_sorted.groupby("chain_id")["is_goal_event"].transform("max")
    events_sorted["shot_xg"] = events_sorted["id"].map(shot_xg_by_id)
    chain_shot_xg = events_sorted.loc[events_sorted["is_shot"] == 1].groupby("chain_id")["shot_xg"].last()
    events_sorted["chain_shot_xg"] = events_sorted["chain_id"].map(chain_shot_xg)

    chain_summary = events_sorted.groupby("chain_id").agg(
        has_shot=("is_shot", "max"), is_goal=("is_goal_event", "max"), n_events=("chain_id", "size")
    )
    n_chains = int(len(chain_summary))
    frac_shot = float(chain_summary["has_shot"].mean())
    frac_goal = float(chain_summary["is_goal"].mean())
    avg_events_per_chain = float(chain_summary["n_events"].mean())

    moves = events_sorted.loc[events_sorted["subEventName"].isin(MOVE_SUBTYPES)].copy()
    moves["accurate"] = moves["tag_ids"].apply(lambda s: 1 if MOVE_TAG_ACCURATE in s else 0)
    moves = moves.loc[moves["accurate"] == 1]
    moves = moves.dropna(subset=["origin_x", "origin_y", "dest_x", "dest_y"])

    moves["x0"] = moves["origin_x"]
    moves["x1"] = moves["dest_x"]
    moves["c0"] = (moves["origin_y"] - 50).abs()
    moves["c1"] = (moves["dest_y"] - 50).abs()
    feature_cols = _add_polynomial_features(moves)

    X = moves[feature_cols].to_numpy(dtype=float)
    y_shot = moves["chain_has_shot"].to_numpy()

    # Model 1: does this pass's chain reach a shot at all?
    model_shot = xgb.XGBClassifier(n_estimators=150, max_depth=4, eval_metric="logloss", random_state=0)
    model_shot.fit(X, y_shot)

    # Model 2: restricted to passes whose chain did reach a shot, what xG was that shot?
    shot_mask = (moves["chain_has_shot"] == 1) & moves["chain_shot_xg"].notna()
    model_xg = LinearRegression()
    model_xg.fit(moves.loc[shot_mask, feature_cols].to_numpy(dtype=float), moves.loc[shot_mask, "chain_shot_xg"].to_numpy(dtype=float))

    moves["shot_prob"] = model_shot.predict_proba(X)[:, 1]
    moves["xG_pred"] = np.clip(model_xg.predict(X), 0, 1)
    moves["xT"] = moves["shot_prob"] * moves["xG_pred"]

    goal_chain_moves = moves.loc[moves["chain_is_goal"] == 1].copy()
    goal_chain_moves["travel"] = np.hypot(
        goal_chain_moves["dest_x"] - goal_chain_moves["origin_x"], goal_chain_moves["dest_y"] - goal_chain_moves["origin_y"]
    )
    chain_pass_counts = goal_chain_moves.groupby("chain_id").size()
    min_travel = goal_chain_moves.groupby("chain_id")["travel"].min()
    good_chains = chain_pass_counts[(chain_pass_counts >= 4) & (chain_pass_counts <= 6)].index
    good_chains = [c for c in good_chains if min_travel.get(c, 0) > 5]
    example_chain_id = sorted(good_chains)[0] if good_chains else None

    # --- Possession-adjusted per-90 leaderboard ---
    minutes_possession = load_minutes_and_possession()
    leaderboard = None
    if minutes_possession is not None:
        with open(players_path, encoding="utf-8") as f:
            players = json.load(f)
        player_name = {p["wyId"]: fix_name(p["shortName"]) for p in players}

        player_xt = moves.groupby("playerId")["xT"].sum().reset_index()
        player_xt["shortName"] = player_xt["playerId"].map(player_name)
        leaderboard = player_xt.merge(minutes_possession, how="left", left_on="playerId", right_index=True)
        leaderboard = leaderboard.dropna(subset=["minutes_played"])
        leaderboard = leaderboard.loc[leaderboard["minutes_played"] > 400].copy()
        leaderboard["xT_p90"] = leaderboard["xT"] * 90 / leaderboard["minutes_played"]
        leaderboard["xT_adjusted_per_90"] = (leaderboard["xT"] / leaderboard["possession"]) * 90 / leaderboard["minutes_played"]
        leaderboard = leaderboard.sort_values("xT_adjusted_per_90", ascending=False).reset_index(drop=True)

    # --- Threat denied (xD): invert the pipeline for defensive regains ---
    is_won_duel = (events_sorted["eventName"] == "Duel") & events_sorted["tag_ids"].apply(lambda s: WON_DUEL_TAG in s)
    is_clearance = (events_sorted["eventName"] == "Others on the ball") & (events_sorted["subEventName"] == "Clearance")
    is_interception = events_sorted["tag_ids"].apply(lambda s: INTERCEPTION_TAG in s)
    events_sorted["is_regain"] = is_won_duel | is_clearance | is_interception

    first_of_chain = events_sorted.drop_duplicates("chain_id", keep="first").set_index("chain_id")
    last_pass_value = moves.sort_values("eventSec").groupby("chain_id")["xT"].last()

    regain_rows = first_of_chain.loc[first_of_chain["is_regain"]].reset_index()
    regain_rows["prev_chain_id"] = regain_rows["chain_id"] - 1
    prev_match = first_of_chain["matchId"].reindex(regain_rows["prev_chain_id"]).to_numpy()
    same_match = prev_match == regain_rows["matchId"].to_numpy()
    regain_rows["threat_denied"] = np.where(same_match, regain_rows["prev_chain_id"].map(last_pass_value).fillna(0.0), 0.0)

    xd_leaderboard = None
    if minutes_possession is not None:
        with open(players_path, encoding="utf-8") as f:
            players = json.load(f)
        player_name = {p["wyId"]: fix_name(p["shortName"]) for p in players}
        xd_summary = regain_rows.groupby("playerId")["threat_denied"].sum().reset_index()
        xd_summary["shortName"] = xd_summary["playerId"].map(player_name)
        xd_leaderboard = xd_summary.merge(minutes_possession, how="left", left_on="playerId", right_index=True)
        xd_leaderboard = xd_leaderboard.dropna(subset=["minutes_played"])
        xd_leaderboard = xd_leaderboard.loc[xd_leaderboard["minutes_played"] > 400].copy()
        xd_leaderboard = xd_leaderboard.sort_values("threat_denied", ascending=False).reset_index(drop=True)

    moves_slim = moves[
        ["playerId", "matchId", "teamId", "chain_id", "eventSec", "origin_x", "origin_y", "dest_x", "dest_y", "shot_prob", "xG_pred", "xT"]
    ].copy()

    return {
        "model_shot": model_shot,
        "model_xg": model_xg,
        "feature_cols": feature_cols,
        "moves": moves_slim,
        "n_chains": n_chains,
        "frac_shot": frac_shot,
        "frac_goal": frac_goal,
        "avg_events_per_chain": avg_events_per_chain,
        "example_chain_id": example_chain_id,
        "importances_shot": model_shot.feature_importances_,
        "leaderboard": leaderboard,
        "xd_leaderboard": xd_leaderboard,
        "n_regain_events": int(len(regain_rows)),
        "n_regain_with_denied_value": int((regain_rows["threat_denied"] > 0).sum()),
    }


result = load_action_model()

if result is None:
    st.info("This page needs `data/Wyscout/events_England.parquet`, `players.json` and `teams.json`.")
else:
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Possession chains found", f"{result['n_chains']:,}")
    with col2:
        st.metric("Chains that reach a shot", f"{result['frac_shot'] * 100:.1f}%")
    with col3:
        st.metric("Chains that end in a goal", f"{result['frac_goal'] * 100:.2f}%")
    with col4:
        st.metric("Avg. events per chain", f"{result['avg_events_per_chain']:.2f}")
    st.caption(
        "Chain break rule: possession changes the instant the team on the ball changes, or the half ends. Many chains "
        "are a single touch (a loose ball won and immediately lost again) which is why the average is close to 2 — "
        "the median chain is exactly one event long."
    )

    st.markdown("---")
    st.header("3. Calculating action-based xT: a two-stage model")
    st.markdown(
        r"""
        Rather than feeding raw coordinates straight into a model, the tutorial engineers **polynomial features** first: every 1, 2 and 3-way combination of $x_0, x_1$ (pass start/end $x$) and $c_0, c_1$ (pass start/end distance from the pitch's centre line) — 34 columns in total, built live below. Football's threat surface curves sharply near the box, and giving a model $x_0 c_1^2$ or $c_0 x_1$ directly, rather than making it discover those interactions itself, is what lets a comparatively simple model capture that curvature.

        Two models are then fit on those 34 features:

        - **Model 1 — does this pass's chain reach a shot?** An [XGBoost](https://xgboost.readthedocs.io/) classifier, giving $P(\text{shot})$.
        - **Model 2 — how good was that shot?** A linear regression, fit only on passes whose chain *did* reach a shot, predicting the eventual shot's xG — reusing the exact Distance + Angle GLM model built on the *Fitting the xG Model* page as the training target, rather than the shot's raw 0/1 outcome. This gives $E[xG]$.

        $$xT = P(\text{shot}) \times E[xG]$$
        """
    )
    st.caption(
        f"Fit live on __N_PASSES__ accurate passes: XGBoost classifier for shot probability, plain linear regression for the "
        f"resulting shot's xG. The tutorial notes its own from-file XGBoost is a large step up on AUC over logistic regression "
        f"for stage one — that's the reason a boosted tree, not a second linear model, is used there.".replace(
            "__N_PASSES__", f"{len(result['moves']):,}"
        )
    )

    imp_df = (
        pd.DataFrame({"Feature": result["feature_cols"], "Importance": result["importances_shot"]})
        .sort_values("Importance", ascending=False)
        .head(10)
    )
    imp_chart = (
        alt.Chart(imp_df)
        .mark_bar()
        .encode(
            x=alt.X("Importance:Q", title="XGBoost feature importance (shot-probability model)"),
            y=alt.Y("Feature:N", sort="-x", title=None),
            tooltip=["Feature", alt.Tooltip("Importance:Q", format=".3f")],
        )
        .properties(width="container", height=280)
    )
    st.altair_chart(imp_chart, width="stretch")
    st.caption(
        "The 10 most important of the 34 engineered features for predicting whether a chain reaches a shot. Interaction "
        "terms involving the pass's end position dominate — consistent with the raw-coordinate version of this model on "
        "the same data, where end position mattered most too."
    )

    st.markdown(
        """
        This unlocks exactly the nuance a position-based grid can't reach:

        - **The value of the switch.** A long ball from touchline to touchline can leave the $x$-coordinate almost unchanged — a pure grid model would rate it near zero. This model sees the full vector, including the lateral shift, and can assign it real value if that pattern of switch tends to precede shots.
        - **Positive value for going backward.** A pass to a centre-back to escape a press moves *away* from goal in $x$, but if that pattern reliably precedes a goal a few passes later, the model learns to reward it rather than penalise it.
        """
    )

    st.subheader("A real goal, pass by pass")
    example_id = result["example_chain_id"]
    if example_id is None:
        st.info("No sufficiently clean example chain (4-6 passes, no zero-length duplicate events) was found in this dataset.")
    else:
        moves = result["moves"]
        chain_moves = moves.loc[moves["chain_id"] == example_id].sort_values("eventSec")

        with open(os.path.join(DATA_DIR, "players.json"), encoding="utf-8") as f:
            players = json.load(f)
        player_name = {p["wyId"]: fix_name(p["shortName"]) for p in players}
        with open(os.path.join(DATA_DIR, "teams.json"), encoding="utf-8") as f:
            teams = json.load(f)
        team_name = {t["wyId"]: t["name"] for t in teams}
        chain_team = team_name.get(int(chain_moves["teamId"].iloc[0]), "Unknown team")

        fig, ax = plt.subplots(figsize=(9, 6))
        pitch = Pitch(pitch_type="statsbomb", pitch_color="#0e1117", line_color="#4b4c52")
        pitch.draw(ax=ax)

        max_value = chain_moves["xT"].max()
        for _, row in chain_moves.iterrows():
            start_plot = (row["origin_x"] / 100 * 120, row["origin_y"] / 100 * 80)
            end_plot = (row["dest_x"] / 100 * 120, row["dest_y"] / 100 * 80)
            width = 1.5 + 6 * (row["xT"] / max_value if max_value > 0 else 0)
            pitch.arrows(
                start_plot[0], start_plot[1], end_plot[0], end_plot[1],
                width=width, headwidth=4, color="#4c8bf5", ax=ax,
            )
            mid_x, mid_y = (start_plot[0] + end_plot[0]) / 2, (start_plot[1] + end_plot[1]) / 2
            ax.text(mid_x, mid_y - 3, f"{row['xT']:.3f}", color="white", fontsize=9, ha="center")

        fig.suptitle(f"{chain_team}: build-up to a goal, valued pass by pass", fontsize=13, color="white", y=0.98)
        fig.patch.set_alpha(0)
        st.pyplot(fig)

        pass_list = ", ".join(f"{player_name.get(int(r['playerId']), '?')} ({r['xT']:.3f})" for _, r in chain_moves.iterrows())
        st.caption(
            f"A real {chain_team} possession chain from the 2017/18 season, {len(chain_moves)} passes ending in a goal. "
            f"Pass value climbs sharply on the final ball into a scoring position — exactly the pattern the diagrams in "
            f"this lesson describe. Passes in order: {pass_list}."
        )

    st.markdown("---")
    st.header("4. Who creates the most action-based threat?")
    st.markdown(
        """
        Summing every player's `xT` for the season, restricted to players with over 400 minutes, and adjusting for on-pitch possession share exactly as on the Radar Plots and Position-Based xT pages — the same live pipeline used throughout this course, just fed this page's action-based values instead.
        """
    )
    leaderboard = result["leaderboard"]
    if leaderboard is None:
        st.info("This section needs `data/Wyscout/matches_England.json` for minutes played.")
    else:
        top10 = leaderboard.head(10)[["shortName", "xT", "minutes_played", "possession", "xT_adjusted_per_90"]].rename(
            columns={
                "shortName": "Player",
                "xT": "Season xT",
                "minutes_played": "Minutes",
                "possession": "On-pitch possession",
                "xT_adjusted_per_90": "Possession-adj. xT / 90",
            }
        )
        top10["On-pitch possession"] = (top10["On-pitch possession"] * 100).round(1).astype(str) + "%"
        st.dataframe(top10.round(3), width="stretch", hide_index=True)

        top5_names = ", ".join(leaderboard.head(5)["shortName"].tolist())
        st.caption(
            f"Top five, live and possession-adjusted: {top5_names}. The tutorial's own top five — Özil, Fàbregas, Hazard, "
            f"Sánchez, David Silva — is the exact same set of players, just in a slightly different order, which is about "
            f"as strong a validation of this rebuild as this course can offer without access to the tutorial's original "
            f"pre-trained Bundesliga model."
        )

    st.markdown("---")
    st.header("5. Inverting the pipeline: threat denied (xD)")
    st.markdown(
        """
        The same idea runs in reverse for defending. Instead of valuing a pass that *sustains* a chain, value a defensive action by how much threat it *ends*: whenever a player wins the ball back — a duel won, a clearance, an interception — credit them with the `xT` of the very last pass the team they just dispossessed had completed. A high value there means the ball was regained in a genuinely dangerous position, not just anywhere on the pitch.
        """
    )
    xd_leaderboard = result["xd_leaderboard"]
    if xd_leaderboard is None:
        st.info("This section needs `data/Wyscout/matches_England.json` for minutes played.")
    else:
        top10_xd = xd_leaderboard.head(10)[["shortName", "threat_denied", "minutes_played"]].rename(
            columns={"shortName": "Player", "threat_denied": "Season threat denied (xD)", "minutes_played": "Minutes"}
        )
        st.dataframe(top10_xd.round(3), width="stretch", hide_index=True)
        st.caption(
            f"{result['n_regain_events']:,} regain actions (duels won, clearances, interceptions) found live across the "
            f"season, {result['n_regain_with_denied_value']:,} of them immediately following a chain that had completed "
            f"at least one accurate pass. The leaderboard is dominated by centre-backs — exactly what a metric built on "
            f"\"denying a genuinely threatening position\", rather than raw tackle counts, should produce."
        )

    st.markdown("---")
    st.header("6. VAEP and the future of action valuation")
    st.markdown(
        """
        The same $(x_1, y_1) \\to (x_2, y_2)$ idea, extended with **qualifiers** — was it a header or a foot pass, was the player under pressure, was it a through ball — is the basis of frameworks like **VAEP** (Valuing Actions by Estimating Probabilities) and StatsBomb's **On-Ball Value (OBV)**. Layering context onto the raw coordinates lets these models isolate the threat generated by *every* touch on the ball, not just passes.

        Lotte Bransen, together with Jan Van Haaren, has a lecture series covering this in depth:

        [Watch: introduction to valuing actions with statistical models and machine learning](https://youtu.be/xyyZLs_N1F0?si=CiTggR5o4XnzjEJz)

        It covers why traditional statistics fall short for assessing players, how to build up a performance assessment from individual actions, and what the VAEP framework specifically adds. Code for the full series is available on [GitHub](https://github.com/soccer-analytics-research).
        """
    )

    st.markdown("---")
    st.header("Challenge, solved live: xGChain on the Indian Super League")
    st.markdown(
        """
        The tutorial's own challenge: StatsBomb's free open data now includes the **2021/22 Indian Super League**. Working out xGChain there is genuinely simpler than the Wyscout pipeline above, because StatsBomb's event data already does two things Wyscout's doesn't:

        - a native `possession` column, already grouping every unbroken sequence — no manual chain-stitching needed;
        - a `shot_statsbomb_xg` column on every shot — no need to fit a custom xG model first.

        So the whole pipeline collapses to: for every possession that contains a shot, take that shot's `shot_statsbomb_xg`, and credit it to every player from the possessing team who touched the ball anywhere in that possession.
        """
    )

    def _fetch_isl_match_chain_rows(match_id):
        try:
            parser = Sbopen()
            events, _, _, _ = parser.event(match_id)
        except Exception:
            return []
        rows = []
        for _, grp in events.groupby("possession"):
            shots = grp.loc[grp["type_name"] == "Shot"]
            if shots.empty:
                continue
            shot_xg = shots["shot_statsbomb_xg"].iloc[-1]
            poss_team_id = grp["possession_team_id"].iloc[0]
            team_events = grp.loc[(grp["team_id"] == poss_team_id) & grp["player_id"].notna()]
            for _, row in team_events.iterrows():
                rows.append({"player_id": row["player_id"], "player_name": row["player_name"], "team_name": row["team_name"], "xGChain": shot_xg})
        return rows

    @st.cache_data(show_spinner="Fetching every 2021/22 Indian Super League match from StatsBomb (first load only, then cached)...")
    def load_isl_xgchain():
        parser = Sbopen()
        matches = parser.match(1238, 108)  # Indian Super League, 2021/2022
        match_ids = matches["match_id"].tolist()
        with ThreadPoolExecutor(max_workers=16) as pool:
            results = list(pool.map(_fetch_isl_match_chain_rows, match_ids))
        rows = [row for match_rows in results for row in match_rows]
        if not rows:
            return None, 0
        df = pd.DataFrame(rows)
        summary = df.groupby(["player_id", "player_name", "team_name"])["xGChain"].sum().reset_index()
        summary = summary.sort_values("xGChain", ascending=False).reset_index(drop=True)
        return summary, len(match_ids)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        isl_summary, isl_n_matches = load_isl_xgchain()

    if isl_summary is None:
        st.info("Couldn't fetch Indian Super League 2021/22 data from StatsBomb — this section needs network access.")
    else:
        top_isl = isl_summary.head(10).rename(
            columns={"player_name": "Player", "team_name": "Team", "xGChain": "Season xGChain"}
        )[["Player", "Team", "Season xGChain"]]
        st.dataframe(top_isl.round(3), width="stretch", hide_index=True)
        winner = isl_summary.iloc[0]
        st.caption(
            f"{isl_n_matches} matches, {isl_summary['player_id'].nunique()} players. **{winner['player_name']}** "
            f"({winner['team_name']}) stands out the most, with {winner['xGChain']:.2f} total xGChain across the season — "
            f"season totals here, not possession-adjusted per-90, matching how xGChain is conventionally reported."
        )

    st.markdown("---")
    st.header("Interactive exploration: action-based pass valuator")
    st.markdown(
        """
        Tap the pitch below to set a pass's start and end point and see this model's live valuation — using the exact two-stage model fit above, not a lookup table. Try a horizontal switch (same start/end column, opposite flanks), a straight forward line-breaker, and a backward pass, to see the patterns described above play out on real data.
        """
    )

    PV_COLS, PV_ROWS = 24, 16
    cell_centers = pd.DataFrame(
        [
            {"col": c, "row": r, "x": (c + 0.5) / PV_COLS * 100, "y": (r + 0.5) / PV_ROWS * 100}
            for r in range(PV_ROWS)
            for c in range(PV_COLS)
        ]
    )

    presets = {
        "Custom (tap the pitch)": None,
        "Switch of play (final third, same x)": ((19, 2), (19, 13)),
        "Line-breaking forward pass": ((14, 8), (19, 8)),
        "Backward pass to escape a press": ((16, 8), (12, 8)),
    }
    preset_choice = st.radio("Try a pattern", list(presets.keys()), horizontal=True, key="pv_preset")

    target = st.radio("Tap the pitch to set:", ["Pass start", "Pass end"], horizontal=True, key="pv_target")

    if "pv_start" not in st.session_state:
        st.session_state["pv_start"] = None
    if "pv_end" not in st.session_state:
        st.session_state["pv_end"] = None

    if presets[preset_choice] is not None:
        st.session_state["pv_start"], st.session_state["pv_end"] = presets[preset_choice]

    cell_selection = alt.selection_point(name="select_pv_cell", fields=["col", "row"])
    pv_chart = (
        alt.Chart(cell_centers)
        .mark_rect(stroke="#0e1117", strokeWidth=0.5, fill="#1a3a1a", opacity=0.35)
        .encode(
            x=alt.X("col:O", title="Column (0 = own goal, 23 = attacking goal)", axis=alt.Axis(labelAngle=0, values=[])),
            y=alt.Y("row:O", title=None, sort="descending", axis=alt.Axis(values=[])),
        )
        .add_params(cell_selection)
        .properties(width="container", height=360)
    )
    pv_event = st.altair_chart(pv_chart, on_select="rerun", selection_mode=["select_pv_cell"], key="pv_pitch_chart", width="stretch")

    clicked = None
    if pv_event and pv_event.get("selection", {}).get("select_pv_cell"):
        point = pv_event["selection"]["select_pv_cell"][0]
        clicked = (int(point["col"]), int(point["row"]))
        if target == "Pass start":
            st.session_state["pv_start"] = clicked
        else:
            st.session_state["pv_end"] = clicked

    pv_start = st.session_state["pv_start"]
    pv_end = st.session_state["pv_end"]

    def cell_to_xy(cell):
        c, r = cell
        return (c + 0.5) / PV_COLS * 100, (r + 0.5) / PV_ROWS * 100

    col1, col2, col3 = st.columns(3)
    with col1:
        start_label = f"[C:{pv_start[0]}, R:{pv_start[1]}]" if pv_start else "Select origin"
        st.metric("Pass start", start_label)
    with col2:
        end_label = f"[C:{pv_end[0]}, R:{pv_end[1]}]" if pv_end else "Select target"
        st.metric("Pass end", end_label)
    with col3:
        if pv_start and pv_end:
            x0, y0 = cell_to_xy(pv_start)
            x1, y1 = cell_to_xy(pv_end)
            p_shot, p_xg, xt_value = predict_action_value(result["model_shot"], result["model_xg"], result["feature_cols"], x0, y0, x1, y1)
            st.metric("Pass value (xT)", f"{xt_value:.4f}")
        else:
            st.metric("Pass value (xT)", "—")

    if pv_start and pv_end:
        st.caption(
            f"P(shot | this pass's chain) = {p_shot:.3f}  ·  E[xG | shot] = {p_xg:.3f}  ·  "
            f"same start column as end column: {'yes — a pure lateral move, no forward progress in x' if pv_start[0] == pv_end[0] else 'no'}"
            + (", and it still carries positive value" if pv_start[0] == pv_end[0] and xt_value > 0 else "")
            + (". End column is *behind* the start column — a backward pass — and it still carries positive value." if pv_end[0] < pv_start[0] and xt_value > 0 else "")
        )

st.markdown("---")
col1, col2 = st.columns(2)
with col1:
    if st.button("Back to Building a Position-Based xT model", key="back_bottom"):
        st.switch_page("pages/04b_Position_Based_xT.py")
with col2:
    if st.button("Next: Installing Streamlit & Twelve"):
        st.switch_page("pages/02d_Installing_Streamlit_Twelve.py")
