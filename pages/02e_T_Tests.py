import json
import os
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import ttest_1samp, ttest_ind

from utils.glossary import term_tooltip

st.set_page_config(page_title="Using t-tests")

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

st.title("Using t-tests")

st.markdown(
    """
    This module transitions from basic categorical counting into parametric hypothesis testing, letting you move past raw averages and quantify whether a tactical performance delta is statistically meaningful or just noise. In this tutorial we demonstrate how to check if values are significantly different from each other using t-tests, with corner counts as the running example.
    """
)

st.code(
    """
import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
import os
import pathlib
import warnings
pd.options.mode.chained_assignment = None
warnings.filterwarnings('ignore')
    """,
    language="python",
)

DATA_DIR = os.path.join(str(pathlib.Path(__file__).resolve().parent.parent), "data", "Wyscout")


@st.cache_data
def load_corners_by_game():
    events_path = os.path.join(DATA_DIR, "events_England.parquet")
    teams_path = os.path.join(DATA_DIR, "teams.json")
    if not (os.path.exists(events_path) and os.path.exists(teams_path)):
        return None

    events = pd.read_parquet(events_path)
    with open(teams_path) as f:
        teams = json.load(f)
    teams_df = pd.DataFrame(teams).rename(columns={"wyId": "teamId"})

    corners = events.loc[events["subEventName"] == "Corner"]
    by_game = corners.groupby(["teamId", "matchId"]).size().reset_index(name="counts")
    by_game = by_game.merge(teams_df[["name", "teamId"]], how="left", on="teamId")
    return by_game


corners_by_game = load_corners_by_game()

st.subheader("1. Opening the dataset")
st.markdown(
    """
    First we open the data. For this example we use Wyscout data from the 2017/18 Premier League season. Also, we open the file containing all teams in the Wyscout database.

    The syllabus text describes splitting the raw event file into 13 numbered chunks (`events_England_1.json` ... `events_England_13.json`) to fit GitHub's file size limits. If you've added a `data/Wyscout` folder locally, it more likely looks like the single combined file below — plus a pre-converted `events_England.parquet`, which is roughly 14x smaller and dramatically faster to load than parsing 188MB of raw JSON on every run:
    """
)
st.code(
    """
# Raw JSON (matches the syllabus intent, single combined file instead of 13 chunks)
path = os.path.join(str(pathlib.Path().resolve()), 'data', 'Wyscout', 'events_England.json')
with open(path) as f:
    data = json.load(f)
train = pd.DataFrame(data)

# Faster in practice: read the pre-converted parquet file instead
train = pd.read_parquet(os.path.join(str(pathlib.Path().resolve()), 'data', 'Wyscout', 'events_England.parquet'))

# Team data
path = os.path.join(str(pathlib.Path().resolve()), 'data', 'Wyscout', 'teams.json')
with open(path) as f:
    teams = json.load(f)
teams_df = pd.DataFrame(teams).rename(columns={"wyId": "teamId"})
    """,
    language="python",
)

st.subheader("2. Preparing the dataset")
st.markdown(
    """
    First we take out corners. Then we sum them by team, and merge with the team dataframe to keep their names. We repeat the same, but calculate corners taken by each team per game.
    """
)
st.code(
    """
# Get corners
corners = train.loc[train["subEventName"] == "Corner"]

# Count corners by team
corners_by_team = corners.groupby(['teamId']).size().reset_index(name='counts')
summary = corners_by_team.merge(teams_df[["name", "teamId"]], how="left", on="teamId")

# Count corners by team by game
corners_by_game = corners.groupby(['teamId', 'matchId']).size().reset_index(name='counts')
summary2 = corners_by_game.merge(teams_df[["name", "teamId"]], how="left", on="teamId")
    """,
    language="python",
)

if corners_by_game is None:
    st.info(
        "Live charts below need `data/Wyscout/events_England.parquet` and `data/Wyscout/teams.json`. "
        "The written walkthrough and code still apply either way."
    )
else:
    team_names = sorted(corners_by_game["name"].dropna().unique())

    def format_figure(ax):
        ax.legend(loc="upper left")
        ax.set_ylim(0, 0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xlabel("Corners")
        ax.set_ylabel("Proportion of games")
        ax.set_xticks(np.arange(0, 21, step=1))

    st.subheader("3. One-sample one-sided t-test")
    st.markdown(
        """
        Imagine it's established that teams typically get 6 corners in a match. Attacking teams might be expected to get more than this — let's check.
        """
    )

    one_sample_team = st.selectbox("Team", team_names, index=team_names.index("Manchester City") if "Manchester City" in team_names else 0)
    popmean = st.slider("Baseline corners per match (H₀)", 2, 10, 6)

    team_corners = corners_by_game.loc[corners_by_game["name"] == one_sample_team]["counts"]

    fig1, ax1 = plt.subplots(1, 1)
    ax1.hist(team_corners, np.arange(0.01, 20.5, 1), color="lightblue", edgecolor="white", alpha=0.5, label=one_sample_team, density=True, align="right")
    format_figure(ax1)
    st.pyplot(fig1)

    mean, std = team_corners.mean(), team_corners.std()
    st.write(f"{one_sample_team} typically had **{mean:.2f} ± {std:.2f}** corners per match in the 2017/18 season.")

    st.code(
        """
from scipy.stats import ttest_1samp
t, pvalue = ttest_1samp(team_corners, popmean=6)
    """,
        language="python",
    )

    t_two, p_two = ttest_1samp(team_corners, popmean=popmean)
    t_one, p_one = ttest_1samp(team_corners, popmean=popmean, alternative="greater")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Default (two-sided) p-value", f"{p_two:.4f}")
    with col2:
        st.metric("Corrected (one-sided, 'greater') p-value", f"{p_one:.4f}")

    verdict = "reject" if p_two < 0.05 else "cannot reject"
    st.write(
        f"The t-statistic is {t_two:.2f}. Using the default two-sided test, we {verdict} the null hypothesis "
        f"that {one_sample_team} average {popmean} corners a match."
    )

    st.subheader("4. Two-sample two-sided t-test")
    st.markdown(
        """
        Here we compare two teams' corners per match.
        """
    )

    col1, col2 = st.columns(2)
    with col1:
        team_a = st.selectbox("Team A", team_names, index=team_names.index("Liverpool") if "Liverpool" in team_names else 0)
    with col2:
        team_b = st.selectbox("Team B", team_names, index=team_names.index("Everton") if "Everton" in team_names else 1)

    a_corners = corners_by_game.loc[corners_by_game["name"] == team_a]["counts"]
    b_corners = corners_by_game.loc[corners_by_game["name"] == team_b]["counts"]

    fig2, ax2 = plt.subplots(1, 1)
    ax2.hist(a_corners, np.arange(0.01, 15.5, 1), color="red", edgecolor="white", alpha=1.0, label=team_a, density=True, align="right")
    ax2.hist(b_corners, np.arange(0.01, 15.5, 1), color="blue", edgecolor="black", alpha=0.25, label=team_b, density=True, align="right")
    format_figure(ax2)
    st.pyplot(fig2)

    st.write(f"{team_a}: {a_corners.mean():.2f} ± {a_corners.std():.2f} corners per match.")
    st.write(f"{team_b}: {b_corners.mean():.2f} ± {b_corners.std():.2f} corners per match.")

    st.code(
        """
from scipy.stats import ttest_ind
t, pvalue = ttest_ind(a=team_a_corners, b=team_b_corners, equal_var=True)
    """,
        language="python",
    )

    t_student, p_student = ttest_ind(a=a_corners, b=b_corners, equal_var=True)
    t_welch, p_welch = ttest_ind(a=a_corners, b=b_corners, equal_var=False)

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Student's t-test (equal_var=True)", f"t={t_student:.2f}, p={p_student:.4f}")
    with col2:
        st.metric("Welch's t-test (equal_var=False)", f"t={t_welch:.2f}, p={p_welch:.4f}")

st.markdown("---")
st.header("Going Further: Critique & Improvements")
st.markdown(
    """
    There are a few key statistical assumptions, structural traps, and syntax nuances to watch out for when using t-tests on football match metrics.
    """
)

st.subheader("1. The hidden trap in `scipy.stats.ttest_1samp`")
st.markdown(
    r"""
    The syllabus walks through a **one-sided** hypothesis ($H_1: \mu > 6$), but `ttest_1samp` computes a **two-sided** p-value by default ($H_1: \mu \neq 6$).

    Because the Student's t-distribution is symmetrical, the true one-sided p-value is exactly half the two-sided value, provided the sample mean lies in the direction of the alternative. The script above still rejects the null either way because `0.01 < 0.05`, but for a rigorous one-sided test you should pass the directional parameter explicitly:
    """
)
st.code(
    """
# The modern, correct way to specify a one-sided upper-tail alternative
t, pvalue = ttest_1samp(city_corners, popmean=6, alternative='greater')
    """,
    language="python",
)

st.subheader("2. Structural pitfalls of count data (the Poisson problem)")
st.markdown(
    """
    The t-test assumes normally distributed data. Corners, cards and goals are discrete, non-negative counts that naturally follow a **Poisson** or **negative binomial** distribution, not a Gaussian — notice the distributions above are bounded at zero and can carry a positive skew (e.g. an isolated 19-corner outlier game).
    """
)
term_tooltip(
    "Poisson distribution",
    """
    The **Poisson distribution** models the number of times an event occurs in a fixed interval (a match, a season), given a known average rate, when events happen independently of each other.

    - It only takes non-negative integer values (0, 1, 2, ...) — a good fit for counts like corners or goals, which can never go below zero.
    - Its variance equals its mean, so as the average count rises, so does the spread. Real match data often has *more* spread than that (over-dispersion), which is why the **negative binomial distribution** is sometimes preferred — it's a Poisson with an extra parameter to allow variance to grow faster than the mean.
    """,
)
st.markdown(
    """
    The test still holds up because of the **Central Limit Theorem**: for a sufficiently large sample (typically n > 30), the *sampling distribution of the mean* tends toward normality regardless of the population's shape. A Premier League season gives you n = 38 matches per team, clearing that bar.

    > **Small-sample caveat:** for a short tournament (a 3-match World Cup group stage, a 5-game Champions League run), the CLT doesn't have enough matches to kick in. A parametric t-test becomes unstable there — pivot to a non-parametric alternative like the Mann-Whitney U test (`scipy.stats.mannwhitneyu`).
    """
)

st.subheader("3. Variance and sample size alignment in the two-sample test")
st.markdown(
    """
    `ttest_ind(..., equal_var=True)` runs a standard Student's t-test, which assumes both teams' distributions share identical variance. Teams with radically different tactical models — a volatile, transitional side vs. an ultra-structured possession side — often have genuinely divergent variances, and assuming equal variance when it doesn't hold can understate your p-value, producing false positives.

    The safer default is **Welch's t-test**, which adjusts degrees of freedom based on each sample's own variance and size — shown side-by-side above.
    """
)
st.code(
    """
# Robust to unequal variances (Welch's t-test)
t, pvalue = ttest_ind(a=team_a_corners, b=team_b_corners, equal_var=False)
    """,
    language="python",
)

st.subheader("4. Which teams deviate significantly from the league?")
st.markdown(
    """
    Rather than picking two teams by hand, we can loop Welch's t-test across every team, comparing each team's per-game corner count against the pooled per-game corners of every *other* team, to isolate who deviates significantly from the rest of the league.
    """
)
st.code(
    """
from scipy.stats import ttest_ind

results = []
for team in summary2['name'].dropna().unique():
    team_games = summary2.loc[summary2['name'] == team, 'counts']
    rest_games = summary2.loc[summary2['name'] != team, 'counts']
    if len(team_games) < 5:
        continue
    t, p = ttest_ind(team_games, rest_games, equal_var=False)
    results.append((team, len(team_games), team_games.mean(), rest_games.mean(), t, p))

deviation_df = pd.DataFrame(
    results, columns=['team', 'n', 'team_mean', 'league_mean_excl', 't', 'p']
).sort_values('p')
    """,
    language="python",
)

if corners_by_game is not None:
    results = []
    for team in team_names:
        team_games = corners_by_game.loc[corners_by_game["name"] == team, "counts"]
        rest_games = corners_by_game.loc[corners_by_game["name"] != team, "counts"]
        if len(team_games) < 5:
            continue
        t_val, p_val = ttest_ind(team_games, rest_games, equal_var=False)
        results.append(
            {
                "Team": team,
                "Games": len(team_games),
                "Team mean": round(team_games.mean(), 2),
                "League mean (excl.)": round(rest_games.mean(), 2),
                "t": round(t_val, 2),
                "p": round(p_val, 4),
                "Significant (p<0.05)": "Yes" if p_val < 0.05 else "",
            }
        )
    deviation_df = pd.DataFrame(results).sort_values("p").reset_index(drop=True)
    st.dataframe(deviation_df, width="stretch")
    st.caption(
        "Manchester City sit apart as the clearest positive outlier (highest corners per game, lowest p-value); "
        "several low-possession teams sit significantly below the league mean at the other end."
    )

st.markdown("---")
st.subheader("Technical summary")
summary_table = pd.DataFrame(
    [
        {"Test variant": "One-sample, one-sided", "Function": "ttest_1samp", "Key parameter": "alternative='greater'", "Use case": "Verifying if a team outperforms a known league baseline."},
        {"Test variant": "Two-sample, two-sided", "Function": "ttest_ind", "Key parameter": "equal_var=False", "Use case": "Rigorously comparing two distinct teams' performance metrics."},
    ]
)
st.table(summary_table)

st.markdown("---")
if st.button("Back to Course Content"):
    st.switch_page("pages/02_Course_Content.py")
