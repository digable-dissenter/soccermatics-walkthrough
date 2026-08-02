import json
import os
import pathlib

import pandas as pd
import streamlit as st
from statsmodels.stats.descriptivestats import sign_test

from utils.glossary import term_tooltip

st.set_page_config(page_title="The Sign Test")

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

st.title("The Sign Test")

st.markdown(
    """
    In this tutorial, we demonstrate how to check for a statistically significant difference between two samples using the sign test. To do so, we provide an example in which we check if Heung-Min Son shoots with both feet the same number of times.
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
def load_son_shot_split():
    events_path = os.path.join(DATA_DIR, "events_England.parquet")
    players_path = os.path.join(DATA_DIR, "players.json")
    if not (os.path.exists(events_path) and os.path.exists(players_path)):
        return None

    events = pd.read_parquet(events_path)
    with open(players_path) as f:
        players = json.load(f)
    player_df = pd.DataFrame(players)

    son_id = player_df.loc[player_df["shortName"] == "Son Heung-Min"]["wyId"].iloc[0]

    shots = events.loc[events["subEventName"] == "Shot"]
    son_shots = shots.loc[shots["playerId"] == son_id].copy()

    def tag_ids(tags):
        if len(tags) == 0:
            return set()
        return {int(x) for x in str(tags[0]).split(",") if x}

    son_shots["tag_ids"] = son_shots["tags"].apply(tag_ids)
    son_shots["is_left"] = son_shots["tag_ids"].apply(lambda s: 401 in s)
    son_shots["is_right"] = son_shots["tag_ids"].apply(lambda s: 402 in s)

    return int(son_shots["is_left"].sum()), int(son_shots["is_right"].sum()), len(son_shots)


son_split = load_son_shot_split()

st.subheader("1. Opening the dataset")
st.markdown(
    """
    First, we open the data. For this example, we will use Wyscout data from the 2017/18 Premier League season. We also open the file containing all players in the Wyscout database to get player IDs.
    """
)
st.code(
    """
# Note: This assumes you have the Wyscout data in a 'data/Wyscout' directory.
# The event data is split into multiple files.

train = pd.DataFrame()
for i in range(13):
    file_name = f'events_England_{i+1}.json'
    path = os.path.join(str(pathlib.Path().resolve()), 'data', 'Wyscout', file_name)
    with open(path) as f:
        data = json.load(f)
    train = pd.concat([train, pd.DataFrame(data)])

path = os.path.join(str(pathlib.Path().resolve()),"data", 'Wyscout', 'players.json')
with open(path) as f:
    players = json.load(f)
player_df = pd.DataFrame(players)
    """,
    language="python",
)

st.subheader("2. Preparing the dataset")
st.markdown(
    """
    First, we filter the events to only keep shots. Then, we find Son's `wyId` in the player database. As the next step, we keep only the shots taken by him.

    We then identify shots taken with his left foot (tag ID `401`) and right foot (tag ID `402`). Finally, we create a list containing `1` for each left-foot shot and `-1` for each right-foot shot.
    """
)
st.code(
    """
# Filter for shots
shots = train.loc[train['subEventName'] == 'Shot']

# Get Son's ID
son_id = player_df.loc[player_df["shortName"] == "Son Heung-Min"]["wyId"].iloc[0]

# Get Son's shots
son_shots = shots.loc[shots["playerId"] == son_id]

# Filter for left and right foot shots using the tags column
lefty_shots = son_shots.loc[son_shots.apply(lambda x: {'id': 401} in x.tags, axis=1)]
righty_shots = son_shots.loc[son_shots.apply(lambda x: {'id': 402} in x.tags, axis=1)]

# Create a list with 1 for left-foot shots and -1 for right-foot shots
l = [1] * len(lefty_shots)
l.extend([-1] * len(righty_shots))
    """,
    language="python",
)

if son_split is not None:
    st.info(
        "**Real-data quirk:** the raw JSON `tags` column is a list of `{'id': ...}` dicts, as above. "
        "If you're working from the pre-converted `events_England.parquet` (much faster to load), tags are "
        "instead stored as a single comma-separated string per event — e.g. `['402,1216,1802']` — so the "
        "membership check becomes `401 in {int(x) for x in tags[0].split(',')}` rather than `{'id': 401} in tags`. "
        "The live results on this page use the parquet file with that corrected parser."
    )

st.subheader("3. Testing the hypothesis")
st.markdown(
    """
    Now we can test the hypothesis that Heung-Min Son is indeed ambidextrous. To do so, a sign test is used with a significance level of 0.05.

    After conducting the test, we check the p-value. If it is less than 0.05, we reject the null hypothesis. Otherwise, we conclude that there is not enough evidence to say there's a difference.
    """
)
st.code(
    """
from statsmodels.stats.descriptivestats import sign_test

test = sign_test(l, mu0=0)
pvalue = test[1]

if pvalue < 0.05:
    print(f"P-value amounts to {pvalue:.3f} - We reject null hypothesis - Heung-Min Son is not ambidextrous")
else:
    print(f"P-value amounts to {pvalue:.3f} - We do not reject null hypothesis - Heung-Min Son is ambidextrous")
    """,
    language="python",
)

if son_split is None:
    st.info(
        "Live results below need `data/Wyscout/events_England.parquet` and `data/Wyscout/players.json`. "
        "The written walkthrough and code above still apply either way."
    )
else:
    left_count, right_count, total_shots = son_split

    chart_df = pd.DataFrame({"Foot": ["Left", "Right"], "Shots": [left_count, right_count]})
    st.bar_chart(chart_df.set_index("Foot"), width="stretch")

    l = [1] * left_count + [-1] * right_count
    m_stat, pvalue = sign_test(l, mu0=0)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Left-foot shots", left_count)
    with col2:
        st.metric("Right-foot shots", right_count)
    with col3:
        st.metric("Sign test p-value", f"{pvalue:.3f}")

    verdict = "reject" if pvalue < 0.05 else "do not reject"
    st.write(
        f"P-value amounts to **{pvalue:.3f}** — we **{verdict}** the null hypothesis that Heung-Min Son shoots "
        f"equally often with both feet, based on {total_shots} shots in the 2017/18 season "
        f"({left_count} left, {right_count} right; the remaining shots were headers or other body parts)."
    )

st.markdown("---")
st.header("Going Further: Critique & Improvements")
st.markdown(
    """
    This is an elegant application of non-parametric statistics to quantify a classic footballing eye-test narrative: the ambidexterity of Heung-Min Son. Before using this script on other players or scaling it out, there are a few things worth tightening up.
    """
)

st.subheader("1. Vectorization and the headers problem")
st.markdown(
    """
    Using `.apply(lambda x: ...)` row-by-row across a large DataFrame works, but is slow. It's also worth noticing that the script takes *all* of a player's shots and splits them into left- and right-foot arrays — completely ignoring headed attempts. For Son this barely matters, but scale the same script up to a striker like Harry Kane or Erling Haaland and headers will pollute the baseline, biasing the foot split.

    A cleaner, more explicit approach isolates the two feet and filters out anything that's neither:
    """
)
st.code(
    """
# Vectorised extraction of foot tags
son_shots['is_left'] = son_shots['tags'].apply(lambda tags: any(t['id'] == 401 for t in tags))
son_shots['is_right'] = son_shots['tags'].apply(lambda tags: any(t['id'] == 402 for t in tags))

# Filter out non-foot shots (e.g. headers, deflections) before counting
left_count = son_shots['is_left'].sum()
right_count = son_shots['is_right'].sum()
    """,
    language="python",
)

st.subheader("2. Statistical mechanics: how the Sign Test works")
st.markdown(
    r"""
    The **Sign Test** is a non-parametric test used to determine whether the median of a paired sample, or a single distribution, differs from a hypothesised value ($\mu_0$).

    In this application:

    * **Null hypothesis ($H_0$):** the probability of a shot being taken with the left foot is exactly equal to the probability of it being taken with the right foot ($p = 0.5$) — Son has no structural preference.
    * **Alternative hypothesis ($H_1$):** there is a structural foot preference ($p \neq 0.5$).
    * **The math:** the list of `1`s (left) and `-1`s (right) is converted into a simple binomial problem. It ignores magnitude entirely and looks strictly at the *signs* of the data points relative to $\mu_0 = 0$.

    Because it maps exactly onto a coin-flip scenario, `statsmodels.stats.descriptivestats.sign_test` calculates an exact p-value from the **binomial distribution's cumulative distribution function**:
    """
)
st.latex(r"\text{P-value} = 2 \times \sum_{k=0}^{M} \binom{n}{k} (0.5)^n")
st.markdown(
    """
    where $n$ is the total number of footed shots, and $M$ is the number of shots taken with the less frequent foot.
    """
)

st.subheader("3. The power / sample size caveat")
st.markdown(
    """
    A p-value around `0.14` means that if Son were perfectly ambidextrous, there is roughly a 14% chance of seeing a foot split at least this extreme purely from random variance. Since that's above 0.05, we fail to reject the null hypothesis.

    Remember the golden rule of hypothesis testing: **failing to reject the null hypothesis does not mean we've proven it true** — it means we lack sufficient evidence to discard it.

    Non-parametric tests like the Sign Test are robust precisely because they make no assumptions about the underlying distribution. The trade-off is **lower statistical power** than parametric alternatives. If Son actually had a slight, subtle preference for one foot, a single season of Premier League shot data (2017/18) might simply not contain enough events to detect it.
    """
)

st.subheader("4. Chi-Square Goodness-of-Fit: an alternative, not a more powerful one")
st.markdown(
    """
    A natural follow-up question is whether a **Chi-Square Goodness-of-Fit test** would be more powerful for this same foot-split problem. The setup is similar: compare observed left/right counts against the counts expected under $H_0$ ($p = 0.5$ each).
    """
)
st.code(
    """
from scipy.stats import chisquare

n = left_count + right_count
observed = [left_count, right_count]
expected = [n / 2, n / 2]

chi2_stat, chi2_pvalue = chisquare(observed, f_exp=expected)

if chi2_pvalue < 0.05:
    print(f"Chi-square p-value {chi2_pvalue:.3f} - reject null hypothesis")
else:
    print(f"Chi-square p-value {chi2_pvalue:.3f} - do not reject null hypothesis")
    """,
    language="python",
)

st.markdown(
    """
    Here's the important caveat: for a single binary split tested against a fixed 0.5 proportion, the Chi-Square statistic is mathematically the square of the normal-approximation z-score used to approximate the same exact binomial test the Sign Test already performs. In other words, **the two tests are asymptotically equivalent here** — Chi-Square isn't meaningfully more powerful, it's a
    """,
)
term_tooltip(
    "large-sample approximation",
    """
    A **large-sample approximation** is a statistical method that uses a normal (or other standard) distribution to estimate the behaviour of a test statistic or estimator when the sample size $n$ is large.

    **Core principles**
    - **Central Limit Theorem (CLT):** the distribution of a sample statistic (like the sample mean) approaches a normal distribution as sample size increases, regardless of the underlying population distribution.
    - **Rule of thumb:** $n \\geq 30$ is commonly considered sufficient for a reliable normal approximation in many basic mean and proportion tests.
    - **Simplification:** replaces complex exact probability calculations or hard-to-find exact critical tables with standard normal Z-scores.

    **Common applications**
    - Confidence intervals for population means or proportions, using the sample standard deviation and a Z-critical value.
    - Nonparametric tests: converting rank-sum or sign statistics (e.g. Mann-Whitney, Wilcoxon) into standard normal approximations for large numbers of observations.
    """,
)
st.markdown(
    """
    to the same underlying test, and it additionally relies on the rule-of-thumb that expected cell counts should be at least 5, whereas the exact Sign Test/binomial test is valid at any sample size.

    Where you would actually gain power is by **not collapsing each shot to a binary sign**. If you kept the underlying continuous magnitude — for example the xG or shot quality associated with each attempt — a paired test such as the **Wilcoxon signed-rank test** uses more of the information in the data and will typically detect a real effect with a smaller sample than either the Sign Test or the Chi-Square approximation.
    """
)

st.markdown("---")
if st.button("Back to Course Content"):
    st.switch_page("pages/02_Course_Content.py")
