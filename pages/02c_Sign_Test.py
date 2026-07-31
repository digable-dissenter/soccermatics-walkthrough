import streamlit as st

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

st.subheader("3. Testing the hypothesis")
st.markdown(
    """
    Now we can test the hypothesis that Heung-Min Son is indeed ambidextrous. To do so, a sign test is used with a significance level of 0.05.

    After conducting the test, we check the p-value. If it is less than 0.05, we reject the null hypothesis. Otherwise, we conclude that there is not enough evidence to say there's a difference. In this case, the p-value is high, so we cannot reject the null hypothesis that he shoots equally often with both feet.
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

# P-value amounts to 0.142 - We do not reject null hypothesis - Heung-Min Son is ambidextrous
    """,
    language="python",
)

st.markdown("---")
if st.button("Back to Course Content"):
    st.switch_page("pages/02_Course_Content.py")