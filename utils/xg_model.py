import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf

from utils.xt_model import parse_tag_ids

GOAL_WIDTH = 7.32
GOAL_TAG = 101


def fit_shot_xg_model(events):
    """Fit the same Distance + Angle (+interactions) GLM shot xG model used on the
    "Fitting the xG Model" page. Returns (shots, model), where `shots` is the events
    dataframe filtered to `subEventName == 'Shot'` with an added 'xG' column, indexed
    exactly like the corresponding rows of `events` so it can be mapped straight back.
    """
    shots = events.loc[events["subEventName"] == "Shot"].copy()
    if "tag_ids" not in shots.columns:
        shots["tag_ids"] = shots["tags"].apply(parse_tag_ids)
    shots["Goal"] = shots["tag_ids"].apply(lambda s: 1 if GOAL_TAG in s else 0)

    shots["X"] = (100 - shots["origin_x"]) * 105 / 100
    shots["C"] = (shots["origin_y"] - 50).abs() * 68 / 100
    shots["Distance"] = np.sqrt(shots["X"] ** 2 + shots["C"] ** 2)
    raw_angle = np.arctan(GOAL_WIDTH * shots["X"] / (shots["X"] ** 2 + shots["C"] ** 2 - (GOAL_WIDTH / 2) ** 2))
    shots["Angle"] = np.where(raw_angle > 0, raw_angle, raw_angle + np.pi)
    shots["X2"] = shots["X"] ** 2
    shots["C2"] = shots["C"] ** 2
    shots["AX"] = shots["Angle"] * shots["X"]

    model = smf.glm("Goal ~ Angle + Distance + X + C + X2 + C2 + AX", data=shots, family=sm.families.Binomial()).fit()
    shots["xG"] = model.predict(shots)
    return shots, model
