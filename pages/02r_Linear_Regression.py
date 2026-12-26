import os
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import streamlit as st

from utils.glossary import term_tooltip

st.set_page_config(page_title="Linear regression")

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

st.title("Linear regression")

st.markdown(
    """
    We're going to look at the relationship between age and minutes played.

    [Watch the video](https://youtu.be/TnOqoeVPnXE)

    Work through the code alongside the video, or afterwards.
    """
)

st.code(
    """
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
    """,
    language="python",
)

st.header("1. Opening the data")
st.markdown(
    """
    This example uses data downloaded from FBref on players in La Liga — just the age and minutes-played columns, and only the first 20 observations, to keep the fitting process easy to visualise.
    """
)
st.code(
    """
num_obs = 20
laliga_df = pd.read_csv("playerstats.csv", delimiter=',')

minutes_model = pd.DataFrame()
minutes_model = minutes_model.assign(minutes=laliga_df['Min'][0:num_obs])
minutes_model = minutes_model.assign(age=laliga_df['Age'][0:num_obs])

# Make an age-squared column so we can fit a polynomial model
minutes_model = minutes_model.assign(age_squared=np.power(laliga_df['Age'][0:num_obs], 2))
    """,
    language="python",
)

DATA_DIR = os.path.join(str(pathlib.Path(__file__).resolve().parent.parent), "data", "Wyscout")


@st.cache_data
def load_playerstats():
    path = os.path.join(DATA_DIR, "playerstats.csv")
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


laliga_df = load_playerstats()

if laliga_df is None:
    st.info("This page needs `data/Wyscout/playerstats.csv`.")
    st.stop()

NUM_OBS = 20
minutes_model = pd.DataFrame()
minutes_model = minutes_model.assign(minutes=laliga_df["Min"][0:NUM_OBS])
minutes_model = minutes_model.assign(age=laliga_df["Age"][0:NUM_OBS])
minutes_model = minutes_model.assign(age_squared=np.power(laliga_df["Age"][0:NUM_OBS], 2))

st.markdown("---")
st.header("2. Plotting the data")
st.code(
    """
fig, ax = plt.subplots(num=1)
ax.plot(minutes_model['age'], minutes_model['minutes'], linestyle='none', marker='.', markersize=10, color='blue')
ax.set_ylabel('Minutes played')
ax.set_xlabel('Age')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.xlim((15, 40))
plt.ylim((0, 3000))
plt.show()
    """,
    language="python",
)

fig1, ax1 = plt.subplots()
ax1.plot(minutes_model["age"], minutes_model["minutes"], linestyle="none", marker=".", markersize=10, color="blue")
ax1.set_ylabel("Minutes played")
ax1.set_xlabel("Age")
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.set_xlim(15, 40)
ax1.set_ylim(0, 3000)
st.pyplot(fig1)

st.markdown("---")
st.header("3. Fitting the model")
st.markdown("We begin with a straight-line linear regression:")
st.latex(r"y = \beta_0 + \beta_1 x")
st.code(
    """
model_fit = smf.ols(formula='minutes ~ age', data=minutes_model).fit()
print(model_fit.summary())
b = model_fit.params
    """,
    language="python",
)

linear_fit = smf.ols(formula="minutes ~ age", data=minutes_model).fit()
st.text(str(linear_fit.summary()))

st.markdown("---")
st.header("4. Comparing the fit")
st.markdown(
    """
    Now we plot the fitted line through the data:
    """
)
st.latex(r"y = \beta_0 + \beta_1 x")
st.markdown("using the parameters estimated by the model fit.")
st.code(
    """
fig, ax = plt.subplots(num=1)
ax.plot(minutes_model['age'], minutes_model['minutes'], linestyle='none', marker='.', markersize=10, color='blue')
ax.set_ylabel('Minutes played')
ax.set_xlabel('Age')
plt.xlim((15, 40))
plt.ylim((0, 3000))

# Now create the line through the data
x = np.arange(40, step=1)
y = np.mean(minutes_model['minutes']) * np.ones(40)
ax.plot(x, y, color='black')

# Show distances to line for each point
for i, a in enumerate(minutes_model['age']):
    ax.plot([a, a], [minutes_model['minutes'][i], np.mean(minutes_model['minutes'])], color='red')
plt.show()
    """,
    language="python",
)

b = linear_fit.params
mean_minutes = float(np.mean(minutes_model["minutes"]))

fig2, ax2 = plt.subplots()
ax2.plot(minutes_model["age"], minutes_model["minutes"], linestyle="none", marker=".", markersize=10, color="blue")
ax2.set_ylabel("Minutes played")
ax2.set_xlabel("Age")
ax2.set_xlim(15, 40)
ax2.set_ylim(0, 3000)
x_range = np.arange(40, step=1)
y_flat = mean_minutes * np.ones(40)
ax2.plot(x_range, y_flat, color="black")
for i, a in enumerate(minutes_model["age"]):
    ax2.plot([a, a], [minutes_model["minutes"].iloc[i], mean_minutes], color="red")
st.pyplot(fig2)
st.caption("This is exactly what the syllabus code above produces.")

term_tooltip(
    "This plot doesn't actually show the fitted line",
    """
    Look closely at the plotting code: it draws `y = np.mean(minutes_model['minutes'])` — a flat horizontal line at the sample mean — not `y = b['Intercept'] + b['age'] * x`, the line the OLS fit above actually estimated (intercept ≈ **-1293**, slope ≈ **+102.5 minutes per year of age**).

    A flat line at the mean is what you'd draw for a **null model** ($R^2 = 0$, no relationship at all), not for the fitted linear model, which reports $R^2 \\approx 0.23$ and a statistically significant positive slope ($p = 0.032$). The red residual lines are consequently measuring distance-to-the-mean, not distance-to-the-regression-line — the two only coincide when the fitted slope happens to be exactly zero.
    """,
)

st.markdown("Here's the corrected version, using the fitted parameters:")
st.code(
    """
x_vals = np.arange(15, 41, step=1)
y_vals = b['Intercept'] + b['age'] * x_vals
ax.plot(x_vals, y_vals, color='black')

for i, a in enumerate(minutes_model['age']):
    y_pred = b['Intercept'] + b['age'] * a
    ax.plot([a, a], [minutes_model['minutes'][i], y_pred], color='red')
    """,
    language="python",
)

fig2b, ax2b = plt.subplots()
ax2b.plot(minutes_model["age"], minutes_model["minutes"], linestyle="none", marker=".", markersize=10, color="blue")
ax2b.set_ylabel("Minutes played")
ax2b.set_xlabel("Age")
ax2b.set_xlim(15, 40)
ax2b.set_ylim(0, 3000)
x_vals = np.arange(15, 41, step=1)
y_vals = b["Intercept"] + b["age"] * x_vals
ax2b.plot(x_vals, y_vals, color="black")
for i, a in enumerate(minutes_model["age"]):
    y_pred = b["Intercept"] + b["age"] * a
    ax2b.plot([a, a], [minutes_model["minutes"].iloc[i], y_pred], color="red")
st.pyplot(fig2b)
st.caption("The true sloped OLS line, with residuals measured to it correctly.")

st.markdown("---")
st.header("5. A model including squared terms")
st.markdown("Now we fit the quadratic model:")
st.latex(r"y = \beta_0 + \beta_1 x + \beta_2 x^2")
st.code(
    """
model_fit = smf.ols(formula='minutes ~ age + age_squared', data=minutes_model).fit()
print(model_fit.summary())
b = model_fit.params

fig, ax = plt.subplots(num=1)
ax.plot(minutes_model['age'], minutes_model['minutes'], linestyle='none', marker='.', markersize=10, color='blue')
plt.xlim((15, 40))
plt.ylim((0, 3000))

x = np.arange(40, step=1)
y = b[0] + b[1] * x + b[2] * x * x
ax.plot(x, y, color='black')
for i, a in enumerate(minutes_model['age']):
    ax.plot([a, a], [minutes_model['minutes'][i], b[0] + b[1] * a + b[2] * a * a], color='red')
plt.show()
    """,
    language="python",
)

quad_fit = smf.ols(formula="minutes ~ age + age_squared", data=minutes_model).fit()
st.text(str(quad_fit.summary()))

bq = quad_fit.params
fig3, ax3 = plt.subplots()
ax3.plot(minutes_model["age"], minutes_model["minutes"], linestyle="none", marker=".", markersize=10, color="blue")
ax3.set_ylabel("Minutes played")
ax3.set_xlabel("Age")
ax3.set_xlim(15, 40)
ax3.set_ylim(0, 3000)
x_range = np.arange(40, step=1)
y_quad = bq["Intercept"] + bq["age"] * x_range + bq["age_squared"] * x_range**2
ax3.plot(x_range, y_quad, color="black")
for i, a in enumerate(minutes_model["age"]):
    y_pred = bq["Intercept"] + bq["age"] * a + bq["age_squared"] * a**2
    ax3.plot([a, a], [minutes_model["minutes"].iloc[i], y_pred], color="red")
st.pyplot(fig3)
st.caption("This plot's code was written correctly from the start — it uses the fitted b, not the mean.")

st.markdown("---")
st.header("The multicollinearity warning")
st.markdown(
    f"""
    Notice the warning at the bottom of the quadratic model's summary above: *"the condition number is large, {quad_fit.condition_number:,.0f}, this might indicate strong multicollinearity."* `age` and `age_squared` are almost perfectly correlated by construction — as age rises, age² rises right along with it — which makes $(\\mathbf{{X}}^T\\mathbf{{X}})^{{-1}}$ numerically unstable to compute. The practical cost: coefficient standard errors inflate and p-values become unreliable. Watch what happens to `age`'s p-value between the straight-line and quadratic fits above — it climbs from a significant **{linear_fit.pvalues['age']:.3f}** to an unreliable **{quad_fit.pvalues['age']:.3f}**, even though `age` didn't stop mattering.
    """
)
st.markdown("**The fix: centre the feature before squaring it.**")
st.code(
    """
age_mean = minutes_model['age'].mean()
minutes_model['age_centered'] = minutes_model['age'] - age_mean
minutes_model['age_centered_sq'] = minutes_model['age_centered'] ** 2

centered_model = smf.ols('minutes ~ age_centered + age_centered_sq', data=minutes_model).fit()
    """,
    language="python",
)

age_mean = minutes_model["age"].mean()
minutes_model["age_centered"] = minutes_model["age"] - age_mean
minutes_model["age_centered_sq"] = minutes_model["age_centered"] ** 2
centered_fit = smf.ols("minutes ~ age_centered + age_centered_sq", data=minutes_model).fit()

col1, col2 = st.columns(2)
with col1:
    st.metric("Condition number (raw age, age²)", f"{quad_fit.condition_number:,.0f}")
with col2:
    st.metric("Condition number (centered)", f"{centered_fit.condition_number:,.1f}")
st.write(
    f"Centering drops the condition number from {quad_fit.condition_number:,.0f} down to "
    f"{centered_fit.condition_number:,.1f} — while the fitted curve, and $R^2$ ({centered_fit.rsquared:.3f} vs "
    f"{quad_fit.rsquared:.3f}), stay exactly the same. Centering only rotates the coordinate system; it doesn't "
    "change what the model predicts."
)

st.markdown("---")
st.header("Solving the challenges")

st.subheader("Refit with all data points")
st.markdown(
    "The syllabus suggests refitting with the full dataset rather than just the first 20 rows. Here's what actually happens with all "
    f"{laliga_df['Age'].notna().sum() if 'Age' in laliga_df else '?'} players in the file:"
)
full_model = pd.DataFrame()
full_model = full_model.assign(minutes=laliga_df["Min"])
full_model = full_model.assign(age=laliga_df["Age"])
full_model = full_model.assign(age_squared=np.power(laliga_df["Age"], 2))
full_model = full_model.dropna()
full_fit = smf.ols(formula="minutes ~ age + age_squared", data=full_model).fit()

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("N (20 vs full)", f"{NUM_OBS} → {len(full_model)}")
with col2:
    st.metric("R² (20 vs full)", f"{quad_fit.rsquared:.3f} → {full_fit.rsquared:.3f}")
with col3:
    st.metric("age p-value (20 vs full)", f"{quad_fit.pvalues['age']:.3f} → {full_fit.pvalues['age']:.1e}")

fig4, ax4 = plt.subplots()
ax4.plot(full_model["age"], full_model["minutes"], linestyle="none", marker=".", markersize=6, color="blue", alpha=0.4)
x_range = np.arange(15, 41, step=1)
bf = full_fit.params
y_full = bf["Intercept"] + bf["age"] * x_range + bf["age_squared"] * x_range**2
ax4.plot(x_range, y_full, color="black", linewidth=2)
ax4.set_xlabel("Age")
ax4.set_ylabel("Minutes played")
ax4.set_xlim(15, 40)
st.pyplot(fig4)
st.markdown(
    """
    The counter-intuitive part: $R^2$ actually *drops* with more data (real match-minutes are noisy — squad rotation, injuries, transfers mid-season — so age alone will never explain most of the variance). But the coefficients become dramatically more statistically reliable: with only 20 players, age's effect could plausibly be noise; with hundreds, the same quadratic shape is overwhelming evidence of a real ageing curve. **$R^2$ and statistical significance answer different questions** — how much of the variance is explained, versus how confident you can be that an effect is real.
    """
)

st.subheader("Adding a cubic term")
st.code(
    """
minutes_model['age_cubed'] = np.power(minutes_model['age'], 3)
cubic_model = smf.ols(formula='minutes ~ age + age_squared + age_cubed', data=minutes_model).fit()
    """,
    language="python",
)
minutes_model["age_cubed"] = minutes_model["age"] ** 3
cubic_fit = smf.ols(formula="minutes ~ age + age_squared + age_cubed", data=minutes_model).fit()

col1, col2 = st.columns(2)
with col1:
    st.metric("R² (quadratic vs cubic, n=20)", f"{quad_fit.rsquared:.3f} → {cubic_fit.rsquared:.3f}")
with col2:
    st.metric("Any term significant at p<0.05?", "No" if (cubic_fit.pvalues[1:] > 0.05).all() else "Yes")

st.markdown(
    """
    $R^2$ ticks up slightly, as adding any extra parameter to a 20-row fit almost always will — but **not one coefficient in the cubic model is statistically significant** (every p-value is above 0.6). This is overfitting in miniature: the extra flexibility is being spent tracing a handful of specific players rather than capturing a real, generalisable pattern. For football ageing curves, the **quadratic model remains the standard baseline** — it matches the physiological reality of a rise, a peak in the mid-to-late twenties, and a decline, without the extra, unjustified wiggle a cubic term adds.
    """
)

st.markdown("---")
col1, col2 = st.columns(2)
with col1:
    if st.button("Back to Statistical Models"):
        st.switch_page("pages/02q_Statistical_Models.py")
with col2:
    if st.button("Next: Case study — Possession"):
        st.switch_page("pages/02s_Case_Study_Possession.py")
