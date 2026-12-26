import streamlit as st

from utils.glossary import term_tooltip

st.set_page_config(page_title="Statistical models")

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

st.title("Statistical models")

st.markdown(
    """
    [Watch the video](https://youtu.be/YNB87k9p4tA)
    """
)

st.header("Choosing the right model")
st.markdown(
    """
    Over the last decade there's been an incredible transformation in how university statistical modelling is taught. It used to be that students learning, say, logistic regression would first get a thorough grounding in statistical theory, maximum likelihood estimation, hypothesis testing, and so on. That's no longer really the case — practitioners want to open a toolbox like scikit-learn, put in their data, and find a relationship quickly.

    That's a positive development in many ways: more people are learning advanced statistical methods than ever. But it raises a challenge too. This section isn't about going back to the old way — it's about keeping one idea in view whichever toolbox you reach for: **when we build a statistical model, it's to capture our understanding of football.** All modelling should come back to the game. The challenge is translating that understanding into the right statistical model for the question at hand.
    """
)

st.markdown("---")
st.header("Linear regression")
st.markdown(
    """
    Linear regression is the default for finding relationships in data — partly a historical artifact (it was the easiest relationship to calculate before modern computing power), but it endures because it gives simple, explainable results:
    """
)
st.latex(r"Y = \underbrace{\beta_0 + \beta_1X_1 + \beta_2X_2 + \cdots + \beta_pX_k}_{f(X;\beta)} + \epsilon")
st.markdown(
    """
    The output $Y$ is a combination of input variables $X_1, \\dots, X_k$ plus some noise $\\epsilon$. For a single variable — say, how a player's minutes played changes with age — the model is:
    """
)
st.latex(r"\text{Minutes Played} = \beta_0 + \beta_1 \, \text{Age}")
st.markdown(
    """
    Fitted by minimising the sum of squared residuals between the line and the data:
    """
)
st.latex(r"\sum_{i=1}^n (\beta_0 + \beta_1 x_i - y_i)^2")
st.markdown(
    """
    For one variable, this has a closed-form solution:
    """
)
st.latex(r"\hat{\beta_1} = \frac{\sum_{i=1}^n (x_i - \bar{x})(y_i - \bar{y})}{\sum_{i=1}^n (x_i - \bar{x})^2}")
st.markdown(
    """
    where $\\bar{x}$ and $\\bar{y}$ are the input and output means. The fit quality is summarised by $R^2$ — the proportion of variance in $Y$ the model explains:
    """
)
st.latex(r"R^2 = 1 - \frac{\sum_{i=1}^n (\beta_0 + \beta_1 x_i - y_i)^2}{\sum_{i=1}^n (y_i - \bar{y})^2}")
st.markdown(
    """
    In the general case, with a full matrix of features $\\mathbf{X}$, this becomes:
    """
)
st.latex(r"\widehat{\beta} = \underset{\beta}{\text{argmin}} \, \Vert \mathbf{X}\beta - \mathbf{y} \Vert_2^2 = \left(\mathbf{X}^T\mathbf{X}\right)^{-1} \mathbf{X}^T \mathbf{y}")
st.markdown(
    """
    where $\\mathbf{X}^T\\mathbf{X}$ plays the role of the sum-of-squares/covariance among input variables, and $\\mathbf{X}^T\\mathbf{y}$ the covariance between inputs and output.
    """
)

st.subheader("A straight line isn't always the right shape")
st.markdown(
    """
    Fitting age against minutes played with a straight line implies playing time keeps climbing forever as a player ages — obviously wrong. Adding a quadratic term captures the real pattern instead: a rise, a peak, then decline.
    """
)
st.latex(r"\text{Minutes Played} = \beta_0 + \beta_1 \, \text{Age} + \beta_2 \, \text{Age}^2")
st.markdown(
    """
    Fit to a small sample of 20 players, the straight-line version keeps rising past age 35; the quadratic version peaks around the late 20s and declines after, matching what you'd expect. Scaled up to every player in a full league-season database, the same quadratic shape holds: playing time climbs through the early-to-mid twenties, plateaus, and starts declining noticeably after about 30 — worth remembering before signing an apparently-in-form 29-year-old on a long contract.

    This is a small, illustrative example rather than a live one on this page — the source data (FBRef minutes-played by age) isn't part of this course's local datasets. The mechanics are exactly the vectorised least-squares fit above, just with age and age² as the two columns of $\\mathbf{X}$.
    """
)

st.markdown("---")
st.header("Logistic regression: probability of an event")
st.markdown(
    """
    Linear regression predicts a continuous number. For a yes/no outcome — goal or not, successful pass or not, successful dribble or not — you need a model that stays between 0 and 1: **logistic regression**.
    """
)
st.latex(r"p(Y=1 \mid x_1, \dots, x_n) = \frac{1}{1 + \exp(-(\beta_0+\beta_1x_1 + \cdots + \beta_n x_n))}")
st.markdown(
    """
    The most famous football application of this is the **Expected Goals (xG) model** — $Y=1$ means the shot was a goal, $Y=0$ means it wasn't, and the classic first feature is the angle the shot sees of the goal mouth. This course already builds a real version of exactly this model, fitted on 8,451 real shots from the local Wyscout 2017/18 Premier League data, including the geometry diagram, the live fitted coefficients, and an interactive "pick a spot, get the xG" tool.
    """
)
if st.button("Go to Expected Goals (xG)"):
    st.switch_page("pages/02g_Expected_Goals.py")

st.markdown("---")
st.header("Poisson regression: modelling rare counts")
st.markdown(
    """
    When the predicted variable is a count that occurs relatively infrequently — goals scored in a match, for instance — a straight or logistic line isn't the right tool either: nothing stops a linear fit predicting a negative goal count, which is meaningless. **Poisson regression** instead models the *rate* $\\lambda$ of the event, keeping it strictly positive by fitting on the log scale:
    """
)
st.latex(r"\ln(\lambda) = \beta_0 + \beta_1 \, (\text{Passes})")
st.markdown(
    """
    A team that strings together more passes tends to create more chances and score more goals — but the relationship isn't a straight line, it curves upward, consistent with a Poisson rate model rather than ordinary least squares. We'll come back to the Poisson distribution itself in more depth in the "Randomness and prediction" chapter, and to Poisson regression specifically in the statistical modelling section there.
    """
)
term_tooltip(
    "Why not just use linear regression here too?",
    """
    Two problems. First, **goal counts are discrete and non-negative** — a linear model can (and will, at the extremes) predict fractional or negative goals, which don't correspond to anything real. Second, **count data is typically right-skewed** — most matches produce a handful of goals, a few produce a lot, and none produce negative goals — so the constant-variance assumption behind ordinary least squares doesn't hold. Poisson regression's log link keeps predictions positive by construction, and its variance-equals-mean structure (or negative binomial, when that's too rigid) matches the actual shape of count data far better.
    """,
)

st.markdown("---")
st.header("Other machine learning methods")
st.markdown(
    """
    The advantage shared by linear, logistic and Poisson regression is that fitting the model leaves you with an *equation* — something you can read, and use to discuss results with coaches, not just a black box that outputs a number. They also come with built-in ways of quantifying the relationship (p-values, explained variance, and so on).

    Other machine learning methods — gradient-boosted trees (XGBoost), neural networks — typically don't hand you that same direct interpretability. It's possible to extract understanding from them with extra work (feature importance, SHAP values, and similar tools), but the parametric models above have an edge: once you've got the hang of reading them, the *form* of the relationship is right there in the coefficients. We'll come back to more complex, less directly interpretable methods later in this course.
    """
)

st.info("Further reading: for the basics of machine learning, see *Machine Learning – A First Course for Engineers and Scientists* at [smlbook.org](https://smlbook.org/).")

st.markdown("---")
col1, col2 = st.columns(2)
with col1:
    if st.button("Back to Improving Your Visuals"):
        st.switch_page("pages/02n_Improving_Visuals.py")
with col2:
    if st.button("Next: Linear Regression"):
        st.switch_page("pages/02r_Linear_Regression.py")
