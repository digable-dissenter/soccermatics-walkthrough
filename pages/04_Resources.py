import streamlit as st

from utils.glossary import term_tooltip

st.title("Resources")

st.subheader("Recommended reading")
st.markdown(
    """
    - This course is built around the ideas in David Sumpter's book, *Soccermatics*.
    - The course pages also build on examples from elite football analytics work and research.
    - If you are interested in the underlying methods, keep exploring event data, xG models and expected threat.
    """
)

st.subheader("Practical support")
st.write(
    "The best way to support the original creator of this course is to buy one of David Sumpter's books, or pick up a Soccermatics T-shirt, mug or water bottle from Beautiful Equations."
)

st.subheader("Tools used in the course")
for item in [
    "Wyscout",
    "StatsBomb",
    "Metrica",
    "Signality",
    "SkillCorner",
    "Python and modern data science libraries",
]:
    st.markdown(f"- {item}")

st.subheader("Featured Tool: `statsbombpy`")
st.markdown(
    """
    While the course primarily uses `mplsoccer` for its integrated plotting and data parsing capabilities, `statsbombpy` is the official Python package from StatsBomb for accessing their data. It's a powerful tool worth knowing.

    #### Installation
    You can install it directly using pip:
    ```bash
    pip install statsbombpy
    ```

    #### Usage for Open Data
    One of the key advantages is that you can access StatsBomb's free open data without needing any API credentials. The library handles finding and parsing the files from the public GitHub repository.

    Here is a quick example of how to get a list of available competitions and then find the matches within a specific competition:

    ```python
    from statsbombpy import sb

    # Get all available competitions
    competitions = sb.competitions()

    # Filter for a specific competition, e.g., the FA Women's Super League 2019/2020
    fa_wsl = competitions[
        (competitions['competition_name'] == "FA Women's Super League") &
        (competitions['season_name'] == "2019/2020")
    ]

    # Get the competition_id and season_id from our filtered DataFrame
    if not fa_wsl.empty:
        comp_id = fa_wsl.iloc['competition_id']
        season_id = fa_wsl.iloc['season_id']

        # Get all matches from that season
        matches = sb.matches(competition_id=comp_id, season_id=season_id)
        
        # print(matches.head())

    ```
    The library also provides functions to get events, lineups, and 360 data frames, similar to `mplsoccer`. It's a robust alternative for building data pipelines.
    """
)

st.info(
    "The goal of the course is not to memorise formulas in isolation, but to understand which mathematical tools best explain the patterns in football."
)

st.markdown("---")

st.subheader("Featured Tool: `xy`")
st.markdown(
    """
    While `mplsoccer` is central to this course, the Python data visualisation landscape is always evolving. A noteworthy modern library is **`xy`**, from the creators of the Reflex web framework. It is designed for extremely high-performance plotting.

    #### Key Features
    *   **GPU-Accelerated Rendering**: It uses a Rust core and your GPU to render massive datasets (millions of points) in milliseconds.
    *   **Intelligent Downsampling**: For large datasets, it automatically renders a density plot, fetching fine-grained detail only when you zoom in. This keeps interactions smooth and responsive.
    *   **Matplotlib Compatibility**: It offers a drop-in `xy.pyplot` module that can often replace `matplotlib.pyplot` with a single line change, making it easy to test its performance on existing code.

    #### Why It Matters
    As football datasets grow larger and more complex (e.g., full-season tracking data), tools like `xy` will become essential for fluid, interactive analysis without long wait times.

    Here's a quick example of its native API:
    ```python
    import xy
    import numpy as np

    x = np.linspace(0, 10, 500_000)
    y = np.sin(x * 5) + np.random.randn(500_000) * 0.1

    chart = xy.line_chart(xy.line(x, y, color="#7c3aed"))
    # chart.show() or display in a notebook
    ```
    It represents the next generation of plotting tools that prioritise performance for the "big data" era of sports analytics.
    """
)

st.markdown("---")

st.subheader("Talk: Could a Mathematician Manage a Premier League Team?")
st.markdown(
    """
    A talk by David Sumpter (Oxford Mathematics) that connects directly to the ideas in this course, from an applied mathematician's perspective on football management.

    [Watch on YouTube](https://youtu.be/AqDxrj8K480)

    Sumpter frames the applied mathematician's approach to football as a three-step process: collect data, formulate models, and fit models to predict the future. Highlights include:

    *   **Geometry and Expected Goals (xG)**: the probability of scoring is shaped by the angle to goal — long-range strikes from players like Bale or Ronaldo only go in about 1 in 30 times, while elite scorers like Messi, Neymar and Mané rack up xG by shooting from high-probability zones close to goal.
    *   **Markov chains and Expected Threat**: Sarah Rudd's work models possession as a Markov chain over pitch zones, giving a mathematical value to progressive passes and explaining the impact of deep-lying playmakers such as Paul Pogba.
    *   **Voronoi diagrams and pitch control**: building on Javier Fernandez's work at Barcelona, physics-based pitch control models use player position and velocity to calculate spatial control of the pitch, grading off-ball runs, pressing shapes and pass risk objectively.
    *   **Cutting through media narratives**: an xG breakdown of Raheem Sterling shows he was converting chances at exactly the rate expected of a world-class forward, despite media criticism of his finishing.
    """
)

with st.container(horizontal=True):
    term_tooltip(
        "Markov chain / Expected Threat",
        """
        A **Markov chain** models a sequence of states (here, pitch zones the ball moves through) where the probability of moving to the next state depends only on the current state, not the history that led to it.

        **Expected Threat (xT)** applies this idea to football: every zone of the pitch is given a value equal to the probability that possession starting there eventually ends in a goal. A pass's xT contribution is the difference in zone value between where it started and where it ended — so a raking ball from midfield into the box can be worth more than a shot itself, even though it doesn't touch the scoresheet.
        """,
    )
    term_tooltip(
        "Voronoi diagram / pitch control",
        """
        A **Voronoi diagram** divides a plane into regions, one per point (e.g. player), where every location in a region is closer to that point than to any other. Applied to a football pitch, it gives each player a "cell" of nearest space — a simple first approximation of who controls which part of the pitch.

        **Pitch control** models go further: instead of pure distance, they factor in player speed, direction and reaction time to estimate the *probability* each team could reach and control the ball at any given point, producing a smooth heatmap rather than sharp Voronoi boundaries.
        """,
    )
