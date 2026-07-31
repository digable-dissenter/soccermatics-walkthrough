import streamlit as st

st.title("Resources")

st.subheader("Recommended reading")
st.markdown(
    """
    - The course is built around the ideas in David Sumpter's book, *Soccermatics*.
    - The course pages also build on examples from elite football analytics work and research.
    - If you are interested in the underlying methods, keep exploring event data, xG models and expected threat.
    """
)

st.subheader("Practical support")
st.write(
    "The best way to support the time devoted to creating this course is to buy one of David's books, or pick up a Soccermatics T-shirt, mug or water bottle from Beautiful Equations."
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
