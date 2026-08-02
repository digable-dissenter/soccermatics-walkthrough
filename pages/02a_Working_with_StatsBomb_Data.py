import streamlit as st

st.set_page_config(page_title="Working with StatsBomb Data")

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

st.title("Working with StatsBomb Data")

st.markdown(
    """
    The `Sbopen` class from `mplsoccer` is a massive quality-of-life upgrade for working with StatsBomb data. If you have ever tried to manually parse and flatten StatsBomb's raw nested JSON files with standard Python `json` and `pandas`, you know it can be a headache of endless list comprehensions and dictionary flattening. `Sbopen` handles all of that heavy lifting under the hood, instantly returning clean, tidy DataFrames.

    Before jumping into your first scripts, it is highly beneficial to look at **how these dataframes interconnect relational database-style** and spot a few specific nuances within the column schemas.

    ---

    ## 1. The Data Hierarchy (How the IDs Link)

    When writing automation scripts or building data analysis pipelines, navigating the data requires traversing a strict top-down tree structure. The tables link together via explicit keys:

    ```
      [Competition Data]  --> Key: (competition_id, season_id)
              │
              ▼
        [Match Data]       --> Key: match_id
              │
              ├───────────────────────────┐
              ▼                           ▼
        [Event Data DataFrames]     [360 Tracking Data]
       (event, related, tactics)     (frame, visible)

    ```

    *   **`competition_id` + `season_id`:** These form a composite primary key. A common trap is using just the competition ID; however, because structural tracking metrics change over time, keeping both ensures you pull the correct match records.
    *   **`match_id`:** This is your master foreign key. It unlocks the lineages, event lists, tactical snapshots, and 360 data frames.

    ---

    ## 2. Deep Dive: Event Data Architecture

    When you execute `df_event, df_related, df_freeze, df_tactics = parser.event(match_id)`, you aren't just getting a single table. You are unpacking four highly distinct, interconnected dimensions:

    ### `df_event` (The Main Timeline)

    This dataframe contains the explicit "on-ball" events (passes, shots, carries, tackles). Notice the variance in non-null counts in your `.info()` readout:

    *   **`x`, `y` vs `end_x`, `end_y`:** Out of 3,289 total events, 3,264 have coordinates (`x`, `y`), representing actions that occurred at a specific point on the pitch. However, only 1,713 have `end_x` and `end_y` values. These correspond strictly to directional events like passes, carries, and shots.
    *   **Conditional Attributes:** Features like `shot_statsbomb_xg` have a non-null count of exactly 19. This means that out of over 3,000 match events, only 19 were actual shots.

    ### `df_related` (The Context Builder)

    This acts as an intersection table linking rows within `df_event` that belong to the same sequence.

    > **Example:** If a midfielder makes a pass while under intensive pressure, `df_related` links the unique UUID of the `Pass` event to the UUID of the `Pressure` event. This is the cornerstone table for building complex sequence analysis, such as evaluating pressing efficiency.

    ### `df_freeze` (Shot Freeze Frames)

    This is an isolated collection of coordinates representing the locations of the goalkeeper and defending players *at the exact millisecond a shot was taken*. If you are building a custom Expected Goals ($xG$) model from scratch, this table is vital for evaluating shot clarity and defensive positioning.

    ### `df_tactics` (Formation Overviews)

    This captures tactical shifts. It records team lineups, base formations (e.g., 4-3-3, 3-4-3), and individual player positioning IDs at the start of the match and whenever a substitution or tactical adjustment occurs.

    ---

    ## 3. The Power of StatsBomb 360 Data

    The `parser.frame(match_id)` method gives you access to StatsBomb’s broadcast-tracking hybrid data. While standard event data only records the player on the ball, 360 data tracking maps all visible players captured in the broadcast frame.

    *   **`df_frame`:** A dense, elongated dataset (note the 45,737 rows for a single match compared to just 3,289 standard events). It maps individual tracking coordinates (`x`, `y`) for all visible teammates and opponents around a specific `id` (the event UUID).
    *   **`df_visible`:** An array containing the coordinates of the *visible polygon hull* captured by the camera. This is crucial because if an analyst notes a lack of passing options, `df_visible` helps verify whether teammates actually failed to show for the ball or if they were simply off-camera at that moment.

    ---

    ## Quick-Start Testing Workflow

    To make exploring this seamless in your IDE, use this quick script to load a game and isolate a clean, working subset of passes for analysis:

    ```python
    from mplsoccer import Sbopen

    # Instantiate the parser
    parser = Sbopen()

    # Load specific match event data (e.g., England vs Sweden WWC 2019)
    df_event, df_related, df_freeze, df_tactics = parser.event(69301)

    # Quick Filter: Isolate completed passes for a single team
    england_passes = df_event.loc[
        (df_event['team_name'] == "England") &
        (df_event['type_name'] == "Pass") &
        (df_event['outcome_name'].isna())  # In StatsBomb, a NaN outcome means success
    ]

    # View your filtered subset
    print(england_passes[['player_name', 'x', 'y', 'end_x', 'end_y']].head())
    ```
    """
)

st.markdown("---")

col1, col2 = st.columns(2)
with col1:
    if st.button("Plot these passes with mplsoccer"):
        st.switch_page("pages/02f_Visualising_Football.py")
with col2:
    if st.button("Next: Explore Wyscout Data Format"):
        st.switch_page("pages/02b_Working_with_Wyscout_Data.py")