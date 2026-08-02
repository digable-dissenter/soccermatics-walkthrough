import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Working with Wyscout Data")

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

st.title("Working with Wyscout Data")

st.markdown(
    """
    Transitioning from StatsBomb to Wyscout data requires switching mental gears. Unlike the clean, auto-parsed DataFrames provided by `mplsoccer.Sbopen()`, this section forces you to work directly with raw, un-flattened nested JSON files.

    Wyscout is highly compact, highly relational, and handles spatial mechanics very differently from other providers. If you are parsing the 643,150 event records from that 2017/18 Premier League chunk, there are three critical architectural details you need to track.

    ---

    ## 1. The Core Key Mapping (`wyId` vs ID)

    Wyscout uses a unified naming convention for primary keys across all lookup tables. Instead of varying column names, lookups are consistently driven by **`wyId`**:

    ```python
      df_competitions['wyId']  --> Match with df_matches['competitionId']
      df_matches['wyId']       --> Match with df_events['matchId']
      df_players['wyId']       --> Match with df_events['playerId']
    ```

    A common trap in `df_matches` is the nested **`teamsData`** column. It contains a dictionary where the keys are the actual Wyscout `teamId` values, and the values contain sub-dictionaries with line-ups, substitutions, and side designations (home/away). You will often need to use `pd.json_normalize()` to unpack this section efficiently.

    ---

    ## 2. Spatial Translation: The 100x100 Inverted Grid

    The single biggest source of bugs when plotting Wyscout data comes from its coordinate framework.

    *   **The System:** Every pitch, regardless of its real-world dimensions, is mapped onto a normalized **120-yard x 80-yard** coordinate system by StatsBomb, but Wyscout scales everything strictly as a **100 x 100 percentage grid**.
    *   **The Pitch Orientation:** * $x = 0$ is the defending team's goal line, and $x = 100$ is the attacking goal line.
    *   $y = 0$ is the **top touchline (left side of attack)**, and $y = 100$ is the **bottom touchline (right side of attack)**. This means the y-axis is inverted relative to standard Cartesian plotting systems.

    ### How Coordinates Nest in `df_events`

    The `positions` column is stored as a list of dictionaries containing the starting and ending locations:

    ```python
    # Raw format example in the DataFrame
    [{'x': 20, 'y': 80}, {'x': 45, 'y': 60}]
    ```

    *   The first element `[0]` represents the **origin** of the action.
    *   The second element `[1]` represents the **destination** (e.g., pass receipt or shot location).

    When plotting this data via `mplsoccer`, you must explicitly tell the canvas pitch type to expect Wyscout data so it can automatically handle the scaling and axis flipping:

    ```python
    from mplsoccer import Pitch
    # Setting pitch_type handles the 100x100 scale and inverted Y automatically
    pitch = Pitch(pitch_type='wyscout', pitch_colour='#aabb99')
    ```
    """
)

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.invert_yaxis()  # y=0 at the top touchline, matching Wyscout's convention
ax.set_facecolor("#1e2521")
fig.patch.set_alpha(0)

ax.add_patch(plt.Rectangle((0, 0), 100, 100, fill=False, edgecolor="white", linewidth=1.5))
ax.axvline(50, color="white", linewidth=1, alpha=0.5)
ax.add_patch(plt.Rectangle((0, 21.1), 16.5, 57.8, fill=False, edgecolor="white", linewidth=1, alpha=0.5))
ax.add_patch(plt.Rectangle((83.5, 21.1), 16.5, 57.8, fill=False, edgecolor="white", linewidth=1, alpha=0.5))

origin, destination = (20, 80), (45, 60)
ax.annotate(
    "", xy=destination, xytext=origin,
    arrowprops={"arrowstyle": "->", "color": "#00ff88", "linewidth": 2},
)
ax.scatter(*origin, color="white", zorder=5, s=40)
ax.scatter(*destination, color="#00ff88", zorder=5, s=40)
ax.annotate("origin (20, 80)", origin, textcoords="offset points", xytext=(8, 8), color="white", fontsize=9)
ax.annotate("destination (45, 60)", destination, textcoords="offset points", xytext=(8, -14), color="#00ff88", fontsize=9)

ax.text(2, -4, "x = 0\ndefending goal", color="white", fontsize=8, ha="left")
ax.text(98, -4, "x = 100\nattacking goal", color="white", fontsize=8, ha="right")
ax.text(-2, 2, "y = 0 (top touchline)", color="white", fontsize=8, ha="left", va="top", rotation=0)
ax.text(-2, 98, "y = 100 (bottom touchline)", color="white", fontsize=8, ha="left", va="bottom")

ax.set_xticks([])
ax.set_yticks([])
for spine in ax.spines.values():
    spine.set_visible(False)

st.pyplot(fig)
st.caption(
    "The example event from the code above: an action starting at (20, 80), near the defending team's top-side "
    "touchline, ending at (45, 60), further upfield and slightly infield."
)

st.markdown(
    """
    ---

    ## 3. Unpacking the `tags` Column

    Wyscout doesn't use explicit string columns like `outcome_name = 'Incomplete'` or `pass_cross = True`. Instead, it records specific tactical context qualifiers using an array of numerical attribute markers in the **`tags`** column.

    Each dictionary inside the `tags` list contains an `id` that represents a specific qualification rule:

    | Tag ID | Tactical Meaning |
    | --- | --- |
    | **1801** | Accurate / Successful Action (Pass completed, tackle won) |
    | **1802** | Inaccurate / Unsuccessful Action |
    | **401** | Left Foot |
    | **402** | Right Foot |
    | **201** | Opportunity (Lead-up to a major attempt) |

    ### Practical Parsing Snippet

    If you want to filter out completed progressive passes or successful defensive actions, you need an extraction function to unpack those numerical tags on the fly:

    ```python
    import pandas as pd

    # Vectorised check to see if tag 1801 (Accurate) exists inside the tags list
    df_events['is_accurate'] = df_events['tags'].apply(
        lambda tag_list: any(tag.get('id') == 1801 for tag in tag_list) if isinstance(tag_list, list) else False
    )

    # Isolate accurate passes
    accurate_passes = df_events[
        (df_events['eventName'] == 'Pass') &
        (df_events['is_accurate'] == True)
    ]
    ```
    """
)

st.markdown("---")

col1, col2 = st.columns(2)
with col1:
    if st.button("Build a pass completion pipeline"):
        st.info("Coming soon!")
with col2:
    if st.button("Next: The Sign Test Module"):
        st.switch_page("pages/02c_Sign_Test.py")