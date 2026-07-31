import streamlit as st

st.set_page_config(page_title="Getting Started")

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

st.title("Getting Started")

st.markdown(
    """
    This is the foundational phase of the course. It covers the transition from traditional, linear coding to the highly interactive, iterative workflow required for data science.

    Below is a breakdown of the core instructions from David Sumpter's setup video, mapped directly to how you will interact with your environment.

    ### 1. The Interactive Environment (The 3-Window Workflow)

    The video highlights the **Spyder IDE** (included in the Anaconda distribution) as a prime example of a data science workspace. It emphasizes that data science is not about writing a massive script and compiling it all at once; it is an iterative back-and-forth process.

    The environment is built around three core panes:

    *   **The Editor (Top Left):** Where you write, save, and maintain your script files (e.g., `hello_world.py`).
    *   **The Console/Terminal (Bottom Right):** Where individual commands execute in real-time. You will constantly use a "copy-and-paste" or "highlight-and-run" approach (`F9` or the *Run Current Cell* button) to test small blocks of code here before committing them to your main script.
    *   **The Variable Explorer (Top Right):** This is the most critical window for analyzing football data. It allows you to inspect loaded DataFrames, checking structures, data types, and specific event features (like coordinates or timestamps) on the fly.

    ### 2. Package & Environment Management

    Football event data relies heavily on coordinate mapping and geometry. To get your environment ready for plotting shot charts or pass maps, you need to extend your base Anaconda installation.

    *   **Standard Plotting:** The bedrock library for data visualization here is `matplotlib`.
    *   **The Football Pitch Overlay:** While the video originally references the legacy `FC Python` approach of manually drawing pitches using shapes, the modern syllabus explicitly shifts to **`mplsoccer`**.
    *   **Installation Tip:** If your environment throws a `ModuleNotFoundError`, navigate to your terminal/prompt and install the library. While the video notes using `conda install`, `pip` is often preferred for open-source community libraries like `mplsoccer`:
        ```bash
        pip install mplsoccer
        ```

    ### 3. Approaching the Open-Source Data
    The foundational modules of the course depend on open-source event data from two distinct providers. Understanding how they map data structurally is key:

    *   **StatsBomb (via GitHub):** Known for its rich contextual detail. It treats coordinates on a fixed scale of **120 yards (length) by 80 yards (width)**. The data includes complex nested JSON structures for attributes like location `[x, y]` and specific event qualifiers.
    *   **Wyscout (via Figshare):** Sourced from a peer-reviewed scientific paper dataset covering five complete seasons of top-flight European football. Wyscout maps coordinates on a **normalized 0-100 percentage scale** for both axes. You must scale or transform these coordinate formats when transitioning between data types or plotting them on a standard canvas.

    > **The "Copy-Modify-Learn" Methodology:** The video strongly advocates for learning through targeted modification. Instead of staring at a blank script trying to figure out how to structure a pitch canvas, copy a baseline script from `mplsoccer` or an example repository, get it to execute successfully, and then make small, intentional changes—such as tweaking line colors, resizing the penalty boxes, or plotting a single custom coordinate point.
    """
)

if st.button("Ready to look at how to load and parse the StatsBomb open event data in Python?"):
    st.switch_page("pages/02a_Working_with_StatsBomb_Data.py")