import streamlit as st

st.set_page_config(
    page_title="Soccermatics Course",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = {
    "": [
        st.Page("pages/00_Home.py", title="Home", icon="🏠"),
    ],
    "Getting started": [
        st.Page("pages/00_Getting_Started.py", title="Getting Started", icon="🚀"),
        st.Page("pages/02a_Working_with_StatsBomb_Data.py", title="Using Statsbomb", icon="🛠️"),
        st.Page("pages/02b_Working_with_Wyscout_Data.py", title="Using Wyscout", icon="🔬"),
        st.Page("pages/02c_Sign_Test.py", title="Sign test", icon="🧪"),
        st.Page("pages/02e_T_Tests.py", title="Using t-tests", icon="📐"),
    ],
    "1. Event Data": [
        st.Page("pages/02f_Visualising_Football.py", title="Visualising football", icon="🗺️"),
        st.Page("pages/02h_Plotting_Shots.py", title="Plotting shots", icon="🎯"),
        st.Page("pages/02i_Plotting_Passes.py", title="Plotting passes", icon="➡️"),
        st.Page("pages/02j_Passing_Networks.py", title="Passing networks", icon="🕸️"),
        st.Page(
            "pages/02o_Case_Study_Decentralised_Football.py",
            title="Case study: decentralised football",
            icon="📊",
        ),
        st.Page("pages/02k_Pass_Heat_Maps.py", title="Pass heat maps", icon="🔥"),
        st.Page("pages/02l_Danger_Passes.py", title="Danger passes", icon="⚠️"),
        st.Page("pages/02p_Case_Study_Attacking_Play.py", title="Case study: attacking play", icon="⚔️"),
        st.Page("pages/02m_Counter_Pressing.py", title="Case study: 5-second rule", icon="⏱️"),
        st.Page("pages/02n_Improving_Visuals.py", title="Improving your visuals", icon="🎨"),
    ],
    "2. Models": [
        st.Page("pages/02q_Statistical_Models.py", title="Statistical models", icon="📉"),
        st.Page("pages/02r_Linear_Regression.py", title="Linear regression", icon="📏"),
        st.Page("pages/02s_Case_Study_Possession.py", title="Case study: possession", icon="⚽"),
        st.Page("pages/02g_Expected_Goals.py", title="Expected Goals (xG)", icon="📈"),
        st.Page("pages/02u_Fitting_the_xG_Model.py", title="Fitting the xG model", icon="🧮"),
        st.Page("pages/02v_Case_Study_Geometry_of_Shooting.py", title="Case study: geometry of shooting", icon="📐"),
        st.Page("pages/02t_Case_Study_Interpreting_xG.py", title="Case study: interpreting xG", icon="🎯"),
    ],
    "3. Scouting": [
        st.Page("pages/03a_Statistical_Scouting.py", title="Statistical scouting", icon="🔍"),
        st.Page("pages/03b_Radar_Plots.py", title="Radar plots", icon="🕸️"),
        st.Page("pages/03c_Case_Study_Spreadsheet_Scouting.py", title="Case study: spreadsheet scouting", icon="📋"),
        st.Page("pages/03d_Other_Approaches_to_Scouting.py", title="Other approaches to scouting", icon="📈"),
    ],
    "4. Evaluating Actions": [
        st.Page("pages/04a_Expected_Threat.py", title="Expected Threat (xT)", icon="🧭"),
        st.Page("pages/04c_Markov_Chains_Three_Ways.py", title="Markov chains: three ways to solve xT", icon="🎲"),
        st.Page("pages/04b_Position_Based_xT.py", title="Building a position-based xT model", icon="🗺️"),
        st.Page("pages/04d_Action_Based_xT.py", title="Expected Threat - Action-Based", icon="🔀"),
    ],
    "10. Making a Web App": [
        st.Page("pages/02d_Installing_Streamlit_Twelve.py", title="Installing Streamlit & Twelve", icon="🖥️"),
    ],
    "Miscellaneous": [
        st.Page("pages/01_Overview.py", title="Overview", icon="🏟️"),
        st.Page("pages/02_Course_Content.py", title="Course content", icon="📚"),
        st.Page("pages/03_Interactive_Tools.py", title="Interactive tools", icon="📊"),
        st.Page("pages/04_Resources.py", title="Resources", icon="📘"),
    ],
}

pg = st.navigation(PAGES)
pg.run()
