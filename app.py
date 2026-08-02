import streamlit as st

st.set_page_config(
    page_title="Soccermatics Course",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = [
    st.Page("pages/00_Home.py", title="Home", icon="🏠"),
    st.Page("pages/00_Getting_Started.py", title="Getting Started", icon="🚀"),
    st.Page("pages/01_Overview.py", title="Overview", icon="🏟️"),
    st.Page("pages/02a_Working_with_StatsBomb_Data.py", title="Working with StatsBomb Data", icon="🛠️"),
    st.Page("pages/02f_Visualising_Football.py", title="Visualising football", icon="🗺️"),
    st.Page("pages/02g_Expected_Goals.py", title="Expected Goals (xG)", icon="🎯"),
    st.Page("pages/02b_Working_with_Wyscout_Data.py", title="Working with Wyscout Data", icon="🔬"),
    st.Page("pages/02c_Sign_Test.py", title="The Sign Test", icon="🧪"),
    st.Page("pages/02d_Installing_Streamlit_Twelve.py", title="Installing Streamlit & Twelve", icon="🖥️"),
    st.Page("pages/02e_T_Tests.py", title="Using t-tests", icon="📐"),
    st.Page("pages/02_Course_Content.py", title="Course content", icon="📚"),
    st.Page("pages/03_Interactive_Tools.py", title="Interactive tools", icon="📊"),
    st.Page("pages/04_Resources.py", title="Resources", icon="📘"),
]

pg = st.navigation(PAGES)
pg.run()
