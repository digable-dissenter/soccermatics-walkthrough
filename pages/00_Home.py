import streamlit as st

st.set_page_config(page_title="Soccermatics", layout="wide")

st.markdown(
    """
    <style>
    .block-container {
        padding: 0;
        max-width: 100%;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.iframe("/app/static/index.html", height=2400, width="stretch")
