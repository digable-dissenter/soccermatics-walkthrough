import streamlit as st


def term_tooltip(term: str, explanation: str) -> None:
    """Render a small on-demand popover explaining a non-obvious term."""
    with st.popover(f":material/help: {term}", width="content"):
        st.markdown(explanation)
