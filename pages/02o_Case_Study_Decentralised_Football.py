import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Case study: decentralised football")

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

st.title("Case study: decentralised football")

st.markdown(
    """
    A passing network is a **weighted graph**: players are nodes, passes are edges, and the number of passes from player *i* to player *j* is the edge's weight, $w_{ij}$. The strength centrality index used on the Passing Networks page comes from Grund (2012), defined over $P_i = \\sum_j w_{ij}$ (all passes to player *i*) and $P_* = \\max(P_i)$:
    """
)
st.latex(r"C = \frac{\sum_{i=1}^{N} (P_* - P_i)}{(N-1)\sum_{i=1}^{N} P_i}")

st.header("The two boundary cases")
st.markdown(
    """
    It's worth seeing the formula hit its own limits before trusting it on real data.
    """
)

col1, col2 = st.columns(2)
with col1:
    fig_star, ax_star = plt.subplots(figsize=(4, 4))
    center = np.array([0, 0])
    outer = np.array([[np.cos(a), np.sin(a)] for a in np.linspace(0, 2 * np.pi, 5, endpoint=False)])
    for pt in outer:
        ax_star.plot([center[0], pt[0]], [center[1], pt[1]], color="#888", linewidth=2)
    ax_star.scatter(*center, s=500, color="red", zorder=3)
    ax_star.scatter(outer[:, 0], outer[:, 1], s=150, color="#888", zorder=3)
    ax_star.text(center[0], center[1] - 0.28, "P* = 4", ha="center", color="white", fontsize=10, weight="bold")
    for pt in outer:
        ax_star.text(pt[0] * 1.28, pt[1] * 1.28, "0", ha="center", va="center", color="white", fontsize=9)
    ax_star.set_xlim(-1.6, 1.6)
    ax_star.set_ylim(-1.6, 1.6)
    ax_star.axis("off")
    ax_star.set_title("All passes to one player", color="white", fontsize=11)
    fig_star.patch.set_alpha(0)
    st.pyplot(fig_star)
    st.markdown(r"$C = \dfrac{(4-0) \times 4 + (4-4)}{4 \times 4} = \dfrac{16}{16} = 1$")
    st.caption("Maximum centralisation: one player receives everything, everyone else receives nothing.")
with col2:
    fig_even, ax_even = plt.subplots(figsize=(4, 4))
    pts = np.array([[np.cos(a), np.sin(a)] for a in np.linspace(np.pi / 4, 2 * np.pi + np.pi / 4, 4, endpoint=False)])
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            ax_even.plot([pts[i, 0], pts[j, 0]], [pts[i, 1], pts[j, 1]], color="#888", linewidth=2)
    ax_even.scatter(pts[:, 0], pts[:, 1], s=300, color="red", zorder=3)
    for pt in pts:
        ax_even.text(pt[0] * 1.3, pt[1] * 1.3, "P = 2", ha="center", va="center", color="white", fontsize=9)
    ax_even.set_xlim(-1.7, 1.7)
    ax_even.set_ylim(-1.7, 1.7)
    ax_even.axis("off")
    ax_even.set_title("Everyone receives equally", color="white", fontsize=11)
    fig_even.patch.set_alpha(0)
    st.pyplot(fig_even)
    st.markdown(r"$C = \dfrac{\sum (2-2)}{(N-1) \sum P_i} = \dfrac{0}{\cdots} = 0$")
    st.caption("Minimum centralisation: whenever every player receives the same count, the numerator is zero regardless of team size.")

st.header("Manchester United vs. Arsenal and Liverpool, 2016-17")
st.markdown(
    """
    Applying this to real Premier League passing networks, Paul Pogba dominated Manchester United's play that season — the most common pass in their draw with Burnley was Pogba ↔ Ibrahimović (28 times combined), and he was central again in wins over Hull City and a loss to Watford, where he was involved in 98 passing combinations while Martial and his replacement Young combined for only 45. Arsenal and Liverpool, by contrast, both put in highly decentralised, evenly-spread performances against Watford around the same period.

    Across their first 11 matches that season, the average centralisation scores were:
    """
)
stats_df = pd.DataFrame(
    [
        {"Team": "Manchester United", "Avg. centralisation": "14.5%"},
        {"Team": "Arsenal", "Avg. centralisation": "14.6%"},
        {"Team": "Manchester City", "Avg. centralisation": "10.3%"},
        {"Team": "Liverpool", "Avg. centralisation": "10.1%"},
    ]
)
st.dataframe(stats_df, width="stretch", hide_index=True)
st.markdown(
    """
    Grund's earlier study of the 2006-08 Premier League found that teams with **centralised** passing networks — dependent on one or two players — tended to perform *worse* on average than teams with decentralised ones. Our own computed index for England against Sweden on the Passing Networks page, **7%**, sits comfortably in the same healthy range as Liverpool and Manchester City above, well below United's Pogba-reliant 14.5%.

    *Grund, Thomas U. "Network structure and team performance: The case of English Premier League soccer teams." Social Networks 34.4 (2012): 682–690.*
    """
)

st.markdown("---")
col1, col2 = st.columns(2)
with col1:
    if st.button("Back to Passing Networks"):
        st.switch_page("pages/02j_Passing_Networks.py")
with col2:
    if st.button("Next: Pass Heat Maps"):
        st.switch_page("pages/02k_Pass_Heat_Maps.py")
