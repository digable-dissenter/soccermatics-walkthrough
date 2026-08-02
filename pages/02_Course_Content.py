import streamlit as st

st.title("Course content")

modules = [
    ("1. Event Data", "Visualising football, plotting shots, plotting passes, passing networks, pass heat maps, and attacking play."),
    ("2. Models", "Statistical models, linear regression, expected goals, and the geometry of shooting."),
    ("3. Scouting", "Statistical scouting, radar plots, spreadsheet scouting, and other scouting approaches."),
    ("4. Valuing Actions", "Evaluating actions, Markov chains, expected threat, and context-aware value."),
    ("5. Randomness and Prediction", "Simulating matches, unavoidable randomness, match outcomes, and team KPIs."),
    ("6. Pitch Control", "Controlling space, Voronoi diagrams, defence in attack, and pass probability."),
    ("7. Positioning and Movement", "Valuing off-ball actions, off-ball runs, and xG from player positions."),
    ("8. Physical Data", "Distance-based fitness metrics and modelling the relationship between EPV added and distance covered."),
    ("9. Clustering", "Clustering progressive passes and clustering players."),
    ("10. Making a Web App", "Installing Streamlit, making visualisations, and building community-driven tools."),
]

for title, description in modules:
    with st.container():
        st.markdown(f"### {title}")
        st.write(description)
        st.markdown("---")

st.subheader("Course history")
st.write(
    "The course grew from the Friends of Tracking YouTube channel and was recorded during the Covid-19 lockdown in April and May 2020. It draws on experiences from club analysts and academic researchers working at some of the leading football analytics organisations in the world."
)
