import streamlit as st

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .kicker {
        letter-spacing: 0.22em;
        text-transform: uppercase;
        color: #2563eb;
        font-weight: 700;
        font-size: 0.72rem;
    }
    .hero-title {
        font-size: clamp(2.5rem, 4vw, 4.4rem);
        line-height: 1.05;
        font-weight: 900;
        margin: 0.4rem 0 1rem;
        color: #0f172a;
    }
    .subtle {
        color: #475569;
        font-size: 1.08rem;
        line-height: 1.7;
    }
    .card {
        background: rgba(255,255,255,0.75);
        border: 1px solid rgba(148,163,184,0.25);
        border-radius: 1rem;
        padding: 1.25rem;
        box-shadow: 0 8px 22px rgba(15, 23, 42, 0.05);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="kicker">Course overview</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-title">Learn football through mathematics, statistics and machine learning.</div>', unsafe_allow_html=True)

st.markdown(
    """
    This course is the most comprehensive education available on how to work with football data.
    We learn how to understand the game using mathematical modelling, statistical reasoning, and modern analytics, based on the original course created by David Sumpter.
    """
)

col1, col2 = st.columns([1.3, 0.9])
with col1:
    st.info("The course is taught by David Sumpter with guest lectures from leading practitioners and researchers working in football analytics.")
with col2:
    st.success("Designed to help students and professionals build the technical skills needed for football data roles.")

st.subheader("Why this course is different")

left, right = st.columns(2)
with left:
    st.markdown(
        """
        <div class="card">
            <p><strong>Creative Modelling</strong></p>
            <p class="subtle">The course is not a standard maths class. We choose the right tools for each football question, from visualisation and probability to geometry, self-propelled particles and machine learning.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with right:
    st.markdown(
        """
        <div class="card">
            <p><strong>Concrete ideas</strong></p>
            <p class="subtle">Abstract ideas become easier to grasp through actual football examples such as goals, shots, passes, and possession chains. Mathematical theory turns into practical understanding.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.subheader("Two ways to study")

student, pro = st.columns(2)
with student:
    st.markdown(
        """
        <div class="card">
            <p><strong>Students</strong></p>
            <p class="subtle">5-credit course at Uppsala University, taught online late August to the end of October. Free for EU citizens and paid for non-EU students.</p>
            <ul class="subtle">
                <li>Tutorials with David Sumpter and a teaching assistant</li>
                <li>Individual hand-ins and group work</li>
                <li>Applications open in March/April each year</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
with pro:
    st.markdown(
        """
        <div class="card">
            <p><strong>Professionals</strong></p>
            <p class="subtle">For football organisations, the course can be taken as part of further education. It is designed for analysts, data scientists and staff who want to work with their own club data.</p>
            <ul class="subtle">
                <li>€1600 per participant</li>
                <li>Discounts for groups from the same organisation</li>
                <li>Run through Twelve Football</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.subheader("Background needed")
st.markdown(
    """
    Students are expected to have studied statistics, linear algebra and calculus at university level. The course is at late-undergraduate or master’s level, and there are starter materials for Python and statistics, although the learning curve can be steep for newcomers.
    """
)
