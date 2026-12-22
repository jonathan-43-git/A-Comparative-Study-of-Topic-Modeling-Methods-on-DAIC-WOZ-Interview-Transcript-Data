"""Main multipage entry point for the CombinedTM DAIC-WOZ Streamlit application.

IMPORTANT: Never import torch, sentence_transformers, or ctm_predictor here.
"""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="CombinedTM — DAIC-WOZ Topic Modeling",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

home_page = st.Page(
    "views/home.py",
    title="Home",
    icon=":material/home:",
    default=True,
)
topic_explorer_page = st.Page(
    "views/topic_explorer.py",
    title="Topic Explorer",
    icon=":material/category:",
)
test_simulator_page = st.Page(
    "views/test_simulator.py",
    title="Test Data Simulator",
    icon=":material/science:",
)
custom_analyzer_page = st.Page(
    "views/custom_analyzer.py",
    title="Custom Transcript Analyzer",
    icon=":material/upload_file:",
)

# Expose page handles so Home quick-navigation buttons can use st.switch_page
st.session_state["_pages"] = {
    "home": home_page,
    "topic_explorer": topic_explorer_page,
    "test_simulator": test_simulator_page,
    "custom_analyzer": custom_analyzer_page,
}

with st.sidebar:
    st.markdown("### CombinedTM (CTMs)")
    st.caption(
        "DAIC-WOZ Clinical Interview Topic Modeling\n\n"
        "MPNet + BoW • K = 13 • min_df = 8"
    )
    st.divider()

navigation = st.navigation(
    {
        "Overview": [home_page],
        "Interactive Sections": [
            topic_explorer_page,
            test_simulator_page,
            custom_analyzer_page,
        ],
    }
)
navigation.run()
