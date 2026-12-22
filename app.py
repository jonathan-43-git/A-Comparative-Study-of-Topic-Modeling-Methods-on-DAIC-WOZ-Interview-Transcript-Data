
import streamlit as st
import json
import pandas as pd
from pathlib import Path


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="CTM Application",
    page_icon="📊",
    layout="wide"
)

# Configuration for file paths
BASE_DIR = Path(__file__).parent
JSON_PATH = BASE_DIR / "overview_data_CTM.json"

TRANSCRIPT_DIR = BASE_DIR / "data" / "transcripts"


# ==========================================
# 2. TRANSCRIPT CONFIGURATION - SECTION 1
# ==========================================


transcript_samples = {
    "Topic 1": {
        "participant_id": "490",
        "file": "490_TRANSCRIPT.csv",
        "start_row": 6
    },
    "Topic 2": {
        "participant_id": "401",
        "file": "401_TRANSCRIPT.csv",
        "start_row": 6
    },
    "Topic 3": {
        "participant_id": "420",
        "file": "420_TRANSCRIPT.csv",
        "start_row": 7
    },
    "Topic 4": {
        "participant_id": "385",
        "file": "385_TRANSCRIPT.csv",
        "start_row": 6
    },
    "Topic 5": {
        "participant_id": "310",
        "file": "310_TRANSCRIPT.csv",
        "start_row": 10
    },
    "Topic 6": {
        "participant_id": "488",
        "file": "488_TRANSCRIPT.csv",
        "start_row": 6
    },
    "Topic 7": {
        "participant_id": "391",
        "file": "391_TRANSCRIPT.csv",
        "start_row": 6
    },
    "Topic 8": {
        "participant_id": "406",
        "file": "406_TRANSCRIPT.csv",
        "start_row": 7
    },
    "Topic 9": {
        "participant_id": "443",
        "file": "443_TRANSCRIPT.csv",
        "start_row": 6
    },
    "Topic 10": {
        "participant_id": "313",
        "file": "313_TRANSCRIPT.csv",
        "start_row": 9
    },
    "Topic 11": {
        "participant_id": "338",
        "file": "338_TRANSCRIPT.csv",
        "start_row": 8
    },
    "Topic 12": {
        "participant_id": "392",
        "file": "392_TRANSCRIPT.csv",
        "start_row": 6
    },
    "Topic 13": {
        "participant_id": "330",
        "file": "330_TRANSCRIPT.csv",
        "start_row": 10
    }
}



# ==========================================
# 3. LOAD OVERVIEW DATA
# ==========================================

if not JSON_PATH.exists():
    st.error(f"Overview data file not found: {JSON_PATH}")
    st.stop()

with open(JSON_PATH, "r", encoding="utf-8") as file:
    overview = json.load(file)


# ==========================================
# 4. MODEL OVERVIEW
# ==========================================

st.title(overview["title"])

st.write(overview["topic_modeling_description"])


# ==========================================
# 5. SELECTED MODEL
# ==========================================

st.subheader("Selected Model")

st.markdown(f"**{overview['selected_model']['name']}**")

st.write(overview["selected_model"]["description"])

st.markdown("**How CTM Works**")

st.write(overview["selected_model"]["model_explanation"])


# ==========================================
# 6. DATASET OVERVIEW
# ==========================================

st.subheader("About DAIC-WOZ Dataset")

st.write(overview["dataset_description"])

st.markdown("**Usage of Dataset in the Research**")

st.write(overview["dataset_usage"])


# ==========================================
# 7. DISCOVERED TOPICS
# ==========================================

st.subheader("Discovered Topics")

st.write(f"Total Topics: {overview['total_topics']}")

for topic in overview["topics"]:

    st.markdown(f"### {topic['display_name']}")

    # Display representative words
    st.write("**Representative Words :**")

    st.write(", ".join(topic["top_words"]))

    # ======================================
    # ORIGINAL TRANSCRIPT
    # ======================================

    topic_name = topic["display_name"]

    if topic_name in transcript_samples:

        sample = transcript_samples[topic_name]

        transcript_path = TRANSCRIPT_DIR / sample["file"]

        with st.expander(
            "View Example Original Transcript",
            expanded=False
        ):

            st.caption(
                f"Participant ID: {sample['participant_id']}"
            )

            if transcript_path.exists():
                
                transcript_df = pd.read_csv(transcript_path, sep='\t')  # karena dia di separate pake tab, bukan normal comma

                required_columns = ["speaker", "value"]

                if all(
                    column in transcript_df.columns
                    for column in required_columns
                ):

                    # Convert Excel row to pandas index
                    start_index = sample["start_row"] - 2

                    # Take rows from start index until the end
                    selected_transcript = transcript_df.iloc[
                        start_index:
                    ]

                    # Display original conversation in scrollable container
                    with st.container(height=400):

                        for _, row in selected_transcript.iterrows():

                            speaker = row["speaker"]
                            value = row["value"]

                            if pd.isna(value):
                                continue

                            if pd.isna(speaker):
                                continue

                            st.markdown(f"**{speaker} :**")
                            st.write(str(value))

                else:

                    st.error(
                        "Transcript CSV must contain "
                        "'speaker' and 'value' columns."
                    )

            else:
                st.error(
                    f"Transcript file not found: "
                    f"{sample['file']}"
                )

    st.divider()
