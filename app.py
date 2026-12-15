
import streamlit as st
import json
import pandas as pd
from pathlib import Path

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="BERTopic Application",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).parent
JSON_PATH = BASE_DIR / "overview_data.json"

# ==========================================
# TRANSCRIPT CONFIGURATION
# ==========================================

TRANSCRIPT_DIR = BASE_DIR / "data" / "transcripts"

transcript_samples = {
    "Topic 1": {
        "participant_id": "338",
        "file": "338_TRANSCRIPT.csv",
        "start_row": 8
    },
    "Topic 2": {
        "participant_id": "379",
        "file": "379_TRANSCRIPT.csv",
        "start_row": 10
    },
    "Topic 3": {
        "participant_id": "371",
        "file": "371_TRANSCRIPT.csv",
        "start_row": 6
    },
    "Topic 4": {
        "participant_id": "401",
        "file": "401_TRANSCRIPT.csv",
        "start_row": 6
    },
    "Topic 5": {
        "participant_id": "333",
        "file": "333_TRANSCRIPT.csv",
        "start_row": 8
    }
}

# ==========================================
# 2. LOAD OVERVIEW DATA
# ==========================================

with open(JSON_PATH, "r", encoding="utf-8") as file:
    overview = json.load(file)


# ==========================================
# 3. MODEL OVERVIEW
# ==========================================

st.title(overview["title"])

st.write(overview["topic_modeling_description"])


# ==========================================
# 4. SELECTED MODEL
# ==========================================

st.subheader("Model yang Digunakan")

st.markdown(f"**{overview['selected_model']['name']}**")

st.write(overview["selected_model"]["description"])

st.markdown("**How BERTopic Works**")

st.write(overview["selected_model"]["model_explanation"])


# ==========================================
# 5. DATASET OVERVIEW
# ==========================================

st.subheader("About DAIC-WOZ Dataset")

st.write(overview["dataset_description"])

st.markdown("**Usage of Dataset in the Research**")

st.write(overview["dataset_usage"])


# # ==========================================
# # 6. DISCOVERED TOPICS
# # ==========================================

# st.subheader("Discovered Topics")

# st.write(f"Total Topik : {overview['total_topics']}")

# for topic in overview["topics"]:

#     st.markdown(f"#### {topic['display_name']}")

#     st.write("**Representative Words :**")

#     st.write(", ".join(topic["top_words"]))

#     st.divider()
    
# # ==========================================
# # DISCOVERED TOPICS
# # ==========================================

st.subheader("Discovered Topics")

st.write(
    f"Total Topics: {overview['total_topics']}"
)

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
                f"Participant ID : {sample['participant_id']}"
            )

            if transcript_path.exists():

                transcript_df = pd.read_csv(transcript_path, sep='\t')

                required_columns = ["speaker", "value"]

                if all(
                    column in transcript_df.columns
                    for column in required_columns
                ):

                    # Convert Excel row to pandas index
                    start_index = sample["start_row"] - 2

                    # Take all rows from start index
                    # until the end of the CSV
                    selected_transcript = transcript_df.iloc[
                        start_index:
                    ]

                    # Display original conversation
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
                    f"Transcript file not found : "
                    f"{sample['file']}"
                )

    st.divider()
