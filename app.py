
import streamlit as st
import json
import random
import pandas as pd
from pathlib import Path
import joblib
from sentence_transformers import SentenceTransformer
import numpy as np

from data_cleaner import preprocess_custom_transcript

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="BERTopic Application",
    page_icon="📊",
    layout="wide"
)

# Configuration for file paths
BASE_DIR = Path(__file__).parent
JSON_PATH = BASE_DIR / "overview_data.json"

# BERTopic model configuration
MODEL_PATH = BASE_DIR / "models" / "bertopic_v31_full_model.joblib"

SEMANTIC_ASSIGNER_PATH = BASE_DIR / "models" / "bertopic_v31_semantic_assigner.npz"

# ==========================================
# LOAD BERTopic MODEL
# ==========================================

@st.cache_resource
def load_bertopic_model():
    return joblib.load(MODEL_PATH)

# Load SentenceTransformer model for embeddings
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Load semantic assigner data
@st.cache_resource
def load_semantic_assigner():

    data = np.load(SEMANTIC_ASSIGNER_PATH)

    topic_ids = data["topic_ids"]
    centroids = data["centroids"]
    threshold = float(data["threshold"].item())

    return topic_ids, centroids, threshold

# ==========================================
# SEMANTIC CENTROID ASSIGNMENT
# ==========================================

def assign_semantic(embeddings, ids, centroids, threshold):

    embeddings = np.asarray(embeddings, dtype=np.float64)

    embeddings = embeddings / np.maximum(
        np.linalg.norm(embeddings, axis=1, keepdims=True),
        1e-12
    )

    scores = embeddings @ centroids.T

    best_idx = scores.argmax(axis=1)

    best_sim = scores[
        np.arange(len(scores)),
        best_idx
    ]

    labels = ids[best_idx].copy()

    labels[best_sim < threshold] = -1

    return labels, best_sim



# ==========================================
# TRANSCRIPT CONFIGURATION
# ==========================================

# Section 1 : Display Each Topic with its Representative Words and Original Transcript

# Transcript Configuration Section 1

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
            "participant_id": "333",
            "file": "333_TRANSCRIPT.csv",
            "start_row": 8
    },
    "Topic 5": {
        "participant_id": "401",
        "file": "401_TRANSCRIPT.csv",
        "start_row": 6
    },
    "Topic 6": {
        "participant_id": "488",
        "file": "488_TRANSCRIPT.csv",
        "start_row": 6
    }
}



# Transcript Configuration Section 2

ALL_TRANSCRIPTS_PATH = TRANSCRIPT_DIR / "all_transcripts_with_phq.csv"

test_transcript_files = [
    "301_TRANSCRIPT.csv",
    "396_TRANSCRIPT.csv",
    "365_TRANSCRIPT.csv",
    "334_TRANSCRIPT.csv",
    "300_TRANSCRIPT.csv",
    "432_TRANSCRIPT.csv",
    "453_TRANSCRIPT.csv"
]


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

st.subheader("Selected Model")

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

                transcript_df = pd.read_csv(transcript_path, sep='\t')  # karena dia di separate pake tab, bukan normal comma

                required_columns = ["speaker", "value"]

                if all(
                    column in transcript_df.columns
                    for column in required_columns
                ):

                    # Convert Excel row to pandas index
                    start_index = sample["start_row"] - 2

                    # Take all rows from start index until the end of the CSV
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
                    f"Transcript file not found : "
                    f"{sample['file']}"
                )

    st.divider()
    


# Section 2 : Transcript Testing Random and BERTopic Inference

# ==========================================
# 7. TRANSCRIPT TESTING
# ==========================================

st.divider()

st.header("Transcript Testing")

st.write(
    "Explore interview transcript samples and examine "
    "its corresponding PHQ Score."
)

# Load all transcript metadata
all_transcripts_df = pd.read_csv(ALL_TRANSCRIPTS_PATH)

# Initialize session state
if "selected_test_file" not in st.session_state:
    st.session_state.selected_test_file = None


# Show Transcript Button
if st.button("Show Transcript"):

    st.session_state.selected_test_file = random.choice(
        test_transcript_files
    )


# Display selected transcript
if st.session_state.selected_test_file is not None:

    selected_file = st.session_state.selected_test_file

    transcript_path = TRANSCRIPT_DIR / selected_file

    # Retrieve participant metadata
    selected_metadata = all_transcripts_df[
        all_transcripts_df["file"] == selected_file
    ].iloc[0]

    # Show Participant ID and its corresponding PHQ Scores
    participant_id = selected_metadata["Participant_ID"]
    phq_score = selected_metadata["PHQ_Score"]

    st.subheader("Interview Transcript")

    st.markdown(f"##### Participant ID: {participant_id}")
    st.markdown(f"##### PHQ Score: {phq_score}")
    st.markdown("<br>", unsafe_allow_html=True)
    

    # Read original transcript to be displayed in a scrollable container
    if transcript_path.exists():

        transcript_df = pd.read_csv(
            transcript_path,
            sep="\t"
        )

        with st.container(height=400):

            for _, row in transcript_df.iterrows():

                speaker = row["speaker"]
                value = row["value"]

                if pd.isna(speaker) or pd.isna(value):
                    continue

                st.markdown(f"**{speaker} :**")
                st.write(str(value))
                

    else:
        st.error(f"Transcript file not found : {selected_file}")
       
    
    # ==========================================
    # SEMANTIC CENTROID INFERENCE
    # ==========================================

    st.divider()

    if st.button("Test Transcript"):

        # Retrieve cleaned transcript
        bertopic_text = selected_metadata["bertopic_text"]

        if pd.isna(bertopic_text) or not str(bertopic_text).strip():

            st.error("Cleaned transcript is empty.")

        else:

            # Load embedding model
            embedding_model = load_embedding_model()

            # Load semantic assigner
            topic_ids, centroids, threshold = load_semantic_assigner()

            # Generate transcript embeddings
            embeddings = embedding_model.encode(
                [bertopic_text],
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False
            )

            embeddings = np.asarray(embeddings, dtype=np.float32)

            # Perform semantic centroid assignment
            predicted_topics, similarities = assign_semantic(
                embeddings,
                topic_ids,
                centroids,
                threshold
            )

            # Get predicted topic ID
            predicted_topic = int(predicted_topics[0])

            st.subheader("BERTopic Inference Result")

            if predicted_topic == -1:

                st.warning("This transcript is classified as an outlier.")

            else:

                st.markdown(f"### Topic {predicted_topic + 1}")

                # Display representative words
                bertopic_model = load_bertopic_model()

                topic_words = bertopic_model.get_topic(
                    predicted_topic
                )

                if topic_words:

                    st.write("**Representative Words:**")

                    words = [
                        word for word, score in topic_words[:10]
                    ]

                    st.write(", ".join(words))

                # Display cosine similarity
                st.write(
                    f"**Cosine Similarity:** {similarities[0]:.4f}"
                )


# Section 3 : Custom Transcript Testing and BERTopic Inference

# ==========================================
# 8. CUSTOM TRANSCRIPT TESTING
# ==========================================

st.divider()

st.header("Custom Transcript Testing")

st.write(
    "Upload your own interview transcript to explore "
    "its predicted topic."
)


# ==========================================
# TRANSCRIPT TEMPLATE POPUP
# ==========================================

@st.dialog("Custom Transcript Template")
def show_transcript_template():

    st.write(
        "Please follow the required transcript format "
        "before uploading your file."
    )

    # Example transcript format
    template_example = pd.DataFrame({
        "speaker": [
            "interviewer",
            "participant",
            "interviewer",
            "participant"
        ],
        "value": [
            "Hello, how are you?",
            "I have been feeling worried lately.",
            "Can you tell me more?",
            "I often feel anxious."
        ],
        "phq_score": pd.Series(
        [12, None, None, None],
        dtype="object"
    )
    })

    st.table(template_example)

    st.markdown("**Required Columns**")

    st.markdown(
        """
        - **speaker**: Required. Must contain either
          `interviewer` or `participant`.
        - **value**: Required. Contains the transcript
          conversation and must not be empty.
        """
    )

    st.markdown("**Optional Column**")

    st.markdown(
        """
        - **phq_score**: Optional. Users may provide their PHQ Score as an integer between 0 and 24. 
        If provided, the column name must be exactly `phq_score`.
        Leave the column out entirely if the PHQ Score is not provided
        """
    )

    st.markdown("**Important Notes**")

    st.markdown(
        """
        - Column headers must use the exact names shown in the example.
        - Required columns: `speaker` and `value`.
        - Optional column: `phq_score`.
        - Speaker names are case-insensitive. For example, `Interviewer`, `INTERVIEWER`, and `interviewer` are accepted.
        - Each row represents one speaker's turn.
        - Keep the conversation in its original order.
        - Accepted file formats: `.xlsx` and `.csv`.
        """
    )

    st.caption(
        "Only participant responses will be used "
        "for topic prediction."
    )


# Template button
if st.button("View Transcript Template", icon="📄"):

    show_transcript_template()


# ==========================================
# CUSTOM TRANSCRIPT UPLOAD
# ==========================================

st.subheader("Upload Your Transcript")

st.write(
    "Select your transcript file format and upload "
    "your own interview transcript."
)

st.info(
    "Please review the transcript template above "
    "before uploading your file."
)
        

# Select file format
st.markdown("**Select File Format**")

if "selected_format" not in st.session_state:
    st.session_state.selected_format = None

col1, col2 = st.columns(2)

with col1:
    st.button(
        "📗 Excel (.xlsx)",
        key="select_excel",
        use_container_width=True,
        type="primary" if st.session_state.selected_format == "xlsx" else "secondary",
        on_click=lambda: st.session_state.update(selected_format="xlsx")
    )

with col2:
    st.button(
        "📄 CSV (.csv)",
        key="select_csv",
        use_container_width=True,
        type="primary" if st.session_state.selected_format == "csv" else "secondary",
        on_click=lambda: st.session_state.update(selected_format="csv")
    )

if st.session_state.selected_format == "xlsx":
    accepted_format = ["xlsx"]
elif st.session_state.selected_format == "csv":
    accepted_format = ["csv"]
else:
    accepted_format = None

if accepted_format:
    uploaded_file = st.file_uploader(
        "Choose Your Transcript File",
        type=accepted_format,
        help="Upload your transcript using the selected file format.",
        key=f"custom_transcript_upload_{st.session_state.selected_format}"
    )
    
    # ==========================================
    # CUSTOM TRANSCRIPT VALIDATION & PREVIEW
    # ==========================================

    custom_transcript_df = None

    if uploaded_file is not None:

        try:
            # Read uploaded file
            if st.session_state.selected_format == "xlsx":
                custom_transcript_df = pd.read_excel(uploaded_file)

            else:
                custom_transcript_df = pd.read_csv(
                    uploaded_file,
                    sep=None,
                    engine="python"
                )

            # Validate column names
            required_columns = ["speaker", "value"]
            optional_columns = ["phq_score"]
            allowed_columns = required_columns + optional_columns

            missing_columns = [
                column for column in required_columns
                if column not in custom_transcript_df.columns
            ]

            extra_columns = [
                column for column in custom_transcript_df.columns
                if column not in allowed_columns
            ]

            if missing_columns:
                st.error(
                    f"Missing required columns: {', '.join(missing_columns)}. "
                    "Please use the exact column names: 'speaker' and 'value'."
                )

            else:

                # Add optional PHQ column if not provided
                if "phq_score" not in custom_transcript_df.columns:
                    custom_transcript_df["phq_score"] = pd.NA

                # Validate speaker values
                custom_transcript_df["speaker"] = (
                    custom_transcript_df["speaker"]
                    .astype("string")
                    .str.strip()
                    .str.lower()
                )

                # Normalize speaker names
                custom_transcript_df["speaker"] = (
                    custom_transcript_df["speaker"]
                    .replace({
                        "ellie": "interviewer"
                    })
                )

                invalid_speakers = (
                    custom_transcript_df["speaker"].isna()
                    | ~custom_transcript_df["speaker"].isin(
                        ["interviewer", "participant"]
                    )
                )
                
                # Remove rows with empty transcript text
                custom_transcript_df = custom_transcript_df.dropna(
                    subset=["value"]
                ).copy()

                custom_transcript_df = custom_transcript_df[
                    custom_transcript_df["value"].astype("string").str.strip().ne("")
                ].copy()

                # Validate transcript text
                invalid_values = custom_transcript_df["value"].isna()


                # Validate PHQ scores
                phq_values = custom_transcript_df["phq_score"].replace(
                    r"^\s*$", pd.NA, regex=True
                )

                numeric_phq = pd.to_numeric(
                    phq_values, errors="coerce"
                )

                invalid_phq = (
                    phq_values.notna()
                    & (
                        numeric_phq.isna()
                        | (numeric_phq % 1 != 0)
                        | (numeric_phq < 0)
                        | (numeric_phq > 24)
                    )
                )

                # Display validation errors
                if invalid_speakers.any():
                    st.error(
                        "Speaker must contain only 'interviewer' "
                        "or 'participant'."
                    )

                elif invalid_values.any():
                    st.error(
                        "Transcript text in the 'value' column "
                        "must not be empty."
                    )

                elif invalid_phq.any():
                    st.error(
                        "PHQ Score must be an integer between 0 and 24."
                    )

                elif not custom_transcript_df["speaker"].eq("participant").any():
                    st.error(
                        "The transcript must contain at least one participant response."
                    )

                else:

                    # Convert transcript values to string
                    custom_transcript_df["value"] = (
                        custom_transcript_df["value"].astype(str)
                    )

                    # Retrieve PHQ Score
                    provided_phq = numeric_phq.dropna()

                    if not provided_phq.empty:
                        phq_score = int(provided_phq.iloc[0])
                    else:
                        phq_score = None

                    st.success("Transcript uploaded successfully!")

                    # Display transcript preview
                    st.subheader("Interview Transcript")

                    if phq_score is not None:
                        st.markdown(f"**PHQ Score: {phq_score}**")
                    else:
                        st.markdown("**PHQ Score: Not provided**")

                    with st.container(height=400):

                        for _, row in custom_transcript_df.iterrows():

                            speaker = row["speaker"]
                            value = row["value"]

                            st.markdown(f"**{speaker.capitalize()}:**")
                            st.write(value)
                            
                            
                    # ==========================================
                    # CUSTOM TRANSCRIPT TOPIC PREDICTION 
                    # ==========================================

                    st.divider()

                    if st.button(
                        "Test Transcript",
                        type="primary",
                        use_container_width=True,
                        key="test_custom_transcript"
                    ):

                        with st.spinner("Processing transcript and predicting topic..."):

                            try:
                                # 1. Preprocess participant transcript
                                raw_text, cleaned_text = preprocess_custom_transcript(
                                    custom_transcript_df
                                )

                                if not cleaned_text.strip():
                                    st.error(
                                        "No valid participant text remains "
                                        "after preprocessing."
                                    )

                                else:

                                    # 2. Load embedding model
                                    embedding_model = load_embedding_model()

                                    # 3. Generate transcript embedding
                                    embeddings = embedding_model.encode(
                                        [cleaned_text],
                                        normalize_embeddings=True,
                                        convert_to_numpy=True
                                    )

                                    # 4. Load semantic assigner
                                    topic_ids, centroids, threshold = (
                                        load_semantic_assigner()
                                    )

                                    # 5. Predict topic
                                    predicted_topics, similarities = assign_semantic(
                                        embeddings,
                                        topic_ids,
                                        centroids,
                                        threshold
                                    )

                                    predicted_topic = int(predicted_topics[0])
                                    similarity = float(similarities[0])

                                    # 6. Display prediction result
                                    st.subheader("Topic Prediction Result")

                                    if predicted_topic == -1:

                                        st.warning(
                                            "No matching topic found. "
                                            "The transcript did not meet "
                                            "the similarity threshold."
                                        )

                                    else:

                                        # Load BERTopic model
                                        bertopic_model = load_bertopic_model()

                                        # Retrieve representative words
                                        topic_words = bertopic_model.get_topic(
                                            predicted_topic
                                        )

                                        st.success("Topic prediction completed!")

                                        col1, col2 = st.columns(2)

                                        with col1:
                                            st.metric(
                                                "Predicted Topic",
                                                f"Topic {predicted_topic + 1}"
                                            )

                                        with col2:
                                            st.metric(
                                                "Cosine Similarity",
                                                f"{similarity:.4f}"
                                            )

                                        st.markdown("**Representative Words**")

                                        if topic_words:
                                            representative_words = [
                                                word for word, score
                                                in topic_words[:10]
                                            ]

                                            st.write(
                                                ", ".join(representative_words)
                                            )

                                        else:
                                            st.info(
                                                "No representative words available."
                                            )

                            except Exception as e:
                                st.error(
                                    f"Unable to process transcript: {e}"
                                )

        except Exception as e:
            st.error(f"Unable to read the uploaded file: {e}")

    
else:
    uploaded_file = None
    st.info("Please select a file format first.")
