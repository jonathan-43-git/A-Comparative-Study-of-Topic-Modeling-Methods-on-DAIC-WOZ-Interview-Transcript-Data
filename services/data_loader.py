"""Cached lightweight data loaders for CSV and JSON assets.

IMPORTANT: Never import torch, sentence_transformers, or ctm_predictor here.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
DEPLOY_DIR = BASE_DIR / "ctm_final_deployment"
DATA_DIR = BASE_DIR / "data"
TRANSCRIPTS_DIR = DATA_DIR / "transcripts"
OVERVIEW_JSON_PATH = BASE_DIR / "overview_data_CTM.json"
TEST_BUNDLE_PATH = DATA_DIR / "test_samples_bundle.json"


@st.cache_data(show_spinner=False)
def load_overview_data() -> dict:
    if not OVERVIEW_JSON_PATH.exists():
        raise FileNotFoundError(f"Overview file not found: {OVERVIEW_JSON_PATH}")
    with open(OVERVIEW_JSON_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_topics_summary() -> pd.DataFrame:
    path = DEPLOY_DIR / "topics_summary.csv"
    if not path.exists():
        raise FileNotFoundError(f"Topics summary file not found: {path}")
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_representative_documents() -> pd.DataFrame:
    path = DEPLOY_DIR / "representative_documents_per_topic.csv"
    if not path.exists():
        path = TRANSCRIPTS_DIR / "representative_documents_per_topic.csv"
    if not path.exists():
        raise FileNotFoundError("representative_documents_per_topic.csv not found.")
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_test_documents() -> pd.DataFrame:
    path = DEPLOY_DIR / "test_documents_with_topics.csv"
    if not path.exists():
        raise FileNotFoundError(f"Test documents CSV not found: {path}")
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_test_samples_bundle() -> list[dict]:
    """Load the 13 curated test dialogues joined with test_documents_with_topics.csv."""
    if not TEST_BUNDLE_PATH.exists():
        raise FileNotFoundError(f"Test samples bundle not found: {TEST_BUNDLE_PATH}")

    with open(TEST_BUNDLE_PATH, "r", encoding="utf-8") as f:
        bundle = json.load(f)

    meta_df = load_test_documents()
    meta_by_pid = {
        int(row["Participant_ID"]): row.to_dict() for _, row in meta_df.iterrows()
    }

    joined: list[dict] = []
    for sample in bundle.get("samples", []):
        pid = int(sample["participant_id"])
        meta = meta_by_pid.get(pid, {})
        joined.append(
            {
                "participant_id": pid,
                "file": sample["file"],
                "gender": str(meta.get("Gender", sample.get("gender", "Unknown"))),
                "phq_score": int(meta.get("PHQ_Score", sample.get("phq_score", 0))),
                "phq_binary": int(meta.get("PHQ_Binary", sample.get("phq_binary", 0))),
                "num_segments": int(meta.get("Num_Segments", sample.get("num_segments", 0))),
                "dominant_topic_ref": int(
                    meta.get("Dominant_Topic", sample.get("dominant_topic_ref", 1))
                ),
                "ctm_embedding_clean": str(meta.get("ctm_embedding_clean", "")),
                "total_turns": int(sample.get("total_turns", len(sample.get("dialogue", [])))),
                "participant_turns": int(sample.get("participant_turns", 0)),
                "interviewer_turns": int(sample.get("interviewer_turns", 0)),
                "dialogue": sample.get("dialogue", []),
            }
        )
    return joined


@st.cache_data(show_spinner=False)
def load_section1_transcript(filename: str, start_row: int = 2) -> list[dict[str, str]]:
    """Load and parse a Section 1 tab-separated transcript starting at Excel row `start_row`."""
    transcript_path = TRANSCRIPTS_DIR / filename
    if not transcript_path.exists():
        raise FileNotFoundError(f"Transcript file not found: {filename}")

    df = pd.read_csv(transcript_path, sep="\t")
    if "speaker" not in df.columns or "value" not in df.columns:
        raise ValueError("Transcript CSV must contain 'speaker' and 'value' columns.")

    start_index = max(0, int(start_row) - 2)
    selected = df.iloc[start_index:]

    turns: list[dict[str, str]] = []
    for _, row in selected.iterrows():
        speaker = row["speaker"]
        value = row["value"]
        if pd.isna(speaker) or pd.isna(value):
            continue
        speaker_str = str(speaker).strip()
        value_str = str(value).strip()
        if speaker_str and value_str:
            turns.append({"speaker": speaker_str, "value": value_str})
    return turns
