"""Page 1: Section 1 — Topic Explorer (Direct 13-Topic View, Zero Model Loading)."""

from __future__ import annotations

import streamlit as st

from components.dialogue_view import render_dialogue
from components.styles import (
    inject_custom_css,
    render_label_disclaimer,
    render_word_pills,
)
from config.topics import (
    SECTION_1_TRANSCRIPT_SAMPLES,
    format_topic_label,
    get_topic_words,
)
from services.data_loader import load_section1_transcript

inject_custom_css()

st.title("Topic Explorer")
st.caption(
    "Jelajahi 13 topik utama yang ditemukan dari percakapan wawancara, lengkap dengan "
    "10 kata representatif dan contoh transkrip wawancara aslinya."
)

render_label_disclaimer()

for topic_id in range(1, 14):
    full_label = format_topic_label(topic_id)
    top_words = get_topic_words(topic_id)

    st.markdown(f"### {full_label}")
    st.markdown("**Top 10 Representative Words:**")
    render_word_pills(top_words, large=True)

    sample = SECTION_1_TRANSCRIPT_SAMPLES.get(topic_id)
    if sample is not None:
        with st.expander(
            f"Lihat Contoh Transkrip Original (Participant {sample['participant_id']})",
            expanded=False,
        ):
            st.caption(f"Participant ID: {sample['participant_id']}")
            try:
                turns = load_section1_transcript(
                    filename=str(sample["file"]),
                    start_row=int(sample["start_row"]),
                )
                render_dialogue(turns, height=400)
            except (FileNotFoundError, ValueError) as exc:
                st.error(str(exc))

    st.divider()
