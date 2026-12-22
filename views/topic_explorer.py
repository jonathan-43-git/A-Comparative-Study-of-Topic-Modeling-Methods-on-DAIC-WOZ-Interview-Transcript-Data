"""Page 1: Section 1 — Topic Explorer (Static Exploration, Zero Model Loading)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.dialogue_view import render_dialogue
from components.styles import (
    inject_custom_css,
    render_label_disclaimer,
    render_word_pills,
)
from config.topics import (
    PHQ_NON_INPUT_TOOLTIP,
    SECTION_1_TRANSCRIPT_SAMPLES,
    TOPICS_REGISTRY,
    format_topic_label,
    get_phq_severity,
    get_topic_words,
)
from services.data_loader import (
    load_representative_documents,
    load_section1_transcript,
    load_topics_summary,
)

inject_custom_css()

st.title("Section 1 — Topic Explorer")
st.caption(
    "Eksplorasi 13 topik yang ditemukan oleh model CombinedTM (MPNet + BoW, K = 13) "
    "pada data transkrip wawancara DAIC-WOZ. Halaman ini memuat data statis ringan tanpa "
    "menginisialisasi model neural."
)

topics_summary_df = load_topics_summary()
rep_docs_df = load_representative_documents()
summary_by_id = {
    int(row["Topic_ID"]): row for _, row in topics_summary_df.iterrows()
}

# ==========================================
# VIEW CONTROLS
# ==========================================
ctrl_col1, ctrl_col2 = st.columns([1.1, 2.2])

with ctrl_col1:
    view_mode = st.radio(
        "Mode Tampilan",
        options=["Fokus 1 Topik", "Lihat Semua 13 Topik"],
        horizontal=True,
    )

selected_topic_ids: list[int]
if view_mode == "Fokus 1 Topik":
    with ctrl_col2:
        chosen_tid = st.selectbox(
            "Pilih Topik untuk Dieksplorasi",
            options=list(range(1, 14)),
            format_func=format_topic_label,
        )
    selected_topic_ids = [int(chosen_tid)]
else:
    with ctrl_col2:
        st.info(
            f"Menampilkan seluruh **{len(TOPICS_REGISTRY)} topik** beserta kata representatif, "
            "dokumen representatif, dan contoh transkrip wawancara asli."
        )
    selected_topic_ids = list(range(1, 14))


def _render_topic_section(topic_id: int, expanded_default: bool = False) -> None:
    """Render a complete Topic Explorer block for a single topic."""
    full_label = format_topic_label(topic_id)
    top_words = get_topic_words(topic_id)
    row = summary_by_id.get(topic_id)

    st.markdown(f"### {full_label}")
    render_label_disclaimer()

    if row is not None:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Topic Coherence (Cv)", f"{float(row['Cv_Topic']):.4f}")
        m2.metric("Segmen Dominan (Train+Val)", f"{int(row['Dom_Seg_TrainVal_1449'])} / 1,449")
        m3.metric("Partisipan Dominan (Train+Val)", f"{int(row['Dom_Part_TrainVal_142'])} / 142")
        m4.metric("Partisipan Dominan (Test)", f"{int(row['Dom_Part_Test_47'])} / 47")

    st.markdown("**Top 10 Representative Words:**")
    render_word_pills(top_words)

    # 1. Representative Documents (from representative_documents_per_topic.csv)
    topic_reps = rep_docs_df[rep_docs_df["Topic_ID"] == topic_id].sort_values("Rank")
    with st.expander(
        f"Dokumen Representatif ({len(topic_reps)} Partisipan Teratas)",
        expanded=expanded_default,
    ):
        if topic_reps.empty:
            st.info("Tidak ada dokumen representatif untuk topik ini.")
        else:
            for _, doc_row in topic_reps.iterrows():
                rank = int(doc_row["Rank"])
                pid = int(doc_row["Participant_ID"])
                split_name = str(doc_row["split"])
                topic_prob = float(doc_row["Topic_Probability"])
                seg_score = float(doc_row["Best_Segment_Score"])
                gender = str(doc_row["Gender"])
                phq_score = int(doc_row["PHQ_Score"])
                severity, _ = get_phq_severity(phq_score)
                excerpt = str(doc_row["Best_Segment_Excerpt"])

                with st.container(border=True):
                    h1, h2, h3, h4 = st.columns([1.4, 1.1, 1.1, 1.2])
                    h1.markdown(f"**#{rank} — Participant {pid}** (`{split_name}`, {gender})")
                    h2.metric("Topic Prob.", f"{topic_prob * 100:.1f}%")
                    h3.metric("Best Segment", f"{seg_score * 100:.1f}%")
                    h4.metric(
                        "PHQ-8 (Ref.)",
                        f"{phq_score} ({severity.split(' ')[0]})",
                        help=PHQ_NON_INPUT_TOOLTIP,
                    )
                    st.caption("Kutipan Segmen Paling Representatif (Teks Bersih Partisipan):")
                    st.write(excerpt)

    # 2. Original Example Transcript (preserved from existing GitHub Section 1)
    sample = SECTION_1_TRANSCRIPT_SAMPLES.get(topic_id)
    if sample is not None:
        with st.expander(
            f"View Example Original Transcript (Participant {sample['participant_id']})",
            expanded=False,
        ):
            st.caption(
                f"Participant ID: {sample['participant_id']} | File: `{sample['file']}`"
            )
            try:
                turns = load_section1_transcript(
                    filename=str(sample["file"]),
                    start_row=int(sample["start_row"]),
                )
                render_dialogue(turns, height=400)
            except (FileNotFoundError, ValueError) as exc:
                st.error(str(exc))

    st.divider()


for idx, tid in enumerate(selected_topic_ids):
    _render_topic_section(tid, expanded_default=(len(selected_topic_ids) == 1))

# Compact summary table across all 13 topics
with st.expander("Tabel Ringkasan Seluruh 13 Topik (topics_summary.csv)", expanded=False):
    display_df = topics_summary_df.copy()
    display_df["Interpretative_Label*"] = display_df["Topic_ID"].apply(format_topic_label)
    cols = [
        "Topic_ID",
        "Interpretative_Label*",
        "Cv_Topic",
        "Dom_Seg_TrainVal_1449",
        "Dom_Part_TrainVal_142",
        "Dom_Part_Test_47",
        "Top_10_Words",
    ]
    available_cols = [c for c in cols if c in display_df.columns]
    st.dataframe(display_df[available_cols], use_container_width=True, hide_index=True)
    render_label_disclaimer()
