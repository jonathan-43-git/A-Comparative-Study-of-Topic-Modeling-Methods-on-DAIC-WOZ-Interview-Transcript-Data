"""Page 2: Section 2 — Test Data Simulator (Option 1: Live Lazy-Loaded Inference)."""

from __future__ import annotations

import random

import streamlit as st

from components.dialogue_view import render_dialogue
from components.prediction_result import render_prediction_result
from components.styles import inject_custom_css, render_model_status_badge
from config.topics import PHQ_NON_INPUT_TOOLTIP, get_phq_severity
from services.data_loader import load_test_samples_bundle
from services.model_loader import is_model_loaded, run_ctm_prediction

inject_custom_css()

st.title("Section 2 — Test Data Simulator")
st.caption(
    "Simulasikan inferensi langsung (live CombinedTM) pada 13 partisipan data uji "
    "(held-out test set DAIC-WOZ) yang mencakup seluruh 13 topik dominan."
)

# Subtle live model status badge (updates cleanly when model loads)
status_placeholder = st.empty()
with status_placeholder.container():
    render_model_status_badge(is_model_loaded())

samples = load_test_samples_bundle()
if not samples:
    st.error("Bundel sampel uji (`data/test_samples_bundle.json`) kosong atau tidak ditemukan.")
    st.stop()

# Initialize persistent session state
if "sec2_sample_idx" not in st.session_state:
    st.session_state["sec2_sample_idx"] = random.randrange(len(samples))
if "sec2_prediction" not in st.session_state:
    st.session_state["sec2_prediction"] = None

# ==========================================
# ACTION BAR
# ==========================================
btn_col1, btn_col2, _ = st.columns([1.4, 1.4, 1.2])

with btn_col1:
    if st.button(
        "Generate Random Test Sample",
        key="sec2_generate_btn",
        use_container_width=True,
    ):
        prev_idx = st.session_state["sec2_sample_idx"]
        candidates = [i for i in range(len(samples)) if i != prev_idx]
        st.session_state["sec2_sample_idx"] = random.choice(candidates) if candidates else 0
        st.session_state["sec2_prediction"] = None

sample = samples[st.session_state["sec2_sample_idx"]]

with btn_col2:
    predict_clicked = st.button(
        "Predict / Cluster Topic",
        key="sec2_predict_btn",
        type="primary",
        use_container_width=True,
    )

# ==========================================
# PARTICIPANT METADATA CARDS
# ==========================================
st.markdown("### Informasi Partisipan Sampel Uji")

severity_label, binary_status = get_phq_severity(sample["phq_score"])
phq_binary_str = "Depressed" if int(sample["phq_binary"]) == 1 else "Non-Depressed"

m1, m2, m3, m4 = st.columns(4)
m1.metric("Participant ID", f"#{sample['participant_id']}")
m2.metric("Gender", sample["gender"])
m3.metric("Num Segments", f"{sample['num_segments']} segmen")
m4.metric(
    "PHQ-8 Score",
    f"{sample['phq_score']} / 24",
    delta=f"{phq_binary_str} • {severity_label.split(' ')[0]}",
    delta_color="off",
    help=PHQ_NON_INPUT_TOOLTIP,
)

# ==========================================
# ORIGINAL INTERVIEW DIALOGUE PREVIEW
# ==========================================
st.markdown("### Pratinjau Dialog Wawancara Asli")
st.caption(
    f"File: `{sample['file']}` • Total giliran bicara: **{sample['total_turns']}** "
    f"(Ellie/Interviewer: {sample['interviewer_turns']}, Participant: {sample['participant_turns']})"
)
render_dialogue(sample["dialogue"], height=390)

with st.expander("Inspeksi Teks Input Model (`ctm_embedding_clean`)", expanded=False):
    clean_text = sample.get("ctm_embedding_clean", "")
    word_count = len(clean_text.split())
    st.caption(
        f"Teks bersih ucapan Participant yang digunakan langsung untuk inferensi "
        f"CombinedTM (`already_cleaned=True`, {word_count} kata):"
    )
    st.text_area(
        "ctm_embedding_clean",
        value=clean_text,
        height=180,
        disabled=True,
        label_visibility="collapsed",
    )

# ==========================================
# LIVE COMBINEDTM INFERENCE
# ==========================================
if predict_clicked:
    clean_text = sample.get("ctm_embedding_clean", "").strip()
    if not clean_text:
        st.error("Teks `ctm_embedding_clean` untuk partisipan ini kosong.")
    else:
        spinner_msg = (
            "Menjalankan inferensi CombinedTM..."
            if is_model_loaded()
            else "Loading CombinedTM & MPNet model (first run only, ~15-30s)..."
        )
        try:
            with st.spinner(spinner_msg):
                prediction = run_ctm_prediction(
                    text=clean_text,
                    already_cleaned=True,
                    n_samples=20,
                    seed=42,
                )
            st.session_state["sec2_prediction"] = prediction
            with status_placeholder.container():
                render_model_status_badge(is_model_loaded())
        except Exception as exc:
            st.error(f"Gagal menjalankan inferensi CombinedTM: {exc}")

if st.session_state["sec2_prediction"] is not None:
    st.divider()
    render_prediction_result(
        st.session_state["sec2_prediction"],
        section_heading=f"Hasil Prediksi CombinedTM — Participant #{sample['participant_id']}",
    )
else:
    st.info(
        "Klik **Predict / Cluster Topic** untuk menjalankan inferensi langsung (live) "
        "menggunakan model CombinedTM pada transkrip partisipan di atas."
    )
