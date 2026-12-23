"""Page 2: Section 2 — Test Data Simulator (Option 1: Live Lazy-Loaded Inference)."""

from __future__ import annotations

import random

import streamlit as st

from components.dialogue_view import render_dialogue
from components.prediction_result import render_prediction_result
from components.styles import (
    inject_custom_css,
    render_inference_loading_box,
    render_model_status_badge,
    scroll_to_bottom,
)
from config.topics import PHQ_NON_INPUT_TOOLTIP, get_phq_severity
from services.data_loader import load_test_samples_bundle
from services.model_loader import is_model_loaded, run_ctm_prediction

inject_custom_css()

st.title("Test Data Simulator")
st.caption(
    "Simulasikan prediksi topik secara langsung pada sampel partisipan acak dari data uji wawancara."
)

# Subtle live model status badge
status_placeholder = st.empty()
render_model_status_badge(is_model_loaded(), target=status_placeholder)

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
        new_pid = samples[st.session_state["sec2_sample_idx"]]["participant_id"]
        st.toast(f"Sampel uji baru dimuat: Participant #{new_pid}", icon=":material/shuffle:")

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
st.markdown("### Informasi Partisipan")

severity_label, _ = get_phq_severity(sample["phq_score"])
phq_binary_str = "Depressed" if int(sample["phq_binary"]) == 1 else "Non-Depressed"

m1, m2 = st.columns(2)
m1.metric("Participant ID", f"#{sample['participant_id']}")
m2.metric(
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
render_dialogue(sample["dialogue"], height=390)

# ==========================================
# LIVE COMBINEDTM INFERENCE
# ==========================================
st.markdown('<div id="ctm-inference-anchor"></div>', unsafe_allow_html=True)
loading_placeholder = st.empty()

if predict_clicked:
    clean_text = sample.get("ctm_embedding_clean", "").strip()
    if not clean_text:
        st.error("Teks partisipan untuk sampel ini kosong.")
    else:
        st.toast("Memulai prediksi topik...", icon=":material/hourglass_top:")
        render_inference_loading_box(
            is_first_load=not is_model_loaded(),
            target=loading_placeholder,
        )
        scroll_to_bottom("ctm-inference-anchor")
        try:
            prediction = run_ctm_prediction(
                text=clean_text,
                already_cleaned=True,
            )
            st.session_state["sec2_prediction"] = prediction
            render_model_status_badge(is_model_loaded(), target=status_placeholder)
            st.toast(
                f"Prediksi topik selesai untuk Participant #{sample['participant_id']}",
                icon=":material/check_circle:",
            )
        except Exception as exc:
            st.error(f"Gagal menjalankan prediksi topik: {exc}")
        finally:
            loading_placeholder.empty()

if st.session_state["sec2_prediction"] is not None:
    st.divider()
    render_prediction_result(
        st.session_state["sec2_prediction"],
        section_heading=f"Hasil Prediksi Topik — Participant #{sample['participant_id']}",
    )
else:
    st.info(
        "Klik **Predict / Cluster Topic** untuk menjalankan prediksi topik pada "
        "transkrip partisipan di atas."
    )
