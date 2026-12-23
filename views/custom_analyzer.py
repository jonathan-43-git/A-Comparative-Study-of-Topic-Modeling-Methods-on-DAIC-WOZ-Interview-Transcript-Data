"""Page 3: Section 3 — Custom Transcript Analyzer (Upload, Parse & Live Inference)."""

from __future__ import annotations

import hashlib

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
from services.model_loader import is_model_loaded, run_ctm_prediction
from services.transcript_parser import (
    build_template_csv_bytes,
    build_template_xlsx_bytes,
    parse_uploaded_transcript,
)

MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB

inject_custom_css()

st.title("Custom Transcript Analyzer")
st.caption(
    "Unggah file transkrip wawancara (.csv atau .xlsx) untuk menganalisis dan "
    "memprediksi topik utama dari ucapan Participant."
)

# Subtle live model status badge
status_placeholder = st.empty()
render_model_status_badge(is_model_loaded(), target=status_placeholder)

# ==========================================
# 1. DOWNLOADABLE TEMPLATES
# ==========================================
with st.container(border=True):
    st.markdown("#### 1. Unduh Template Transkrip")
    st.write(
        "Gunakan template berikut dengan kolom `speaker`, `transcript`, dan `phq-score` (opsional)."
    )
    dl_col1, dl_col2, _ = st.columns([1.2, 1.2, 1.6])
    with dl_col1:
        st.download_button(
            label="Download Template (.csv)",
            data=build_template_csv_bytes(),
            file_name="ctm_transcript_template.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl_col2:
        st.download_button(
            label="Download Template (.xlsx)",
            data=build_template_xlsx_bytes(),
            file_name="ctm_transcript_template.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

# ==========================================
# 2. FILE UPLOAD & PARSING (MAX 20 MB)
# ==========================================
st.markdown("#### 2. Unggah Transkrip Wawancara")
uploaded_file = st.file_uploader(
    "Pilih file transkrip (.csv atau .xlsx, maksimal 20 MB)",
    type=["csv", "xlsx"],
    key="sec3_uploader",
)

if uploaded_file is None:
    st.session_state["sec3_file_sig"] = None
    st.session_state["sec3_prediction"] = None
    st.info(
        "Unggah file `.csv` atau `.xlsx` di atas untuk melihat pratinjau dialog dan "
        "menjalankan prediksi topik."
    )
    st.stop()

file_bytes = uploaded_file.getvalue()
if len(file_bytes) > MAX_UPLOAD_BYTES:
    st.error("Ukuran file melebihi batas maksimum 20 MB. Silakan unggah file yang lebih kecil.")
    st.stop()

file_sig = f"{uploaded_file.name}:{hashlib.md5(file_bytes).hexdigest()}"

if st.session_state.get("sec3_file_sig") != file_sig:
    st.session_state["sec3_file_sig"] = file_sig
    st.session_state["sec3_prediction"] = None

try:
    parsed = parse_uploaded_transcript(file_bytes, uploaded_file.name)
except Exception as exc:
    st.error(f"Gagal membaca file `{uploaded_file.name}`: {exc}")
    st.stop()

# ==========================================
# 3. EXTRACTION STATS & OPTIONAL PHQ-8 CARD
# ==========================================
st.markdown("#### 3. Pratinjau Dialog")

if parsed.phq_score is not None:
    severity_label, _ = get_phq_severity(parsed.phq_score)
    phq_display = (
        f"{int(parsed.phq_score)}"
        if float(parsed.phq_score).is_integer()
        else f"{parsed.phq_score:.1f}"
    )
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Total Ucapan", parsed.total_utterances)
    s2.metric("Ucapan Partisipan", parsed.participant_utterances)
    s3.metric("Jumlah Kata Partisipan", f"{parsed.participant_word_count} kata")
    s4.metric(
        "PHQ-8 Score",
        f"{phq_display} / 24",
        delta=severity_label.split(" ")[0],
        delta_color="off",
        help=PHQ_NON_INPUT_TOOLTIP,
    )
else:
    s1, s2, s3 = st.columns(3)
    s1.metric("Total Ucapan", parsed.total_utterances)
    s2.metric("Ucapan Partisipan", parsed.participant_utterances)
    s3.metric("Jumlah Kata Partisipan", f"{parsed.participant_word_count} kata")

tab_chat, tab_table = st.tabs(["Pratinjau Dialog (Chat)", "Pratinjau Tabel"])
with tab_chat:
    render_dialogue(parsed.dialogue, height=360)
with tab_table:
    st.dataframe(parsed.preview_df, use_container_width=True, hide_index=True, height=360)

# Minimum content validation notice
if parsed.participant_utterances == 0 or parsed.participant_word_count == 0:
    st.error(
        "Tidak ditemukan ucapan dari `Participant` pada file yang diunggah. "
        "Pastikan baris partisipan diberi label `Participant` pada kolom `speaker` "
        "(minimal 15–20 kata bahasa Inggris)."
    )
    st.stop()

if parsed.participant_word_count < 15:
    st.warning(
        f"Ucapan Participant hanya berisi **{parsed.participant_word_count} kata**. "
        "Untuk hasil prediksi topik yang lebih baik, disarankan minimal **15–20 kata "
        "bahasa Inggris** dari Participant."
    )

# ==========================================
# 4. LIVE COMBINEDTM INFERENCE
# ==========================================
predict_btn = st.button(
    "Predict / Cluster Topic",
    key="sec3_predict_btn",
    type="primary",
    use_container_width=False,
)

st.markdown('<div id="ctm-inference-anchor"></div>', unsafe_allow_html=True)
loading_placeholder = st.empty()

if predict_btn:
    st.toast("Memulai prediksi topik...", icon=":material/hourglass_top:")
    render_inference_loading_box(
        is_first_load=not is_model_loaded(),
        target=loading_placeholder,
    )
    scroll_to_bottom("ctm-inference-anchor")
    try:
        prediction = run_ctm_prediction(
            text=parsed.raw_participant_text,
            already_cleaned=False,
        )
        st.session_state["sec3_prediction"] = prediction
        render_model_status_badge(is_model_loaded(), target=status_placeholder)
        st.toast(
            f"Prediksi topik selesai untuk {uploaded_file.name}",
            icon=":material/check_circle:",
        )
    except ValueError as exc:
        st.error(
            f"Teks Participant tidak mencukupi untuk prediksi ({exc}). "
            "Disarankan menyediakan minimal 15–20 kata bahasa Inggris dari Participant."
        )
    except Exception as exc:
        st.error(f"Gagal menjalankan prediksi topik: {exc}")
    finally:
        loading_placeholder.empty()

if st.session_state.get("sec3_prediction") is not None:
    st.divider()
    render_prediction_result(
        st.session_state["sec3_prediction"],
        section_heading=f"Hasil Prediksi Topik — {uploaded_file.name}",
    )
