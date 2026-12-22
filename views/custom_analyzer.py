"""Page 3: Section 3 — Custom Transcript Analyzer (Upload, Parse & Live Inference)."""

from __future__ import annotations

import hashlib

import streamlit as st

from components.dialogue_view import render_dialogue
from components.prediction_result import render_prediction_result
from components.styles import inject_custom_css, render_model_status_badge
from config.topics import PHQ_NON_INPUT_TOOLTIP, get_phq_severity
from services.model_loader import is_model_loaded, run_ctm_prediction
from services.transcript_parser import (
    build_template_csv_bytes,
    build_template_xlsx_bytes,
    parse_uploaded_transcript,
)

inject_custom_css()

st.title("Section 3 — Custom Transcript Analyzer")
st.caption(
    "Unggah file transkrip wawancara (.csv atau .xlsx) untuk mengekstrak ucapan "
    "Participant secara otomatis dan menjalankan inferensi topik langsung menggunakan CombinedTM."
)

# Subtle live model status badge
status_placeholder = st.empty()
with status_placeholder.container():
    render_model_status_badge(is_model_loaded())

# ==========================================
# 1. DOWNLOADABLE TEMPLATES
# ==========================================
with st.container(border=True):
    st.markdown("#### 1. Unduh Template Transkrip Siap Pakai")
    st.write(
        "Gunakan template berikut sebagai panduan format. Kolom yang didukung bersifat "
        "*case-insensitive*: **Speaker** (`person`, `user`, `speaker`, `role`), "
        "**Transcript** (`transcript`, `value`, `text`, `utterance`), dan opsional "
        "**PHQ-8** (`phq`, `phq_score`, `phq8`)."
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
# 2. FILE UPLOAD & PARSING
# ==========================================
st.markdown("#### 2. Unggah Transkrip Wawancara")
uploaded_file = st.file_uploader(
    "Pilih file transkrip (.csv dengan delimiter koma/tab/titik koma, atau .xlsx)",
    type=["csv", "xlsx"],
    key="sec3_uploader",
)

if uploaded_file is None:
    st.session_state["sec3_file_sig"] = None
    st.session_state["sec3_prediction"] = None
    st.info(
        "Unggah file `.csv` atau `.xlsx` di atas (atau unduh dan unggah kembali file template) "
        "untuk melihat pratinjau dialog dan memprediksi distribusi 13 topik CombinedTM."
    )
    st.stop()

file_bytes = uploaded_file.getvalue()
file_sig = f"{uploaded_file.name}:{hashlib.md5(file_bytes).hexdigest()}"

if st.session_state.get("sec3_file_sig") != file_sig:
    st.session_state["sec3_file_sig"] = file_sig
    st.session_state["sec3_prediction"] = None

try:
    parsed = parse_uploaded_transcript(file_bytes, uploaded_file.name)
except Exception as exc:
    st.error(f"Gagal membaca atau mem-parsing file `{uploaded_file.name}`: {exc}")
    st.stop()

# ==========================================
# 3. EXTRACTION STATS & OPTIONAL PHQ-8 CARD
# ==========================================
st.markdown("#### 3. Ringkasan Ekstraksi & Pratinjau Dialog")

if parsed.phq_score is not None:
    severity_label, binary_status = get_phq_severity(parsed.phq_score)
    phq_display = (
        f"{int(parsed.phq_score)}"
        if float(parsed.phq_score).is_integer()
        else f"{parsed.phq_score:.1f}"
    )
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Total Utterances", parsed.total_utterances)
    s2.metric("Participant Utterances", parsed.participant_utterances)
    s3.metric("Participant Word Count", f"{parsed.participant_word_count} kata")
    s4.metric(
        "PHQ-8 Score",
        f"{phq_display} / 24",
        delta=severity_label.split(" ")[0],
        delta_color="off",
        help=PHQ_NON_INPUT_TOOLTIP,
    )
else:
    s1, s2, s3 = st.columns(3)
    s1.metric("Total Utterances", parsed.total_utterances)
    s2.metric("Participant Utterances", parsed.participant_utterances)
    s3.metric("Participant Word Count", f"{parsed.participant_word_count} kata")

st.caption(
    f"Kolom terdeteksi — Speaker: `{parsed.speaker_column}`, "
    f"Transcript: `{parsed.transcript_column}`"
    + (f", PHQ: `{parsed.phq_column}`" if parsed.phq_column else "")
)

tab_chat, tab_table = st.tabs(["Pratinjau Dialog (Chat)", "Pratinjau Tabel"])
with tab_chat:
    render_dialogue(parsed.dialogue, height=360)
with tab_table:
    st.dataframe(parsed.preview_df, use_container_width=True, hide_index=True, height=360)

with st.expander("Lihat Teks Gabungan Ucapan Participant (Input ke CombinedTM)", expanded=False):
    st.caption(
        "Hanya ucapan dengan speaker `Participant` yang diekstrak dan diteruskan langsung ke "
        "`CTMDeploymentPredictor.predict_text(..., already_cleaned=False)`."
    )
    st.text_area(
        "raw_participant_text",
        value=parsed.raw_participant_text,
        height=150,
        disabled=True,
        label_visibility="collapsed",
    )

# Minimum content validation notice
if parsed.participant_utterances == 0 or parsed.participant_word_count == 0:
    st.error(
        "Tidak ditemukan ucapan dari `Participant` pada file yang diunggah. "
        "Pastikan baris partisipan diberi label `Participant` pada kolom pembicara "
        "(minimal 15–20 kata bahasa Inggris)."
    )
    st.stop()

if parsed.participant_word_count < 15:
    st.warning(
        f"Ucapan Participant hanya berisi **{parsed.participant_word_count} kata**. "
        "Untuk hasil pengelompokan topik yang bermakna, disarankan minimal **15–20 kata "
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

if predict_btn:
    spinner_msg = (
        "Menjalankan inferensi CombinedTM..."
        if is_model_loaded()
        else "Loading CombinedTM & MPNet model (first run only, ~15-30s)..."
    )
    try:
        with st.spinner(spinner_msg):
            prediction = run_ctm_prediction(
                text=parsed.raw_participant_text,
                already_cleaned=False,
                n_samples=20,
                seed=42,
            )
        st.session_state["sec3_prediction"] = prediction
        with status_placeholder.container():
            render_model_status_badge(is_model_loaded())
    except ValueError as exc:
        st.error(
            f"Teks Participant tidak mencukupi untuk inferensi ({exc}). "
            "Disarankan menyediakan minimal 15–20 kata bahasa Inggris dari Participant."
        )
    except Exception as exc:
        st.error(f"Gagal menjalankan inferensi CombinedTM: {exc}")

if st.session_state.get("sec3_prediction") is not None:
    st.divider()
    render_prediction_result(
        st.session_state["sec3_prediction"],
        section_heading=f"Hasil Prediksi CombinedTM — {uploaded_file.name}",
    )
