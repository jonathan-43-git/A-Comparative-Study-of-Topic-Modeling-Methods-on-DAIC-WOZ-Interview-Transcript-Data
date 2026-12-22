"""Page 0: Home — Research Overview, Key Metrics, and Quick Navigation."""

from __future__ import annotations

import html

import streamlit as st

from components.styles import inject_custom_css
from config.topics import ACADEMIC_DISCLAIMER_TEXT
from services.data_loader import load_overview_data

inject_custom_css()

overview = load_overview_data()

# ==========================================
# HERO SECTION
# ==========================================
st.markdown(
    f"""
    <div class="ctm-hero">
        <div class="ctm-hero-eyebrow">DAIC-WOZ Clinical Interview Analysis &bull; CombinedTM (CTMs)</div>
        <h1>{html.escape(overview["title"])}</h1>
        <p>
            Eksplorasi tematik dan inferensi topik langsung (<em>live inference</em>) menggunakan model
            <strong>CombinedTM</strong> (varian <em>Contextualized Topic Models / CTMs</em> yang menggabungkan
            representasi Bag-of-Words dan embedding <code>all-mpnet-base-v2</code>,
            <code>K = 13</code>, <code>min_df = 8</code>, pelatihan berbasis segmen 160 kata).
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# KEY METRIC CARDS
# ==========================================
c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown(
        """
        <div class="ctm-kpi-card">
            <div class="ctm-kpi-label">Discovered Topics</div>
            <div class="ctm-kpi-value">13 Topics</div>
            <div class="ctm-kpi-sub">K = 13 &bull; min_df = 8 &bull; 160-word segments</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with c2:
    st.markdown(
        """
        <div class="ctm-kpi-card">
            <div class="ctm-kpi-label">Coherence (C<sub>v</sub>)</div>
            <div class="ctm-kpi-value">0.5536</div>
            <div class="ctm-kpi-sub">5-seed mean: 0.5312 &plusmn; 0.0149</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with c3:
    st.markdown(
        """
        <div class="ctm-kpi-card">
            <div class="ctm-kpi-label">Topic Diversity</div>
            <div class="ctm-kpi-value">0.8231</div>
            <div class="ctm-kpi-sub">5-seed mean: 0.8462</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with c4:
    st.markdown(
        """
        <div class="ctm-kpi-card">
            <div class="ctm-kpi-label">DAIC-WOZ Corpus</div>
            <div class="ctm-kpi-value">189 Participants</div>
            <div class="ctm-kpi-sub">142 Train+Val (1,449 segs) / 47 Test</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

# ==========================================
# QUICK NAVIGATION
# ==========================================
st.subheader("Navigasi Cepat")

nav_cols = st.columns(3)
pages = st.session_state.get("_pages", {})

with nav_cols[0]:
    with st.container(border=True):
        st.markdown("#### 1. Topic Explorer")
        st.write(
            "Telusuri 13 topik hasil pemodelan CombinedTM lengkap dengan label interpretatif*, "
            "10 kata representatif, dokumen representatif, dan contoh transkrip wawancara asli."
        )
        if st.button("Buka Topic Explorer", key="nav_sec1", use_container_width=True, type="primary"):
            if "topic_explorer" in pages:
                st.switch_page(pages["topic_explorer"])

with nav_cols[1]:
    with st.container(border=True):
        st.markdown("#### 2. Test Data Simulator")
        st.write(
            "Uji inferensi langsung (live CombinedTM) secara acak pada 13 sampel partisipan "
            "uji DAIC-WOZ (1 sampel per topik dominan) beserta dialog asli dan konteks PHQ-8."
        )
        if st.button("Buka Test Data Simulator", key="nav_sec2", use_container_width=True, type="primary"):
            if "test_simulator" in pages:
                st.switch_page(pages["test_simulator"])

with nav_cols[2]:
    with st.container(border=True):
        st.markdown("#### 3. Custom Transcript Analyzer")
        st.write(
            "Unggah transkrip wawancara baru (.csv / .xlsx) atau unduh template siap pakai "
            "untuk mengekstrak ucapan Partisipan dan memprediksi distribusi 13 topik secara langsung."
        )
        if st.button("Buka Custom Analyzer", key="nav_sec3", use_container_width=True, type="primary"):
            if "custom_analyzer" in pages:
                st.switch_page(pages["custom_analyzer"])

st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

# ==========================================
# RESEARCH & DATASET OVERVIEW
# ==========================================
st.subheader("Ringkasan Penelitian & Metodologi")

col_left, col_right = st.columns(2)

with col_left:
    with st.container(border=True):
        st.markdown("##### Apa itu Topic Modeling?")
        st.write(overview["topic_modeling_description"])

        st.markdown(f"##### Model Terpilih: {overview['selected_model']['name']}")
        st.write(overview["selected_model"]["description"])

        st.markdown("##### Cara Kerja CombinedTM")
        st.write(overview["selected_model"]["model_explanation"])

with col_right:
    with st.container(border=True):
        st.markdown("##### Tentang Dataset DAIC-WOZ")
        st.write(overview["dataset_description"])

        st.markdown("##### Penggunaan Dataset dalam Penelitian")
        st.write(overview["dataset_usage"])

        st.markdown("##### Konfigurasi Model Final")
        st.markdown(
            """
            - **Arsitektur:** CombinedTM (`prodLDA`, hidden sizes `100 × 100`, ReLU, dropout `0.2`)
            - **Contextual Backbone:** `sentence-transformers/all-mpnet-base-v2` (768-dim, frozen)
            - **Vocabulary & Segmentasi:** 998 kata (`min_df=8`, `max_df=0.5`), jendela 160 kata (*overlap* 30 kata)
            - **Skema Evaluasi:** Zero-leakage segment-level training (142 Train+Val, 47 Held-out Test, seed terkunci `42`)
            """
        )

st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

# ==========================================
# ACADEMIC / NON-DIAGNOSTIC DISCLAIMER
# ==========================================
st.markdown(
    f"""
    <div class="ctm-academic-box">
        <strong>Catatan Akademik &amp; Non-Diagnostik:</strong><br/>
        {html.escape(ACADEMIC_DISCLAIMER_TEXT)}
    </div>
    """,
    unsafe_allow_html=True,
)
