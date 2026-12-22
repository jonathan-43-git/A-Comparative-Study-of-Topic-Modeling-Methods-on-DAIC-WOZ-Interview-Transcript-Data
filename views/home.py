"""Page 0: Home — DAIC-WOZ Project Hero, Uniform Quick Navigation, Research Info, and Direct Technical Section."""

from __future__ import annotations

import html

import streamlit as st

from components.styles import inject_custom_css
from config.topics import ACADEMIC_DISCLAIMER_TEXT
from services.data_loader import load_overview_data

inject_custom_css()

overview = load_overview_data()

# ==========================================
# 1. HERO SECTION
# ==========================================
st.markdown(
    f"""
    <div class="ctm-hero">
        <div class="ctm-hero-eyebrow">Eksplorasi Tema Percakapan &bull; Dataset DAIC-WOZ</div>
        <h1>{html.escape(overview["title"])}</h1>
        <p>
            Aplikasi ini memetakan tema-tema utama yang dibahas partisipan dalam transkrip
            wawancara klinis <strong>DAIC-WOZ</strong>—mulai dari kualitas tidur, hubungan
            keluarga, pekerjaan, hingga dukungan kesehatan mental—secara otomatis dan mudah dipahami.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# 2. NAVIGASI CEPAT (CARD SATU UKURAN, SINGKAT)
# ==========================================
st.subheader("Mulai Eksplorasi")

nav_cols = st.columns(3)
pages = st.session_state.get("_pages", {})

nav_items = [
    {
        "title": "1. Topic Explorer",
        "desc": "Lihat 13 topik utama wawancara DAIC-WOZ, kata kunci utamanya, dan contoh transkrip asli.",
        "btn": "Buka Topic Explorer",
        "key": "nav_sec1",
        "page_key": "topic_explorer",
    },
    {
        "title": "2. Test Data Simulator",
        "desc": "Coba simulasi prediksi topik pada sampel wawancara acak dari data uji DAIC-WOZ.",
        "btn": "Buka Simulator",
        "key": "nav_sec2",
        "page_key": "test_simulator",
    },
    {
        "title": "3. Custom Transcript Analyzer",
        "desc": "Unggah file transkrip wawancara Anda sendiri untuk melihat prediksi topiknya.",
        "btn": "Buka Analyzer",
        "key": "nav_sec3",
        "page_key": "custom_analyzer",
    },
]

for col, item in zip(nav_cols, nav_items):
    with col:
        with st.container(border=True):
            st.markdown(
                f"""
                <div class="ctm-nav-card-body">
                    <div class="ctm-nav-card-title">{html.escape(item["title"])}</div>
                    <p class="ctm-nav-card-desc">{html.escape(item["desc"])}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(item["btn"], key=item["key"], use_container_width=True, type="primary"):
                if item["page_key"] in pages:
                    st.switch_page(pages[item["page_key"]])

st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

# ==========================================
# 3. INFORMASI TERKAIT PENELITIAN
# ==========================================
st.subheader("Tentang Penelitian & Dataset DAIC-WOZ")

res_left, res_right = st.columns(2)

with res_left:
    with st.container(border=True):
        st.markdown("##### Apa itu Topic Modeling?")
        st.write(overview["topic_modeling_description"])

with res_right:
    with st.container(border=True):
        st.markdown("##### Dataset Wawancara DAIC-WOZ")
        st.write(overview["dataset_description"])
        st.write(overview["dataset_usage"])

st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

# ==========================================
# 4. INFORMASI TEKNIS MODEL (LANGSUNG DITAMPILKAN)
# ==========================================
st.subheader("Informasi Teknis Model — CombinedTM (CTMs)")

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        """
        <div class="ctm-kpi-card">
            <div class="ctm-kpi-label">Jumlah Topik</div>
            <div class="ctm-kpi-value">13 Topics</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        """
        <div class="ctm-kpi-card">
            <div class="ctm-kpi-label">Coherence (C<sub>v</sub>)</div>
            <div class="ctm-kpi-value">0.5536</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        """
        <div class="ctm-kpi-card">
            <div class="ctm-kpi-label">Topic Diversity</div>
            <div class="ctm-kpi-value">0.8231</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        """
        <div class="ctm-kpi-card">
            <div class="ctm-kpi-label">Partisipan DAIC-WOZ</div>
            <div class="ctm-kpi-value">189 Partisipan</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 0.85rem;'></div>", unsafe_allow_html=True)

with st.container(border=True):
    tech_left, tech_right = st.columns(2)
    with tech_left:
        st.markdown(f"##### Model Terpilih: {overview['selected_model']['name']}")
        st.write(overview["selected_model"]["description"])
    with tech_right:
        st.markdown("##### Cara Kerja & Konfigurasi Utama")
        st.write(overview["selected_model"]["model_explanation"])
        st.markdown(
            "- **Embedding Kontekstual:** `sentence-transformers/all-mpnet-base-v2`\n"
            "- **Kombinasi Fitur:** Bag-of-Words (BoW, `min_df=8`) + MPNet Embeddings\n"
            "- **Pelatihan:** Berbasis segmen 160 kata pada 142 partisipan Train+Val (47 partisipan Test terpisah)"
        )

st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

# ==========================================
# 5. CATATAN AKADEMIK & NON-DIAGNOSTIK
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
