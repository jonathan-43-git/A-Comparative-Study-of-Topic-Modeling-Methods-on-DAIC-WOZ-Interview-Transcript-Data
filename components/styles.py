"""Shared CSS styles and lightweight UI helper elements."""

from __future__ import annotations

import html
import time

import streamlit as st
import streamlit.components.v1 as components

from config.topics import LABEL_DISCLAIMER_TEXT


def inject_custom_css() -> None:
    """Inject clean, consistent styling across all pages."""
    st.markdown(
        """
        <style>
        /* Layout breathing room */
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1180px;
        }

        /* Hero banner */
        .ctm-hero {
            background: linear-gradient(135deg, #164E63 0%, #1F6F8B 55%, #2B8EAD 100%);
            color: #FFFFFF;
            padding: 2rem 2.25rem;
            border-radius: 16px;
            margin-bottom: 1.5rem;
            box-shadow: 0 8px 24px rgba(22, 78, 99, 0.14);
        }
        .ctm-hero-eyebrow {
            font-size: 0.84rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            opacity: 0.9;
            margin-bottom: 0.45rem;
        }
        .ctm-hero h1 {
            color: #FFFFFF !important;
            font-size: 1.95rem !important;
            line-height: 1.25 !important;
            margin: 0 0 0.7rem 0 !important;
        }
        .ctm-hero p {
            color: rgba(255, 255, 255, 0.93);
            font-size: 1.03rem;
            line-height: 1.6;
            margin: 0;
        }

        /* Uniform quick-navigation card content */
        .ctm-nav-card-body {
            min-height: 108px;
            display: flex;
            flex-direction: column;
            justify-content: flex-start;
        }
        .ctm-nav-card-title {
            font-size: 1.12rem;
            font-weight: 700;
            color: #164E63;
            margin: 0 0 0.45rem 0;
        }
        .ctm-nav-card-desc {
            font-size: 0.92rem;
            color: #475569;
            line-height: 1.5;
            margin: 0;
        }

        /* Metric / KPI cards */
        .ctm-kpi-card {
            background: #FFFFFF;
            border: 1px solid #DCE5EC;
            border-radius: 12px;
            padding: 1.05rem 1.2rem;
            height: 100%;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .ctm-kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #52657A;
            margin-bottom: 0.25rem;
        }
        .ctm-kpi-value {
            font-size: 1.5rem;
            font-weight: 700;
            color: #164E63;
            line-height: 1.2;
        }
        .ctm-kpi-sub {
            font-size: 0.82rem;
            color: #64748B;
            margin-top: 0.3rem;
        }

        /* Dominant topic highlight card */
        .ctm-result-card {
            background: linear-gradient(180deg, #FFFFFF 0%, #F1F8FB 100%);
            border: 1.5px solid #B6D7E4;
            border-left: 6px solid #1F6F8B;
            border-radius: 14px;
            padding: 1.3rem 1.5rem;
            margin-bottom: 0.65rem;
        }
        .ctm-result-eyebrow {
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #1F6F8B;
            margin-bottom: 0.3rem;
        }
        .ctm-result-title {
            font-size: 1.38rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 0.5rem;
        }

        /* Word pills (small, standard & large) */
        .ctm-pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin: 0.45rem 0 0.85rem 0;
        }
        .ctm-pill-row-sm {
            display: flex;
            flex-wrap: wrap;
            gap: 0.32rem;
            margin: 0;
        }
        .ctm-top3-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 1rem;
            align-items: stretch;
            margin-top: 0.35rem;
        }
        @media (max-width: 900px) {
            .ctm-top3-grid {
                grid-template-columns: 1fr;
            }
        }
        .ctm-top3-card {
            background: #FFFFFF;
            border: 1px solid #DCE5EC;
            border-radius: 12px;
            padding: 1.05rem 1.15rem 1.2rem 1.15rem;
            display: flex;
            flex-direction: column;
            height: 100%;
            box-sizing: border-box;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .ctm-top3-rank {
            font-size: 0.92rem;
            font-weight: 700;
            color: #164E63;
            margin-bottom: 0.3rem;
        }
        .ctm-top3-title {
            font-size: 0.98rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.38;
            min-height: 2.8rem;
            margin-bottom: 0.65rem;
        }
        .ctm-top3-metric-label {
            font-size: 0.78rem;
            color: #64748B;
            margin-bottom: 0.1rem;
        }
        .ctm-top3-metric-value {
            font-size: 1.6rem;
            font-weight: 700;
            color: #1E293B;
            line-height: 1.2;
            margin-bottom: 0.75rem;
        }
        .ctm-top3-words-wrap {
            margin-top: auto;
            padding-top: 0.25rem;
        }
        .ctm-top3-words-label {
            font-size: 0.78rem;
            font-weight: 600;
            color: #64748B;
            margin-bottom: 0.4rem;
        }
        .ctm-pill-sm {
            display: inline-block;
            background: #EFF6F9;
            color: #335C6E;
            border: 1px solid #D3E5EE;
            padding: 0.14rem 0.5rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 500;
            line-height: 1.35;
        }
        .ctm-pill {
            display: inline-block;
            background: #E6F2F7;
            color: #145268;
            border: 1px solid #C2DFEB;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            font-size: 0.9rem;
            font-weight: 500;
        }
        .ctm-pill-lg {
            display: inline-block;
            background: #E6F2F7;
            color: #12485C;
            border: 1px solid #B8D9E8;
            padding: 0.45rem 1.05rem;
            border-radius: 999px;
            font-size: 1.08rem;
            font-weight: 600;
            letter-spacing: 0.01em;
        }

        /* Subtle status badge */
        .ctm-status-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            margin-bottom: 0.6rem;
        }
        .ctm-status-standby {
            background: #FEF3C7;
            color: #92400E;
            border: 1px solid #FDE68A;
        }
        .ctm-status-ready {
            background: #DCFCE7;
            color: #166534;
            border: 1px solid #BBF7D0;
        }

        /* Chat dialogue bubbles */
        .ctm-chat-turn {
            display: flex;
            flex-direction: column;
            margin-bottom: 0.65rem;
        }
        .ctm-chat-turn.interviewer {
            align-items: flex-start;
        }
        .ctm-chat-turn.participant {
            align-items: flex-end;
        }
        .ctm-chat-speaker {
            font-size: 0.74rem;
            font-weight: 700;
            color: #64748B;
            margin: 0 0.35rem 0.18rem 0.35rem;
        }
        .ctm-chat-bubble {
            max-width: 84%;
            padding: 0.55rem 0.85rem;
            border-radius: 12px;
            font-size: 0.92rem;
            line-height: 1.48;
            word-wrap: break-word;
        }
        .ctm-chat-bubble.interviewer {
            background: #EEF3F7;
            color: #1E293B;
            border: 1px solid #DCE5EC;
            border-bottom-left-radius: 4px;
        }
        .ctm-chat-bubble.participant {
            background: #E6F4F9;
            color: #0F2937;
            border: 1px solid #BCE0EE;
            border-bottom-right-radius: 4px;
        }

        /* Label disclaimer caption */
        .ctm-label-disclaimer {
            font-size: 0.82rem;
            color: #52657A;
            background: #F1F5F9;
            border-left: 3px solid #94A3B8;
            padding: 0.45rem 0.75rem;
            border-radius: 6px;
            margin: 0.35rem 0 0.85rem 0;
        }

        /* Disclaimer callout */
        .ctm-academic-box {
            background: #FFFBEB;
            border: 1px solid #FDE68A;
            border-left: 4px solid #D97706;
            color: #78350F;
            padding: 0.9rem 1.15rem;
            border-radius: 10px;
            font-size: 0.9rem;
            line-height: 1.55;
        }

        /* Tactile button click & hover feedback */
        div[data-testid="stButton"] > button {
            transition: transform 0.12s ease, box-shadow 0.15s ease, background-color 0.15s ease !important;
        }
        div[data-testid="stButton"] > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 4px 12px rgba(22, 78, 99, 0.16);
        }
        div[data-testid="stButton"] > button:active {
            transform: scale(0.97) translateY(0px) !important;
            box-shadow: 0 1px 4px rgba(22, 78, 99, 0.22) !important;
        }

        /* Prominent yet clean inference loading banner */
        @keyframes ctm-spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        @keyframes ctm-progress-slide {
            0% { transform: translateX(-100%); }
            100% { transform: translateX(300%); }
        }
        .ctm-loading-card {
            background: #F0F9FF;
            color: #0F172A;
            border: 1px solid #BAE6FD;
            border-left: 4px solid #1F6F8B;
            border-radius: 10px;
            padding: 0.9rem 1.15rem;
            margin: 0.75rem 0 1rem 0;
            box-shadow: 0 2px 8px rgba(22, 78, 99, 0.08);
        }
        .ctm-loading-header {
            display: flex;
            align-items: center;
            gap: 0.85rem;
        }
        .ctm-loading-spinner {
            width: 24px;
            height: 24px;
            min-width: 24px;
            border: 3px solid #CBE7F2;
            border-top: 3px solid #1F6F8B;
            border-radius: 50%;
            animation: ctm-spin 0.85s linear infinite;
        }
        .ctm-loading-title {
            font-size: 0.98rem;
            font-weight: 700;
            color: #164E63;
            line-height: 1.3;
            margin: 0 0 0.15rem 0;
        }
        .ctm-loading-desc {
            font-size: 0.86rem;
            color: #475569;
            line-height: 1.45;
            margin: 0;
        }
        .ctm-loading-bar-track {
            width: 100%;
            height: 4px;
            background: #DCEEF6;
            border-radius: 999px;
            overflow: hidden;
            margin-top: 0.75rem;
        }
        .ctm-loading-bar-fill {
            width: 35%;
            height: 100%;
            background: #1F6F8B;
            border-radius: 999px;
            animation: ctm-progress-slide 1.35s ease-in-out infinite;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_word_pills(
    words: list[str] | tuple[str, ...],
    large: bool = False,
    size: str | None = None,
) -> None:
    """Render representative top words as styled pills ('sm', 'md', or 'lg')."""
    resolved = size or ("lg" if large else "md")
    if resolved == "sm":
        row_class, pill_class = "ctm-pill-row-sm", "ctm-pill-sm"
    elif resolved == "lg":
        row_class, pill_class = "ctm-pill-row", "ctm-pill-lg"
    else:
        row_class, pill_class = "ctm-pill-row", "ctm-pill"

    pills_html = "".join(
        f'<span class="{pill_class}">{html.escape(str(word))}</span>'
        for word in words
        if str(word).strip()
    )
    st.markdown(f'<div class="{row_class}">{pills_html}</div>', unsafe_allow_html=True)


def render_label_disclaimer() -> None:
    """Render the mandatory asterisk (*) disclaimer beneath interpretative topic labels."""
    st.markdown(
        f'<div class="ctm-label-disclaimer">{html.escape(LABEL_DISCLAIMER_TEXT)}</div>',
        unsafe_allow_html=True,
    )


def get_model_status_badge_html(is_loaded: bool) -> str:
    """Return HTML markup for the model cache status badge."""
    if is_loaded:
        return (
            '<span class="ctm-status-badge ctm-status-ready">'
            '&#9679; Model Ready in Cache</span>'
        )
    return (
        '<span class="ctm-status-badge ctm-status-standby">'
        '&#9679; Standby — model akan dimuat saat prediksi pertama (~15–30 detik)</span>'
    )


def render_model_status_badge(is_loaded: bool, target=None) -> None:
    """Render (or cleanly replace in an st.empty() slot) the model status badge."""
    slot = target if target is not None else st
    slot.markdown(get_model_status_badge_html(is_loaded), unsafe_allow_html=True)


def render_inference_loading_box(is_first_load: bool, target=None) -> None:
    """Render a clean, clearly visible loading banner during CombinedTM inference."""
    if is_first_load:
        title = "Memuat model &amp; memproses prediksi topik..."
        desc = (
            "Model CombinedTM &amp; MPNet sedang dimuat untuk pertama kali "
            "(estimasi <strong>15–30 detik</strong>). Mohon tunggu sebentar."
        )
    else:
        title = "Sedang memproses prediksi topik..."
        desc = "Model CombinedTM sedang menghitung distribusi 13 topik dari teks partisipan."

    slot = target if target is not None else st
    slot.markdown(
        f"""
        <div class="ctm-loading-card" role="status" aria-live="polite">
            <div class="ctm-loading-header">
                <div class="ctm-loading-spinner"></div>
                <div>
                    <div class="ctm-loading-title">{title}</div>
                    <p class="ctm-loading-desc">{desc}</p>
                </div>
            </div>
            <div class="ctm-loading-bar-track">
                <div class="ctm-loading-bar-fill"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def scroll_to_bottom(anchor_id: str = "ctm-inference-anchor") -> None:
    """Smoothly scroll the Streamlit page to the inference/bottom section."""
    nonce = time.time_ns()
    components.html(
        f"""
        <!-- scroll-trigger-{nonce} -->
        <script>
        (function() {{
            const doc = window.parent.document;
            function doScroll() {{
                const anchor = doc.getElementById("{anchor_id}");
                if (anchor) {{
                    anchor.scrollIntoView({{ behavior: "smooth", block: "start" }});
                }}
                const containers = doc.querySelectorAll(
                    '[data-testid="stMain"], [data-testid="stAppViewContainer"], section.main'
                );
                containers.forEach((el) => {{
                    if (el.scrollHeight > el.clientHeight) {{
                        el.scrollTo({{ top: el.scrollHeight, behavior: "smooth" }});
                    }}
                }});
                window.parent.scrollTo({{ top: doc.body.scrollHeight, behavior: "smooth" }});
            }}
            doScroll();
            setTimeout(doScroll, 120);
            setTimeout(doScroll, 350);
        }})();
        </script>
        """,
        height=0,
    )
