"""Unified prediction result renderer shared by Section 2 and Section 3."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from components.styles import render_label_disclaimer, render_word_pills
from config.topics import (
    format_topic_label,
    get_topic_words,
)


def render_prediction_result(
    result: dict[str, Any],
    section_heading: str = "Hasil Prediksi Topik",
) -> None:
    """Render dominant topic card, large top-10 word pills, and Top-3 closest topics."""
    dom_topic_id = int(result["dominant_topic"])
    dom_score = float(result["dominant_score"])
    dom_words = result.get("dominant_top_words") or get_topic_words(dom_topic_id)
    ranked_topics = result.get("ranked_topics", [])

    dom_label = format_topic_label(dom_topic_id)

    st.subheader(section_heading)

    # 1. Dominant Topic Card (visually most prominent)
    st.markdown(
        f"""
        <div class="ctm-result-card">
            <div class="ctm-result-eyebrow">Topik Dominan</div>
            <div class="ctm-result-title">{html.escape(dom_label)}</div>
            <div style="font-size: 1rem; color: #1E293B;">
                <strong>Proporsi Topik Dominan:</strong> {dom_score * 100:.2f}%
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. Top 10 Representative Words (immediately after Dominant Topic, large pills)
    st.markdown("**Top 10 Representative Words:**")
    render_word_pills(dom_words, size="lg")

    # 3. Mandatory disclaimer regarding interpretative topic labels
    render_label_disclaimer()

    # 4. Top-3 Closest Topics Summary (uniform-height CSS grid cards)
    if ranked_topics:
        st.markdown("#### Top-3 Topik Terdekat")
        top3 = ranked_topics[:3]
        cards_html: list[str] = []
        for idx, item in enumerate(top3, start=1):
            tid = int(item["topic_id"])
            prob = float(item["probability"])
            words = item.get("top_words") or get_topic_words(tid)
            pills_html = "".join(
                f'<span class="ctm-pill-sm">{html.escape(str(w))}</span>'
                for w in words[:10]
                if str(w).strip()
            )
            cards_html.append(
                f'<div class="ctm-top3-card">'
                f'<div class="ctm-top3-rank">Peringkat #{idx}</div>'
                f'<div class="ctm-top3-title">{html.escape(format_topic_label(tid))}</div>'
                f'<div class="ctm-top3-metric-label">Proporsi Topik</div>'
                f'<div class="ctm-top3-metric-value">{prob * 100:.2f}%</div>'
                f'<div class="ctm-top3-words-wrap">'
                f'<div class="ctm-top3-words-label">Top 10 Representative Words:</div>'
                f'<div class="ctm-pill-row-sm">{pills_html}</div>'
                f"</div>"
                f"</div>"
            )
        st.markdown(
            f'<div class="ctm-top3-grid">{"".join(cards_html)}</div>',
            unsafe_allow_html=True,
        )
