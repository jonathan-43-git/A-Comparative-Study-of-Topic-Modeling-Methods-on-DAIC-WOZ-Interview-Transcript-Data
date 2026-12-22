"""Unified prediction result renderer shared by Section 2 and Section 3."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import streamlit as st

from components.styles import render_label_disclaimer, render_word_pills
from config.topics import (
    format_topic_label,
    format_topic_short_label,
    get_topic_words,
)


def render_prediction_result(
    result: dict[str, Any],
    section_heading: str = "Hasil Prediksi Topik (CombinedTM)",
) -> None:
    """Render dominant topic card, top words, Top-3 summary, and 13-topic bar chart."""
    dom_topic_id = int(result["dominant_topic"])
    dom_score = float(result["dominant_score"])
    num_segments = int(result["num_segments"])
    dom_words = result.get("dominant_top_words") or get_topic_words(dom_topic_id)
    ranked_topics = result.get("ranked_topics", [])

    dom_label = format_topic_label(dom_topic_id)

    st.subheader(section_heading)

    # 1. Dominant Topic Card
    st.markdown(
        f"""
        <div class="ctm-result-card">
            <div class="ctm-result-eyebrow">Dominant Topic (Live CombinedTM Inference)</div>
            <div class="ctm-result-title">{html.escape(dom_label)}</div>
            <div style="display: flex; flex-wrap: wrap; gap: 1.5rem; font-size: 0.95rem; color: #334155;">
                <span><strong>Probabilitas Dominan:</strong> {dom_score * 100:.2f}%</span>
                <span><strong>Segmen Diproses:</strong> {num_segments} segmen (160 kata/segmen)</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_label_disclaimer()

    # 2. Top 10 Representative Words (matching Section 1)
    st.markdown("**Top 10 Representative Words:**")
    render_word_pills(dom_words)

    # 3. Top-3 Closest Topics Summary
    if ranked_topics:
        st.markdown("#### Top-3 Topik Terdekat")
        top3 = ranked_topics[:3]
        cols = st.columns(len(top3))
        for idx, (col, item) in enumerate(zip(cols, top3), start=1):
            tid = int(item["topic_id"])
            prob = float(item["probability"])
            words = item.get("top_words") or get_topic_words(tid)
            with col:
                with st.container(border=True):
                    st.caption(f"Peringkat #{idx}")
                    st.markdown(f"**{format_topic_label(tid)}**")
                    st.metric("Probabilitas", f"{prob * 100:.2f}%")
                    st.caption(", ".join(words[:5]))

    # 4. Horizontal Bar Chart of All 13 Topic Probabilities
    st.markdown("#### Distribusi Probabilitas Seluruh 13 Topik")

    if ranked_topics:
        chart_rows = [
            {
                "Topic_ID": int(item["topic_id"]),
                "Topic_Label": format_topic_short_label(int(item["topic_id"])),
                "Full_Label": format_topic_label(int(item["topic_id"])),
                "Probability": float(item["probability"]),
                "Probability_Pct": round(float(item["probability"]) * 100.0, 2),
                "Is_Dominant": int(item["topic_id"]) == dom_topic_id,
                "Top_Words": ", ".join((item.get("top_words") or get_topic_words(int(item["topic_id"])))[:6]),
            }
            for item in ranked_topics
        ]
    else:
        probs_map = result.get("topic_probabilities", {})
        chart_rows = [
            {
                "Topic_ID": tid,
                "Topic_Label": format_topic_short_label(tid),
                "Full_Label": format_topic_label(tid),
                "Probability": float(probs_map.get(f"Topic_{tid}", 0.0)),
                "Probability_Pct": round(float(probs_map.get(f"Topic_{tid}", 0.0)) * 100.0, 2),
                "Is_Dominant": tid == dom_topic_id,
                "Top_Words": ", ".join(get_topic_words(tid)[:6]),
            }
            for tid in range(1, 14)
        ]
        chart_rows.sort(key=lambda r: r["Probability"], reverse=True)

    chart_df = pd.DataFrame(chart_rows)

    try:
        import altair as alt

        bars = (
            alt.Chart(chart_df)
            .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
            .encode(
                x=alt.X(
                    "Probability_Pct:Q",
                    title="Probabilitas Topik (%)",
                    scale=alt.Scale(domain=[0, max(25.0, float(chart_df["Probability_Pct"].max()) * 1.18)]),
                ),
                y=alt.Y(
                    "Topic_Label:N",
                    sort="-x",
                    title=None,
                    axis=alt.Axis(labelLimit=320),
                ),
                color=alt.condition(
                    alt.datum.Is_Dominant,
                    alt.value("#1F6F8B"),
                    alt.value("#94B8C8"),
                ),
                tooltip=[
                    alt.Tooltip("Full_Label:N", title="Topik"),
                    alt.Tooltip("Probability_Pct:Q", title="Probabilitas (%)", format=".2f"),
                    alt.Tooltip("Top_Words:N", title="Kata Utama"),
                ],
            )
            .properties(height=420)
        )

        labels = bars.mark_text(
            align="left",
            baseline="middle",
            dx=6,
            fontSize=12,
            color="#1E293B",
        ).encode(text=alt.Text("Probability_Pct:Q", format=".1f"))

        st.altair_chart(bars + labels, use_container_width=True)
    except Exception:
        fallback_df = chart_df.set_index("Topic_Label")[["Probability_Pct"]]
        st.bar_chart(fallback_df, horizontal=True)

    with st.expander("Lihat Tabel Probabilitas Lengkap (13 Topik)", expanded=False):
        table_df = chart_df[["Topic_ID", "Full_Label", "Probability_Pct", "Top_Words"]].rename(
            columns={
                "Topic_ID": "Topic ID",
                "Full_Label": "Label Interpretatif*",
                "Probability_Pct": "Probabilitas (%)",
                "Top_Words": "Kata Representatif (Top 6)",
            }
        )
        st.dataframe(table_df, use_container_width=True, hide_index=True)
