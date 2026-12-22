"""Scrollable chat-style interview dialogue renderer."""

from __future__ import annotations

import html

import streamlit as st


def render_dialogue(
    turns: list[dict[str, str]],
    height: int = 400,
    empty_message: str = "Tidak ada percakapan untuk ditampilkan.",
) -> None:
    """Render structured interview turns (`speaker`, `value`) in a scrollable container."""
    if not turns:
        st.info(empty_message)
        return

    with st.container(height=height, border=True):
        chunks: list[str] = []
        for turn in turns:
            speaker = str(turn.get("speaker", "")).strip()
            value = str(turn.get("value", "")).strip()
            if not speaker or not value:
                continue

            role_class = "participant" if speaker.lower() == "participant" else "interviewer"
            safe_speaker = html.escape(speaker)
            safe_value = html.escape(value)

            chunks.append(
                f'<div class="ctm-chat-turn {role_class}">'
                f'<div class="ctm-chat-speaker">{safe_speaker}</div>'
                f'<div class="ctm-chat-bubble {role_class}">{safe_value}</div>'
                f"</div>"
            )

        if chunks:
            st.markdown("".join(chunks), unsafe_allow_html=True)
        else:
            st.info(empty_message)
