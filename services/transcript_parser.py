"""Flexible CSV/XLSX transcript parser, Participant-only extractor, and template generator.

IMPORTANT:
Do NOT perform manual stopword removal, lemmatization, or BoW conversion here.
Only extract Participant utterances, drop NaN/empty rows, and normalize curly
apostrophes before passing `raw_participant_text` to `CTMDeploymentPredictor`
with `already_cleaned=False`.
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass

import pandas as pd

SPEAKER_ALIASES = ("person", "user", "speaker", "role")
TRANSCRIPT_ALIASES = ("transcript", "value", "text", "utterance")
PHQ_ALIASES = ("phq", "phq_score", "phq8")

TEMPLATE_ROWS: list[dict[str, object]] = [
    {
        "person": "Interviewer",
        "transcript": "How have you been sleeping lately?",
        "phq": 12,
    },
    {
        "person": "Participant",
        "transcript": (
            "Honestly I have been waking up at 3 AM almost every night and "
            "struggling to fall back asleep for hours."
        ),
        "phq": "",
    },
    {
        "person": "Interviewer",
        "transcript": "Have you talked to anyone or tried anything that helps you rest better?",
        "phq": "",
    },
    {
        "person": "Participant",
        "transcript": (
            "I started going to therapy last month and my therapist suggested "
            "a calmer bedtime routine before I lie down in bed."
        ),
        "phq": "",
    },
    {
        "person": "Interviewer",
        "transcript": "How has that affected your mood and energy during the week?",
        "phq": "",
    },
    {
        "person": "Participant",
        "transcript": (
            "Some days I still feel tired and worried at work, but talking "
            "through my stress has helped me feel more hopeful."
        ),
        "phq": "",
    },
]


@dataclass
class ParsedTranscript:
    dialogue: list[dict[str, str]]
    preview_df: pd.DataFrame
    raw_participant_text: str
    total_utterances: int
    participant_utterances: int
    interviewer_utterances: int
    participant_word_count: int
    phq_score: float | None
    speaker_column: str
    transcript_column: str
    phq_column: str | None


def build_template_csv_bytes() -> bytes:
    """Generate a ready-to-use CSV template in memory."""
    df = pd.DataFrame(TEMPLATE_ROWS, columns=["person", "transcript", "phq"])
    return df.to_csv(index=False).encode("utf-8")


def build_template_xlsx_bytes() -> bytes:
    """Generate a ready-to-use XLSX template in memory using openpyxl."""
    df = pd.DataFrame(TEMPLATE_ROWS, columns=["person", "transcript", "phq"])
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Transcript")
        ws = writer.sheets["Transcript"]
        ws.column_dimensions["A"].width = 16
        ws.column_dimensions["B"].width = 82
        ws.column_dimensions["C"].width = 12
    buffer.seek(0)
    return buffer.getvalue()


def _detect_csv_delimiter(sample_text: str) -> str:
    """Auto-detect comma, tab, or semicolon delimiter from a CSV text sample."""
    non_empty_lines = [line for line in sample_text.splitlines() if line.strip()][:20]
    snippet = "\n".join(non_empty_lines)
    if not snippet:
        return ","

    try:
        dialect = csv.Sniffer().sniff(snippet, delimiters=",\t;")
        if dialect.delimiter in (",", "\t", ";"):
            return dialect.delimiter
    except csv.Error:
        pass

    header = non_empty_lines[0]
    counts = {delim: header.count(delim) for delim in ("\t", ";", ",")}
    best_delim = max(counts, key=counts.get)
    return best_delim if counts[best_delim] > 0 else ","


def _read_dataframe(file_bytes: bytes, filename: str) -> pd.DataFrame:
    lower_name = filename.lower()
    if lower_name.endswith(".xlsx"):
        return pd.read_excel(io.BytesIO(file_bytes), engine="openpyxl")
    if lower_name.endswith(".csv"):
        decoded_text: str | None = None
        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                decoded_text = file_bytes.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        if decoded_text is None:
            raise ValueError("Gagal mendekode file CSV. Pastikan file berformat teks UTF-8.")

        delimiter = _detect_csv_delimiter(decoded_text)
        return pd.read_csv(io.StringIO(decoded_text), sep=delimiter)

    raise ValueError("Format file tidak didukung. Unggah file berekstensi .csv atau .xlsx.")


def _find_column(columns: list[str], aliases: tuple[str, ...]) -> str | None:
    normalized = {str(col).strip().lower(): col for col in columns}
    for alias in aliases:
        if alias in normalized:
            return normalized[alias]
    return None


def _normalize_apostrophes(text: str) -> str:
    """Normalize curly apostrophes and backticks to ASCII apostrophe."""
    normalized = text.replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")
    return re.sub(r"\s+", " ", normalized).strip()


def parse_uploaded_transcript(file_bytes: bytes, filename: str) -> ParsedTranscript:
    """Parse an uploaded .csv or .xlsx interview transcript and extract Participant text."""
    df = _read_dataframe(file_bytes, filename)
    if df.empty:
        raise ValueError("File yang diunggah kosong (tidak memiliki baris data).")

    speaker_col = _find_column(list(df.columns), SPEAKER_ALIASES)
    transcript_col = _find_column(list(df.columns), TRANSCRIPT_ALIASES)
    phq_col = _find_column(list(df.columns), PHQ_ALIASES)

    if speaker_col is None:
        raise ValueError(
            "Kolom pembicara tidak ditemukan. Gunakan salah satu nama kolom: "
            f"{', '.join(SPEAKER_ALIASES)}."
        )
    if transcript_col is None:
        raise ValueError(
            "Kolom transkrip tidak ditemukan. Gunakan salah satu nama kolom: "
            f"{', '.join(TRANSCRIPT_ALIASES)}."
        )

    dialogue: list[dict[str, str]] = []
    participant_utterances_list: list[str] = []
    interviewer_count = 0

    for _, row in df.iterrows():
        raw_speaker = row[speaker_col]
        raw_text = row[transcript_col]

        if pd.isna(raw_speaker) or pd.isna(raw_text):
            continue

        speaker = str(raw_speaker).strip()
        text = str(raw_text).strip()
        if not speaker or not text:
            continue

        dialogue.append({"speaker": speaker, "value": text})

        if speaker.lower() == "participant":
            participant_utterances_list.append(text)
        else:
            interviewer_count += 1

    if not dialogue:
        raise ValueError("Tidak ada baris dialog valid yang ditemukan setelah menghapus baris kosong.")

    raw_participant_text = _normalize_apostrophes(" ".join(participant_utterances_list))
    word_count = len(raw_participant_text.split()) if raw_participant_text else 0

    phq_value: float | None = None
    if phq_col is not None:
        numeric_series = pd.to_numeric(df[phq_col], errors="coerce").dropna()
        if not numeric_series.empty:
            phq_value = float(numeric_series.iloc[0])

    preview_df = pd.DataFrame(
        [{"Speaker": turn["speaker"], "Transcript": turn["value"]} for turn in dialogue]
    )

    return ParsedTranscript(
        dialogue=dialogue,
        preview_df=preview_df,
        raw_participant_text=raw_participant_text,
        total_utterances=len(dialogue),
        participant_utterances=len(participant_utterances_list),
        interviewer_utterances=interviewer_count,
        participant_word_count=word_count,
        phq_score=phq_value,
        speaker_column=str(speaker_col),
        transcript_column=str(transcript_col),
        phq_column=str(phq_col) if phq_col is not None else None,
    )
