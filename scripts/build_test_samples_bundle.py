"""Build a lightweight JSON bundle from the 13 curated DAIC-WOZ test transcripts.

Reads tab-separated `*_TRANSCRIPT.csv` files from `data/test_samples/`, extracts
clean dialogue turns (`speaker`, `value`), validates coverage against
`ctm_final_deployment/test_documents_with_topics.csv`, and writes
`data/test_samples_bundle.json`.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
TEST_SAMPLES_DIR = BASE_DIR / "data" / "test_samples"
TEST_DOCS_CSV = BASE_DIR / "ctm_final_deployment" / "test_documents_with_topics.csv"
OUTPUT_JSON = BASE_DIR / "data" / "test_samples_bundle.json"


def build_bundle() -> None:
    if not TEST_SAMPLES_DIR.exists():
        raise FileNotFoundError(f"Source directory not found: {TEST_SAMPLES_DIR}")
    if not TEST_DOCS_CSV.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {TEST_DOCS_CSV}")

    meta_df = pd.read_csv(TEST_DOCS_CSV)
    meta_by_pid = {
        int(row["Participant_ID"]): row for _, row in meta_df.iterrows()
    }

    csv_files = sorted(TEST_SAMPLES_DIR.glob("*_TRANSCRIPT.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No *_TRANSCRIPT.csv files found in {TEST_SAMPLES_DIR}")

    samples: list[dict] = []
    for csv_path in csv_files:
        pid_str = csv_path.name.split("_")[0]
        participant_id = int(pid_str)

        if participant_id not in meta_by_pid:
            raise KeyError(
                f"Participant_ID {participant_id} ({csv_path.name}) not found in {TEST_DOCS_CSV.name}"
            )

        df = pd.read_csv(csv_path, sep="\t")
        if "speaker" not in df.columns or "value" not in df.columns:
            raise ValueError(
                f"Expected 'speaker' and 'value' columns in {csv_path.name}, found {list(df.columns)}"
            )

        dialogue: list[dict[str, str]] = []
        participant_turns = 0
        interviewer_turns = 0

        for _, row in df.iterrows():
            speaker = row["speaker"]
            value = row["value"]
            if pd.isna(speaker) or pd.isna(value):
                continue
            speaker_clean = str(speaker).strip()
            value_clean = str(value).strip()
            if not speaker_clean or not value_clean:
                continue

            dialogue.append({"speaker": speaker_clean, "value": value_clean})
            if speaker_clean.lower() == "participant":
                participant_turns += 1
            else:
                interviewer_turns += 1

        meta_row = meta_by_pid[participant_id]
        samples.append(
            {
                "participant_id": participant_id,
                "file": csv_path.name,
                "dominant_topic_ref": int(meta_row["Dominant_Topic"]),
                "phq_score": int(meta_row["PHQ_Score"]),
                "phq_binary": int(meta_row["PHQ_Binary"]),
                "gender": str(meta_row["Gender"]),
                "num_segments": int(meta_row["Num_Segments"]),
                "total_turns": len(dialogue),
                "participant_turns": participant_turns,
                "interviewer_turns": interviewer_turns,
                "dialogue": dialogue,
            }
        )

    samples.sort(key=lambda item: item["participant_id"])

    bundle = {
        "schema_version": 1,
        "description": "Curated 13 DAIC-WOZ held-out test transcripts covering all 13 Dominant Topics.",
        "count": len(samples),
        "samples": samples,
    }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(bundle, f, ensure_ascii=False, separators=(",", ":"))

    size_kb = OUTPUT_JSON.stat().st_size / 1024
    topics_covered = sorted({s["dominant_topic_ref"] for s in samples})
    phq_scores = [s["phq_score"] for s in samples]
    depressed_count = sum(1 for s in samples if s["phq_binary"] == 1)

    print(f"Created {OUTPUT_JSON} ({size_kb:.1f} KB)")
    print(f"Samples: {len(samples)}")
    print(f"Topics covered ({len(topics_covered)}): {topics_covered}")
    print(
        f"PHQ-8 range: {min(phq_scores)}..{max(phq_scores)} "
        f"(Depressed: {depressed_count}, Non-Depressed: {len(samples) - depressed_count})"
    )


if __name__ == "__main__":
    build_bundle()
