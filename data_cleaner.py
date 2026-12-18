
import re
import pandas as pd


# ==========================================
# 1. BASIC CLEANING FUNCTIONS
# ==========================================

def remove_non_speech(text):
    # Remove text inside angle brackets, e.g. <laughter>, <pause>
    return re.sub(r"<[^>]+>", " ", text)


def remove_xxx(text):
    # Remove uninterpretable transcript token
    return re.sub(r"\bxxx\b", " ", text)


def remove_filler_words(text):
    fillers = {
        "um", "uh", "hmm", "mm", "erm",
        "ah", "eh", "mmm", "uhh", "umm"
    }

    words = text.split()

    words = [
        word for word in words
        if word.lower() not in fillers
    ]

    return " ".join(words)


def basic_clean(text):
    text = str(text)
    text = text.lower()
    text = remove_non_speech(text)
    text = remove_xxx(text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ==========================================
# 2. MODEL-SPECIFIC CLEANING FUNCTIONS
# ==========================================

def bertopic_clean(text):
    # BERTopic uses basic cleaning only
    return basic_clean(text)


# ==========================================
# 3. PARTICIPANT TEXT EXTRACTION
# ==========================================

def get_participant_text(df):
    """
    Extract and combine participant responses only.

    Expected columns:
    - speaker
    - value
    """

    participant = df[
        df["speaker"]
        .astype(str)
        .str.strip()
        .str.lower()
        == "participant"
    ]

    text = " ".join(
        participant["value"]
        .astype(str)
        .tolist()
    )

    return text


# ==========================================
# 4. CUSTOM TRANSCRIPT PREPROCESSING
# ==========================================

def preprocess_custom_transcript(df):
    """
    Extract participant responses and apply
    the same basic cleaning used during BERTopic training.
    """

    raw_text = get_participant_text(df)

    cleaned_text = bertopic_clean(raw_text)

    return raw_text, cleaned_text
