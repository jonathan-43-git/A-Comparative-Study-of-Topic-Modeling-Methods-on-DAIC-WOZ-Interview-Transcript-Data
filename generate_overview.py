import json
import pandas as pd
from pathlib import Path

# ==========================================
# 1. PATH CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "topics_summary.csv"
OUTPUT_PATH = BASE_DIR / "overview_data_CTM.json"


# ==========================================
# 2. MODEL OVERVIEW DESCRIPTION
# ==========================================

overview = {
    "title": "Topic Modeling pada Data Transkrip Wawancara DAIC-WOZ",

    "topic_modeling_description": (
        "Topic modeling merupakan salah satu teknik analisis teks "
        "yang digunakan untuk menemukan tema atau topik tersembunyi "
        "dalam sekumpulan dokumen. Teknik ini membantu mengelompokkan "
        "kata-kata yang memiliki keterkaitan sehingga pola dan tema "
        "utama yang dibahas dalam kumpulan teks dapat lebih mudah "
        "diidentifikasi dan dipahami."
    ),

    "selected_model": {
        "name": "Combined Topic Models (CTM)",
        "description": (
            "Dalam penelitian ini, dilakukan perbandingan terhadap "
            "empat metode topic modeling, yaitu Latent Dirichlet "
            "Allocation (LDA), Non-negative Matrix Factorization (NMF), "
            "BERTopic, dan Combined Topic Models (CTM). Berdasarkan "
            "hasil evaluasi Topic Coherence dan Topic "
            "Diversity dalam penelitian ini, CTM terpilih "
            "sebagai model dengan hasil terbaik."
        ),
        "model_explanation": (
            "Combined Topic Models (CTM) merupakan metode topic modeling "
            "yang menggabungkan pendekatan neural topic modeling dengan "
            "representasi semantik berbasis embedding. Model ini "
            "memanfaatkan informasi semantik dari dokumen untuk "
            "membantu menemukan topik tersembunyi dalam kumpulan teks. "
            "Setiap topik direpresentasikan melalui kumpulan kata "
            "yang memiliki keterkaitan."
        )
    },

    "dataset_description": (
        "Distress Analysis Interview Corpus (DAIC-WOZ) merupakan dataset "
        "yang berisi wawancara klinis antara partisipan dan pewawancara "
        "virtual bernama Ellie. Dataset ini dikembangkan untuk mendukung "
        "penelitian terkait kondisi kesehatan mental, termasuk depresi, "
        "kecemasan, dan post-traumatic stress disorder (PTSD)."
    ),

    "dataset_usage": (
        "Dalam penelitian ini, data yang digunakan hanya berupa transkrip "
        "teks hasil wawancara dari DAIC-WOZ. Transkrip tersebut berisi "
        "percakapan antara partisipan dan pewawancara virtual. Melalui "
        "data teks ini, proses topic modeling dilakukan untuk menemukan "
        "dan mengeksplorasi berbagai topik yang muncul dalam percakapan."
    )
}


# ==========================================
# 3. LOAD TOPIC RESULTS
# ==========================================

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Topic results file not found: {DATA_PATH}"
    )

topics_df = pd.read_csv(DATA_PATH)

required_columns = ["Topic_ID", "Top_10_Words"]

for column in required_columns:
    if column not in topics_df.columns:
        raise ValueError(
            f"Required column '{column}' is missing from the CSV."
        )


# ==========================================
# 4. PREPARE TOPIC INFORMATION
# ==========================================

topics = []

for _, row in topics_df.iterrows():

    topic_id = int(row["Topic_ID"])

    topic = {
        "display_name": f"Topic {topic_id}",
        "topic_id": topic_id,
        "top_words": [
            word.strip()
            for word in str(row["Top_10_Words"]).split(",")
            if word.strip()
        ]
    }

    topics.append(topic)


# ==========================================
# 5. COMBINE OVERVIEW DATA
# ==========================================

overview["topics"] = topics
overview["total_topics"] = len(topics)


# ==========================================
# 6. EXPORT TO JSON
# ==========================================

with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
    json.dump(
        overview,
        file,
        indent=4,
        ensure_ascii=False
    )

print("Overview data generated successfully!")
print(f"Total topics: {len(topics)}")
print(f"Output file: {OUTPUT_PATH}")
