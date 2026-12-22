# Modul inferensi mandiri untuk deployment model final CombinedTM (MPNet, K=13, min_df=8, seed=42)
import json
import random
import re
from pathlib import Path

import joblib
import nltk
import numpy as np
import torch
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from contextualized_topic_models.models.ctm import CombinedTM
from contextualized_topic_models.utils.data_preparation import TopicModelDataPreparation


def _to_numpy(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)

def _ensure_nltk():
    import tempfile

    tmp_nltk = Path(tempfile.gettempdir()) / "nltk_data"
    if str(tmp_nltk) not in nltk.data.path:
        nltk.data.path.append(str(tmp_nltk))

    required = [
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
        ("corpora/stopwords", "stopwords"),
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
    ]
    for path, pkg in required:
        try:
            nltk.data.find(path)
        except LookupError:
            ok = nltk.download(pkg, quiet=True)
            if not ok:
                tmp_nltk.mkdir(parents=True, exist_ok=True)
                nltk.download(pkg, download_dir=str(tmp_nltk), quiet=True)


def _wn_pos(tag: str) -> str:
    if tag.startswith("J"):
        return wordnet.ADJ
    if tag.startswith("V"):
        return wordnet.VERB
    if tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


class CTMDeploymentPredictor:
    def __init__(self, deploy_dir, device=None):
        _ensure_nltk()
        self.deploy_dir = Path(deploy_dir)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.config = json.loads((self.deploy_dir / "deployment_config.json").read_text(encoding="utf-8"))
        self.vectorizer = joblib.load(self.deploy_dir / "vectorizer.joblib")
        self.id2token = joblib.load(self.deploy_dir / "id2token.joblib")
        self.topic_word_probs = np.load(self.deploy_dir / "topic_word_distribution.npy")

        rules = self.config["preprocessing_rules"]
        self.contraction_map = rules["contraction_map"]
        self.keep_short = set(rules["keep_short"])
        self.all_sw = set(ENGLISH_STOP_WORDS) | set(stopwords.words("english")) | set(rules["spoken_stopwords"])
        self.lemmatizer = WordNetLemmatizer()
        self.contr_re = re.compile(
            r"(?<!\w)("
            + "|".join(re.escape(k) for k in sorted(self.contraction_map, key=len, reverse=True))
            + r")(?!\w)"
        )

        # Muat Sentence Transformer backbone
        self.st_model = SentenceTransformer(self.config["hf_embedding_model"], device=self.device)

        # Inisialisasi arsitektur CombinedTM dan muat bobot CPU dengan aman
        p = self.config["params"]
        self.ctm = CombinedTM(
            bow_size=int(self.config["vocab_config"]["vocab_size"]),
            contextual_size=int(self.config["contextual_size"]),
            n_components=int(p["n_components"]),
            model_type=p["model_type"],
            hidden_sizes=tuple(p["hidden_sizes"]),
            activation=p["activation"],
            dropout=float(p["dropout"]),
            learn_priors=bool(p["learn_priors"]),
            batch_size=int(p["batch_size"]),
            lr=float(p["lr"]),
            num_epochs=int(p["num_epochs"]),
            reduce_on_plateau=bool(p["reduce_on_plateau"]),
            num_data_loader_workers=0,
        )
        try:
            state_dict = torch.load(
                self.deploy_dir / "ctm_weights_cpu.pt", map_location=self.device, weights_only=True
            )
        except TypeError:
            state_dict = torch.load(self.deploy_dir / "ctm_weights_cpu.pt", map_location=self.device)

        # Sinkronkan seluruh flag dan tensor device agar aman untuk CPU maupun GPU
        self.ctm.USE_CUDA = str(self.device).startswith("cuda")
        if hasattr(self.ctm, "device"):
            self.ctm.device = torch.device(self.device)

        # Saring key dinamis (misalnya 'topic_word_matrix' hasil forward CTM) sebelum load_state_dict
        model_keys = set(self.ctm.model.state_dict().keys())
        filtered_state = {k: v for k, v in state_dict.items() if k in model_keys}
        missing_keys, _ = self.ctm.model.load_state_dict(filtered_state, strict=False)
        if missing_keys:
            raise RuntimeError(f"Bobot CTM tidak lengkap, missing key(s): {missing_keys}")

        self.ctm.model.to(self.device)
        for attr_name in ("prior_mean", "prior_variance"):
            if hasattr(self.ctm.model, attr_name):
                attr_val = getattr(self.ctm.model, attr_name)
                if isinstance(attr_val, torch.Tensor) and not isinstance(attr_val, torch.nn.Parameter):
                    setattr(self.ctm.model, attr_name, attr_val.to(self.device))
        self.ctm.model.eval()
        if hasattr(self.ctm.model, "beta"):
            self.ctm.model.topic_word_matrix = self.ctm.model.beta
        self.ctm.best_components = torch.tensor(self.topic_word_probs, dtype=torch.float32, device=self.device)

    def clean_raw_for_embedding(self, text: str) -> str:
        t = str(text).lower()
        t = re.sub(r"<[^>]+>|\[[^\]]+\]", " ", t)
        t = re.sub(r"\b(scrubbed_entry|xxx)\b", " ", t)
        t = re.sub(r"\b([a-z])(?:_([a-z]))+\b", lambda m: m.group(0).replace("_", ""), t)
        t = re.sub(r"\b(uh+|um+|hmm+|hm+|erm+|er+|ah+|mm+|mhm)\b", " ", t)
        t = re.sub(r"\s+", " ", t).strip()
        return t

    def span_to_bow(self, span_text: str) -> str:
        text = self.contr_re.sub(lambda m: self.contraction_map[m.group(1)], span_text.lower())
        text = re.sub(r"\b([a-z]+)n't\b", r"\1 not", text)
        text = re.sub(r"\b([a-z]+)'re\b", r"\1 are", text)
        text = re.sub(r"\b([a-z]+)'ve\b", r"\1 have", text)
        text = re.sub(r"\b([a-z]+)'ll\b", r"\1 will", text)
        text = re.sub(r"\b([a-z]+)'d\b", r"\1 would", text)
        text = re.sub(r"\b([a-z]+)'m\b", r"\1 am", text)
        text = re.sub(r"\b([a-z]+)'s\b", r"\1", text)
        text = re.sub(r"[^a-z\s]", " ", text)
        tokens = [t for t in text.split() if t]
        if not tokens:
            return ""
        out = []
        for tok, tag in nltk.pos_tag(tokens):
            if tok in self.all_sw:
                continue
            lemma = self.lemmatizer.lemmatize(tok, _wn_pos(tag))
            if lemma in self.all_sw:
                continue
            if len(lemma) < 3 and lemma not in self.keep_short:
                continue
            out.append(lemma)
        return " ".join(out)

    def segment_text(self, clean_emb_text: str):
        scfg = self.config["segment_config"]
        win = int(scfg["window_words"])
        ovl = int(scfg["overlap_words"])
        min_bow = int(scfg["min_bow_words"])
        step = max(1, win - ovl)

        words = clean_emb_text.split()
        if not words:
            return []

        segments = []
        for start in range(0, len(words), step):
            end = start + win
            span_words = words[start:end]
            if not span_words:
                break
            emb_span = " ".join(span_words)
            bow_span = self.span_to_bow(emb_span)
            if len(bow_span.split()) >= min_bow:
                segments.append((emb_span, bow_span))
            if end >= len(words):
                break

        if not segments:
            emb_span = " ".join(words)
            segments.append((emb_span, self.span_to_bow(emb_span)))
        return segments

    def predict_text(self, text: str, already_cleaned: bool = False, n_samples: int = 20, seed: int = 42) -> dict:
        clean_emb = text.strip() if already_cleaned else self.clean_raw_for_embedding(text)
        segments = self.segment_text(clean_emb)
        if not segments:
            raise ValueError("Teks terlalu pendek atau kosong setelah pembersihan.")

        emb_spans = [s[0] for s in segments]
        bow_spans = [s[1] for s in segments]

        embs = self.st_model.encode(
            emb_spans,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=32,
        ).astype(np.float32)
        X_bow = self.vectorizer.transform(bow_spans)
        ds = TopicModelDataPreparation().load(embs, X_bow, self.id2token)

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        seg_thetas = _to_numpy(self.ctm.get_doc_topic_distribution(ds, n_samples=n_samples)).astype(np.float32)
        if seg_thetas.ndim == 1:
            seg_thetas = seg_thetas.reshape(1, -1)
        doc_theta = seg_thetas.mean(axis=0)
        dom_idx = int(np.argmax(doc_theta))

        top_order = np.argsort(doc_theta)[::-1]
        ranked_topics = [
            {
                "topic_id": int(i + 1),
                "probability": float(doc_theta[i]),
                "top_words": self.config["topics"][i]["top_words"],
            }
            for i in top_order
        ]

        return {
            "num_segments": len(segments),
            "dominant_topic": dom_idx + 1,
            "dominant_score": float(doc_theta[dom_idx]),
            "dominant_top_words": self.config["topics"][dom_idx]["top_words"],
            "topic_probabilities": {f"Topic_{i + 1}": float(doc_theta[i]) for i in range(len(doc_theta))},
            "ranked_topics": ranked_topics,
        }
