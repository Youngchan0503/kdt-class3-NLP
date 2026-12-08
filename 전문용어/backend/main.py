import json
import os
import re
from pathlib import Path
from typing import List

BASE_DIR = Path(__file__).resolve().parent.parent
os.environ.setdefault("KERAS_HOME", str(BASE_DIR / ".keras_cache"))

import numpy as np
import tensorflow as tf
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from tensorflow.keras.layers import Dense, Layer
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json

GLOSSARY_PATH = BASE_DIR / "data" / "econ_terms.json"
MODELS_DIR = BASE_DIR / "models"


@tf.keras.utils.register_keras_serializable()
class BahdanauAttention(Layer):
    def __init__(self, units: int = 32, **kwargs):
        super().__init__(**kwargs)
        self.supports_masking = True
        self.units = units
        self.W = Dense(units)
        self.V = Dense(1)

    def call(self, inputs, mask=None):
        score = tf.nn.tanh(self.W(inputs))
        logits = tf.squeeze(self.V(score), axis=-1)
        if mask is not None:
            mask_float = tf.cast(mask, tf.float32)
            logits += (1.0 - mask_float) * -1e9
        weights = tf.nn.softmax(logits, axis=-1)
        context = tf.reduce_sum(inputs * tf.expand_dims(weights, -1), axis=1)
        return context, weights

    def compute_mask(self, inputs, mask=None):
        return None

    def get_config(self):
        config = super().get_config()
        config.update({"units": self.units})
        return config


app = FastAPI(title="경제 뉴스 전문용어 해설 AI API", version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def clean_text(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", str(text))
    text = text.lower()
    text = re.sub(r"[^가-힣a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# 1. 용어 사전 및 TF-IDF 문맥 매칭기 초기화
with open(GLOSSARY_PATH, "r", encoding="utf-8") as f:
    GLOSSARY = json.load(f)

GLOSSARY_DOCS = [
    clean_text(
        f"{item['term']} {' '.join(item.get('aliases', []))} "
        f"{item['short_desc']} {item['detail_desc']} {' '.join(item.get('context_keywords', []))}"
    )
    for item in GLOSSARY
]
TERM_TFIDF = TfidfVectorizer(ngram_range=(1, 2))
GLOSSARY_MATRIX = TERM_TFIDF.fit_transform(GLOSSARY_DOCS)

# 2. 학습된 BiGRU + Attention 모델 로드
with open(MODELS_DIR / "tokenizer.json", "r", encoding="utf-8") as f:
    TOKENIZER = tokenizer_from_json(f.read())
with open(MODELS_DIR / "label_map.json", "r", encoding="utf-8") as f:
    LABEL_META = json.load(f)

IDX_TO_LABEL = LABEL_META["idx_to_label"]
MAX_LEN = int(LABEL_META["max_len"])

TRAINED_MODEL = load_model(
    MODELS_DIR / "bigru_attention.keras",
    custom_objects={"BahdanauAttention": BahdanauAttention},
)
ATTN_EXTRACTOR = Model(
    inputs=TRAINED_MODEL.input,
    outputs=[TRAINED_MODEL.output, TRAINED_MODEL.get_layer("attention_layer").output[1]],
)


class AnalyzeRequest(BaseModel):
    text: str


class AttentionClue(BaseModel):
    word: str
    weight: float


class TermResult(BaseModel):
    term: str
    matched_words: List[str]
    category: str
    short_desc: str
    detail_desc: str
    count: int
    context_score: float
    matched_context: List[str]


class AnalyzeResponse(BaseModel):
    cleaned_length: int
    predicted_category: str
    category_confidence: float
    attention_clues: List[AttentionClue]
    total_found: int
    terms: List[TermResult]


def predict_category_and_attention(cleaned: str):
    tokens = cleaned.split()[:MAX_LEN]
    if not tokens:
        return "미분류", 0.0, []

    seq = pad_sequences(TOKENIZER.texts_to_sequences([cleaned]), maxlen=MAX_LEN, padding="post")
    probs, weights = ATTN_EXTRACTOR.predict(seq, verbose=0)

    pred_idx = int(np.argmax(probs[0]))
    pred_label = IDX_TO_LABEL[str(pred_idx)]
    confidence = round(float(probs[0][pred_idx]) * 100, 1)

    token_weights = weights[0][: len(tokens)]
    top_indices = np.argsort(token_weights)[::-1][:5]
    clues = [
        AttentionClue(word=tokens[i], weight=round(float(token_weights[i]), 3))
        for i in top_indices
    ]
    return pred_label, confidence, clues


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "glossary_count": len(GLOSSARY),
        "model_loaded": True,
    }


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze_article(req: AnalyzeRequest):
    cleaned = clean_text(req.text)
    pred_category, confidence, clues = predict_category_and_attention(cleaned)

    # TF-IDF 코사인 유사도로 기사 본문과 각 용어 설명 간 문맥 적합도 계산
    article_vec = TERM_TFIDF.transform([cleaned])
    sim_scores = cosine_similarity(article_vec, GLOSSARY_MATRIX)[0]

    results: list[TermResult] = []
    for idx, entry in enumerate(GLOSSARY):
        candidates = [entry["term"]] + entry.get("aliases", [])
        matched_words: list[str] = []
        total_count = 0

        for word in candidates:
            pattern = re.escape(word.lower())
            hits = re.findall(pattern, cleaned)
            if hits:
                matched_words.append(word)
                total_count += len(hits)

        if total_count > 0:
            matched_context = [
                kw for kw in entry.get("context_keywords", []) if kw.lower() in cleaned
            ]
            # 예측된 기사 분야와 용어 분야가 일치하면 문맥 가산점
            bonus = 0.15 if entry["category"] == pred_category else 0.0
            score = round(min(1.0, float(sim_scores[idx]) + bonus), 3)

            results.append(
                TermResult(
                    term=entry["term"],
                    matched_words=matched_words,
                    category=entry["category"],
                    short_desc=entry["short_desc"],
                    detail_desc=entry["detail_desc"],
                    count=total_count,
                    context_score=score,
                    matched_context=matched_context,
                )
            )

    results.sort(key=lambda x: (x.context_score, x.count), reverse=True)

    return AnalyzeResponse(
        cleaned_length=len(cleaned),
        predicted_category=pred_category,
        category_confidence=confidence,
        attention_clues=clues,
        total_found=len(results),
        terms=results,
    )
