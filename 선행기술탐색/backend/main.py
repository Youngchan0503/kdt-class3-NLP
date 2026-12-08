"""FastAPI backend for Prior-Art Similarity & Technology Domain Analysis Dashboard."""

import json
import os
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
os.environ.setdefault("KERAS_HOME", str(BASE_DIR / ".keras_cache"))

import numpy as np
import tensorflow as tf
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from tensorflow.keras.layers import Dense, Layer
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json

DATA_PATH = BASE_DIR / "data" / "prior_art.json"
TRAIN_CSV_PATH = BASE_DIR / "data" / "train_ideas.csv"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
FRONTEND_DIR = BASE_DIR / "frontend"

STOPWORDS = {
    "하는", "있는", "기반", "시스템", "기술", "플랫폼", "서비스", "솔루션",
    "통해", "위해", "대한", "활용", "자동", "실시간", "분석", "데이터",
    "모델", "방식", "이용", "제공", "지원", "개발", "위한", "및", "등",
    "에서", "으로", "하고", "하여", "한다", "되는", "있는", "주는", "만드는",
}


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


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^가-힣a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def extract_content_tokens(text: str) -> list[str]:
    tokens = clean_text(text).split()
    out = []
    for t in tokens:
        if len(t) >= 2 and t not in STOPWORDS:
            if t not in out:
                out.append(t)
    return out


app = FastAPI(title="선행기술·사업 중복도 탐색 AI 대시보드", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if OUTPUTS_DIR.exists():
    app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")


class AnalyzeRequest(BaseModel):
    idea: str
    top_k: int = 5


# 글로벌 리소스 로드
with open(DATA_PATH, "r", encoding="utf-8") as f:
    PRIOR_ART = json.load(f)

DOC_CORPUS = [
    clean_text(
        f"{item['title']} {item['title']} {' '.join(item['keywords'])} {' '.join(item['keywords'])} {item['summary']}"
    )
    for item in PRIOR_ART
]

TFIDF_VECTORIZER = TfidfVectorizer(
    analyzer="char_wb", ngram_range=(2, 4), min_df=1, sublinear_tf=True
)
PRIOR_TFIDF_MATRIX = TFIDF_VECTORIZER.fit_transform(DOC_CORPUS)

# 딥러닝 모델(BiGRU + Attention) 및 문장 임베딩 추출기 로드
with open(MODELS_DIR / "tokenizer.json", "r", encoding="utf-8") as f:
    TOKENIZER = tokenizer_from_json(f.read())

with open(MODELS_DIR / "label_map.json", "r", encoding="utf-8") as f:
    LABEL_META = json.load(f)

IDX_TO_LABEL = LABEL_META["idx_to_label"]
MAX_LEN = int(LABEL_META["max_len"])

BASE_MODEL = load_model(
    MODELS_DIR / "bigru_attention.keras",
    custom_objects={"BahdanauAttention": BahdanauAttention},
)
INFERENCE_MODEL = Model(
    inputs=BASE_MODEL.input,
    outputs=[
        BASE_MODEL.output,
        BASE_MODEL.get_layer("attention_layer").output[0],  # sentence context embedding
        BASE_MODEL.get_layer("attention_layer").output[1],  # attention weights
    ],
)

# 선행기술 DB 전체의 BiGRU 문장 임베딩 미리 계산 + Mean-Centering(이방성 완화)
PRIOR_SEQS = pad_sequences(
    TOKENIZER.texts_to_sequences(DOC_CORPUS), maxlen=MAX_LEN, padding="post"
)
_, RAW_PRIOR_EMBEDDINGS, _ = INFERENCE_MODEL.predict(PRIOR_SEQS, verbose=0)
EMB_MEAN = np.mean(RAW_PRIOR_EMBEDDINGS, axis=0, keepdims=True)
PRIOR_EMBEDDINGS = RAW_PRIOR_EMBEDDINGS - EMB_MEAN

# 한국어 조사/OOV 대응용 Char N-gram TF-IDF + LogisticRegression 분류기 (앙상블용)
import csv as _csv
_train_texts, _train_y = [], []
_label_to_idx = {lbl: int(i) for i, lbl in IDX_TO_LABEL.items()}
if TRAIN_CSV_PATH.exists():
    with open(TRAIN_CSV_PATH, "r", encoding="utf-8") as _f:
        for _row in _csv.DictReader(_f):
            _dom = _row["domain"].strip()
            if _dom in _label_to_idx:
                _train_texts.append(clean_text(_row["text"]))
                _train_y.append(_label_to_idx[_dom])
CLF_TFIDF = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True)
CLF_LR = LogisticRegression(max_iter=1000, C=2.0, random_state=42)
CLF_LR.fit(CLF_TFIDF.fit_transform(_train_texts), _train_y)


@app.get("/")
def serve_dashboard():
    return FileResponse(str(FRONTEND_DIR / "index.html"))


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "prior_art_count": len(PRIOR_ART),
        "domains": list(IDX_TO_LABEL.values()),
    }


@app.get("/api/overview")
def overview():
    metrics = {}
    metrics_path = MODELS_DIR / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)

    domain_counts = {}
    for item in PRIOR_ART:
        d = item["domain"]
        domain_counts[d] = domain_counts.get(d, 0) + 1

    return {
        "total_prior_art": len(PRIOR_ART),
        "domain_counts": domain_counts,
        "metrics": metrics,
        "sample_ideas": [
            "인공지능 기반 당뇨병 발병 예측 모델과 건강 검진 데이터 분석 시스템",
            "태양광 발전소의 실시간 출력 모니터링 및 고장 진단 인공지능 시스템",
            "양자내성암호 PQC 기술을 적용한 생체인식 출입통제 데이터베이스 보안 장치",
            "2차 전지용 리튬 이차전지 전극 생산 및 불량 검사 자동화 시스템",
            "건물 내부를 자율주행하며 물품을 배송하는 로봇 제어 및 경로 배차 시스템",
        ],
    }


@app.post("/api/analyze")
def analyze_idea(req: AnalyzeRequest):
    raw_idea = req.idea.strip()
    if not raw_idea:
        return {"error": "아이디어 문장을 입력해 주세요."}

    cleaned = clean_text(raw_idea)
    tokens = cleaned.split()[:MAX_LEN]
    seq = pad_sequences(
        TOKENIZER.texts_to_sequences([cleaned]), maxlen=MAX_LEN, padding="post"
    )

    probs, query_emb, attn_weights = INFERENCE_MODEL.predict(seq, verbose=0)
    dl_probs = probs[0]

    # OOV(<OOV>=1) 비율 계산: 한국어 조사 변형/신조어가 많으면 Char N-gram TF-IDF 앙상블 비중을 높임
    seq_nonzero = [int(t) for t in seq[0] if t != 0]
    in_vocab_count = sum(1 for t in seq_nonzero if t != 1)
    in_vocab_ratio = (in_vocab_count / len(seq_nonzero)) if seq_nonzero else 0.0

    tfidf_probs = CLF_LR.predict_proba(CLF_TFIDF.transform([cleaned]))[0]
    dl_weight = 0.45 * in_vocab_ratio
    probs_1d = dl_weight * dl_probs + (1.0 - dl_weight) * tfidf_probs

    pred_idx = int(np.argmax(probs_1d))
    predicted_domain = IDX_TO_LABEL[str(pred_idx)]
    confidence = float(probs_1d[pred_idx])

    domain_probs = [
        {"domain": IDX_TO_LABEL[str(i)], "prob": round(float(probs_1d[i]) * 100, 1)}
        for i in range(len(probs_1d))
    ]
    domain_probs.sort(key=lambda x: x["prob"], reverse=True)

    # 토큰별 Attention 가중치 정규화 (하이라이트용)
    raw_w = attn_weights[0][: len(tokens)]
    w_sum = float(np.sum(raw_w))
    norm_w = (raw_w / w_sum) if w_sum > 0 else raw_w
    token_attentions = [
        {"token": tok, "weight": round(float(w), 4)}
        for tok, w in zip(tokens, norm_w)
    ]
    top_clues = sorted(token_attentions, key=lambda x: x["weight"], reverse=True)[:5]

    # 하이브리드 유사도 계산: TF-IDF(문자 n-gram) + Mean-Centered BiGRU 임베딩 (OOV 비율 보정)
    q_tfidf = TFIDF_VECTORIZER.transform([cleaned])
    tfidf_sims = cosine_similarity(q_tfidf, PRIOR_TFIDF_MATRIX)[0]

    centered_q_emb = query_emb - EMB_MEAN
    neural_sims = cosine_similarity(centered_q_emb, PRIOR_EMBEDDINGS)[0]
    neural_sims = np.clip(neural_sims, 0.0, 1.0) * in_vocab_ratio

    neural_weight = 0.25 * in_vocab_ratio
    hybrid_sims = (1.0 - neural_weight) * tfidf_sims + neural_weight * neural_sims

    top_k = max(1, min(req.top_k, 10))
    ranked_indices = np.argsort(hybrid_sims)[::-1]

    idea_tokens = extract_content_tokens(raw_idea)
    matches = []
    for idx in ranked_indices[:top_k]:
        doc = PRIOR_ART[int(idx)]
        doc_text_lower = clean_text(
            f"{doc['title']} {doc['summary']} {' '.join(doc['keywords'])}"
        )
        overlap = [
            t for t in idea_tokens
            if t in doc_text_lower or (len(t) >= 2 and t[:2] in doc_text_lower)
        ]
        diff = [t for t in idea_tokens if t not in overlap]

        matches.append(
            {
                "id": doc["id"],
                "title": doc["title"],
                "domain": doc["domain"],
                "cpc": doc.get("cpc", ""),
                "org": doc["org"],
                "year": doc["year"],
                "summary": doc["summary"],
                "keywords": doc["keywords"],
                "hybrid_score": round(float(hybrid_sims[idx]) * 100, 1),
                "tfidf_score": round(float(tfidf_sims[idx]) * 100, 1),
                "neural_score": round(float(neural_sims[idx]) * 100, 1),
                "overlap_keywords": overlap[:6],
                "diff_keywords": diff[:6],
            }
        )

    top1_score = float(hybrid_sims[ranked_indices[0]])
    similar_count = int(np.sum(hybrid_sims >= 0.15))

    if top1_score >= 0.25:
        risk_level = "높음"
        risk_desc = "핵심 기술 요소가 기존 선행기술과 상당 부분 중복됩니다. 차별화 포인트 보강이 필요합니다."
    elif top1_score >= 0.15:
        risk_level = "보통"
        risk_desc = "유사 영역의 선행기술이 존재합니다. 적용 대상이나 세부 구현 방식으로 차별화할 수 있습니다."
    else:
        risk_level = "낮음"
        risk_desc = "기존 DB 내 직접 중복되는 선행기술이 적어 신규성이 높은 아이디어로 판단됩니다."

    return {
        "idea": raw_idea,
        "predicted_domain": predicted_domain,
        "confidence": round(confidence * 100, 1),
        "domain_probs": domain_probs,
        "risk_level": risk_level,
        "risk_desc": risk_desc,
        "top1_similarity": round(top1_score * 100, 1),
        "similar_count": similar_count,
        "token_attentions": token_attentions,
        "top_clues": top_clues,
        "matches": matches,
    }
