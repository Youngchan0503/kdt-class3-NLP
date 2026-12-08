"""Train TF-IDF baseline & BiGRU + BahdanauAttention for 5-domain prior-art classification & retrieval."""

import json
import os
import re
from pathlib import Path

os.environ.setdefault("KERAS_HOME", str(Path(__file__).resolve().parent / ".keras_cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.layers import (
    Bidirectional,
    Dense,
    Dropout,
    Embedding,
    GlobalAveragePooling1D,
    GRU,
    Input,
    Layer,
    LayerNormalization,
    MultiHeadAttention,
)
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "train_ideas.csv"
PRIOR_ART_PATH = BASE_DIR / "data" / "prior_art.json"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
MODELS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)

MAX_LEN = 32
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^가-힣a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@tf.keras.utils.register_keras_serializable()
class BahdanauAttention(Layer):
    """문장 내 핵심 기술 단서에 가중치를 부여하는 Bahdanau Attention 레이어"""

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


def main():
    df = pd.read_csv(DATA_PATH)
    df["clean_text"] = df["text"].apply(clean_text)

    labels = sorted(df["domain"].unique())
    label_to_idx = {label: i for i, label in enumerate(labels)}
    idx_to_label = {str(i): label for i, label in enumerate(labels)}
    df["y"] = df["domain"].map(label_to_idx)

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["clean_text"].values,
        df["y"].values,
        test_size=0.2,
        random_state=SEED,
        stratify=df["y"].values,
    )

    print(f"전체 학습 코퍼스: {len(df)} | 학습: {len(X_train_text)} | 테스트: {len(X_test_text)}")
    print("기술 분야 클래스:", label_to_idx)

    # 1. 베이스라인 모델: TF-IDF (단어 + 문자 n-gram) + LogisticRegression
    tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2)
    X_train_tfidf = tfidf.fit_transform(X_train_text)
    X_test_tfidf = tfidf.transform(X_test_text)

    lr_model = LogisticRegression(max_iter=1000, C=2.0, random_state=SEED)
    lr_model.fit(X_train_tfidf, y_train)
    lr_pred = lr_model.predict(X_test_tfidf)
    lr_acc = float(accuracy_score(y_test, lr_pred))
    print(f"\n[모델 1] TF-IDF + LogisticRegression 테스트 정확도: {lr_acc:.4f}")

    # 2. 딥러닝 모델: BiGRU + BahdanauAttention
    tokenizer = Tokenizer(num_words=4000, oov_token="<OOV>")
    tokenizer.fit_on_texts(X_train_text)
    vocab_size = min(4000, len(tokenizer.word_index) + 1)

    X_train_seq = pad_sequences(tokenizer.texts_to_sequences(X_train_text), maxlen=MAX_LEN, padding="post")
    X_test_seq = pad_sequences(tokenizer.texts_to_sequences(X_test_text), maxlen=MAX_LEN, padding="post")

    inputs = Input(shape=(MAX_LEN,), name="input_tokens")
    x = Embedding(input_dim=vocab_size, output_dim=48, mask_zero=True, name="embedding")(inputs)
    x = Bidirectional(GRU(32, return_sequences=True), name="bigru")(x)
    context, attn_weights = BahdanauAttention(32, name="attention_layer")(x)
    x = Dropout(0.3)(context)
    outputs = Dense(len(labels), activation="softmax", name="domain_output")(x)

    model = Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=2e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    class_weight = {int(i): float(w) for i, w in enumerate(weights)}

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=6, restore_best_weights=True
    )
    model.fit(
        X_train_seq,
        y_train,
        validation_split=0.15,
        epochs=35,
        batch_size=32,
        class_weight=class_weight,
        callbacks=[early_stop],
        verbose=0,
    )

    test_probs = model.predict(X_test_seq, verbose=0)
    dl_pred = np.argmax(test_probs, axis=1)
    dl_acc = float(accuracy_score(y_test, dl_pred))

    print(f"[모델 2] BiGRU + Attention 테스트 정확도: {dl_acc:.4f}")
    report_dict = classification_report(
        y_test, dl_pred, target_names=labels, digits=4, output_dict=True
    )
    print("\n[BiGRU + Attention 분류 리포트]")
    print(classification_report(y_test, dl_pred, target_names=labels, digits=4))

    # 3. 딥러닝 모델 3: Transformer Encoder (MultiHeadAttention + Residual + FFN)
    tr_inputs = Input(shape=(MAX_LEN,), name="tr_input_tokens")
    token_emb = Embedding(input_dim=vocab_size, output_dim=48, name="tr_token_emb")(tr_inputs)
    positions = tf.range(start=0, limit=MAX_LEN, delta=1)
    pos_emb = Embedding(input_dim=MAX_LEN, output_dim=48, name="tr_pos_emb")(positions)
    tr_x = token_emb + pos_emb

    attn_out = MultiHeadAttention(num_heads=4, key_dim=16, name="mha")(tr_x, tr_x)
    attn_out = Dropout(0.2)(attn_out)
    tr_x = LayerNormalization(epsilon=1e-6)(tr_x + attn_out)

    ffn_out = Dense(64, activation="relu")(tr_x)
    ffn_out = Dense(48)(ffn_out)
    ffn_out = Dropout(0.2)(ffn_out)
    tr_x = LayerNormalization(epsilon=1e-6)(tr_x + ffn_out)

    tr_x = GlobalAveragePooling1D()(tr_x)
    tr_x = Dropout(0.3)(tr_x)
    tr_outputs = Dense(len(labels), activation="softmax", name="tr_domain_output")(tr_x)

    tr_model = Model(inputs=tr_inputs, outputs=tr_outputs)
    tr_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=2e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    tr_early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=6, restore_best_weights=True
    )
    tr_model.fit(
        X_train_seq,
        y_train,
        validation_split=0.15,
        epochs=35,
        batch_size=32,
        class_weight=class_weight,
        callbacks=[tr_early_stop],
        verbose=0,
    )
    tr_probs = tr_model.predict(X_test_seq, verbose=0)
    tr_pred = np.argmax(tr_probs, axis=1)
    tr_acc = float(accuracy_score(y_test, tr_pred))
    print(f"[모델 3] Transformer Encoder 테스트 정확도: {tr_acc:.4f}")

    # 모델 & 토크나이저 & 라벨 맵 저장
    model.save(MODELS_DIR / "bigru_attention.keras")
    with open(MODELS_DIR / "tokenizer.json", "w", encoding="utf-8") as f:
        f.write(tokenizer.to_json())
    with open(MODELS_DIR / "label_map.json", "w", encoding="utf-8") as f:
        json.dump({"idx_to_label": idx_to_label, "max_len": MAX_LEN}, f, ensure_ascii=False, indent=2)

    cm = confusion_matrix(y_test, dl_pred)
    metrics_payload = {
        "total_train_samples": int(len(df)),
        "train_split": int(len(X_train_text)),
        "test_split": int(len(X_test_text)),
        "tfidf_accuracy": round(lr_acc, 4),
        "bigru_attention_accuracy": round(dl_acc, 4),
        "transformer_accuracy": round(tr_acc, 4),
        "labels": labels,
        "confusion_matrix": cm.tolist(),
        "per_class_f1": {
            lbl: round(float(report_dict[lbl]["f1-score"]), 4) for lbl in labels
        },
    }
    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, ensure_ascii=False, indent=2)

    # PPT 차트 1: 3종 모델 성능 비교
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    names = [
        "TF-IDF + LogReg\n(Char N-gram)",
        "BiGRU + Attention\n(순환신경망 + 어텐션)",
        "Transformer Encoder\n(MultiHeadAttention)",
    ]
    accs = [lr_acc * 100, dl_acc * 100, tr_acc * 100]
    bars = ax.bar(names, accs, color=["#64748b", "#2563eb", "#7c3aed"], width=0.5)
    ax.set_ylim(0, 114)
    ax.set_ylabel("테스트 정확도 (%)")
    ax.set_title("KIPRIS 2025 실제 특허 6대 CPC 분야 3종 모델 비교")
    for bar, acc in zip(bars, accs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            acc + 2.5,
            f"{acc:.1f}%",
            ha="center",
            fontsize=11,
            fontweight="bold",
        )
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "model_comparison.png", dpi=160)
    plt.close(fig)

    # PPT 차트 2: 혼동 행렬
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("예측 분야")
    ax.set_ylabel("실제 분야")
    ax.set_title("BiGRU + Attention 혼동 행렬 (KIPRIS 6대 CPC 분야)")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
                fontweight="bold",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    # PPT 차트 3: Attention 예시 시각화
    attn_model = Model(
        inputs=model.input,
        outputs=[model.output, model.get_layer("attention_layer").output[1]],
    )
    sample_sent = "인공지능 알고리즘 기반 당뇨병 발병 예측 모델 학습 및 건강 검진 데이터 분석 장치"
    sample_clean = clean_text(sample_sent)
    sample_tokens = sample_clean.split()[:MAX_LEN]
    sample_seq = pad_sequences(tokenizer.texts_to_sequences([sample_clean]), maxlen=MAX_LEN, padding="post")
    pred_prob, weights = attn_model.predict(sample_seq, verbose=0)
    pred_label = idx_to_label[str(int(np.argmax(pred_prob[0])))]
    token_weights = weights[0][: len(sample_tokens)]
    if token_weights.sum() > 0:
        token_weights = token_weights / token_weights.sum()

    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    y_pos = np.arange(len(sample_tokens))
    colors = ["#2563eb" if w >= np.percentile(token_weights, 70) else "#94a3b8" for w in token_weights]
    ax.barh(y_pos, token_weights, color=colors)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sample_tokens)
    ax.invert_yaxis()
    ax.set_xlabel("Attention 가중치 (핵심 기술 단서 집중도)")
    ax.set_title(f"예시 아이디어 Attention 분석 -> 예측 분야: {pred_label} ({pred_prob[0].max()*100:.1f}%)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "attention_example.png", dpi=160)
    plt.close(fig)

    top3 = sorted(zip(sample_tokens, token_weights), key=lambda x: x[1], reverse=True)[:3]
    print(f"\n[Attention 예시] 문장: {sample_sent}")
    print(f"예측 분야: {pred_label} | 핵심 기술 단서 Top-3: {[(w, round(float(s), 3)) for w, s in top3]}")

    # PPT 차트 4: 선행기술 DB 분야 분포
    with open(PRIOR_ART_PATH, "r", encoding="utf-8") as f:
        prior_art = json.load(f)
    dom_counts = pd.Series([p["domain"] for p in prior_art]).value_counts().reindex(labels, fill_value=0)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    bars = ax.bar(dom_counts.index, dom_counts.values, color="#0ea5e9", width=0.55)
    ax.set_ylabel("등록 선행기술 건수")
    ax.set_title(f"선행기술 DB 기술 분야 분포 (총 {len(prior_art)}건)")
    ax.set_ylim(0, max(dom_counts.values) * 1.25)
    plt.xticks(rotation=15)
    for bar, v in zip(bars, dom_counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.4, f"{v}건", ha="center", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "domain_distribution.png", dpi=160)
    plt.close(fig)

    print(f"PPT용 그래프 4종 저장 완료: {OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
