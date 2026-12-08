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
from tensorflow.keras.layers import Bidirectional, Dense, Dropout, Embedding, GRU, Input, Layer
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

# Windows 한글 폰트 설정 (PPT용 그래프 깨짐 방지)
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "econ_sentences.csv"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
MODELS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)

MAX_LEN = 36
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^가-힣a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@tf.keras.utils.register_keras_serializable()
class BahdanauAttention(Layer):
    """문장 내 각 토큰의 중요도(Attention 가중치)를 계산하는 커스텀 레이어"""

    def __init__(self, units: int = 32, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.supports_masking = True
        self.W = Dense(units)
        self.V = Dense(1)

    def call(self, inputs, mask=None):
        # inputs: (batch, seq_len, hidden_dim)
        score = tf.nn.tanh(self.W(inputs))
        logits = tf.squeeze(self.V(score), axis=-1)  # (batch, seq_len)

        if mask is not None:
            mask_float = tf.cast(mask, tf.float32)
            logits += (1.0 - mask_float) * -1e9

        weights = tf.nn.softmax(logits, axis=-1)  # (batch, seq_len)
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

    labels = sorted(df["label"].unique())
    label_to_idx = {label: i for i, label in enumerate(labels)}
    idx_to_label = {str(i): label for i, label in enumerate(labels)}
    df["y"] = df["label"].map(label_to_idx)

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["clean_text"].values,
        df["y"].values,
        test_size=0.2,
        random_state=SEED,
        stratify=df["y"].values,
    )

    print(f"전체 문장: {len(df)} | 학습: {len(X_train_text)} | 테스트: {len(X_test_text)}")
    print("클래스:", label_to_idx)

    # 1. 모델 1: TF-IDF + LogisticRegression (베이스라인)
    tfidf = TfidfVectorizer(ngram_range=(1, 2))
    X_train_tfidf = tfidf.fit_transform(X_train_text)
    X_test_tfidf = tfidf.transform(X_test_text)

    lr_model = LogisticRegression(max_iter=1000, random_state=SEED)
    lr_model.fit(X_train_tfidf, y_train)
    lr_pred = lr_model.predict(X_test_tfidf)
    lr_acc = accuracy_score(y_test, lr_pred)
    print(f"\n[모델 1] TF-IDF + LogisticRegression 테스트 정확도: {lr_acc:.4f}")

    # 2. 모델 2: BiGRU + Attention (Keras Functional API)
    tokenizer = Tokenizer(num_words=6000, oov_token="<OOV>")
    tokenizer.fit_on_texts(X_train_text)
    vocab_size = min(6000, len(tokenizer.word_index) + 1)

    X_train_seq = pad_sequences(tokenizer.texts_to_sequences(X_train_text), maxlen=MAX_LEN, padding="post")
    X_test_seq = pad_sequences(tokenizer.texts_to_sequences(X_test_text), maxlen=MAX_LEN, padding="post")

    inputs = Input(shape=(MAX_LEN,), name="input_tokens")
    x = Embedding(input_dim=vocab_size, output_dim=48, mask_zero=True, name="embedding")(inputs)
    x = Bidirectional(GRU(32, return_sequences=True), name="bigru")(x)
    context, attn_weights = BahdanauAttention(32, name="attention_layer")(x)
    x = Dropout(0.3)(context)
    outputs = Dense(len(labels), activation="softmax", name="category_output")(x)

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
    history = model.fit(
        X_train_seq,
        y_train,
        validation_split=0.15,
        epochs=25,
        batch_size=32,
        class_weight=class_weight,
        callbacks=[early_stop],
        verbose=0,
    )

    test_probs = model.predict(X_test_seq, verbose=0)
    dl_pred = np.argmax(test_probs, axis=1)
    dl_acc = accuracy_score(y_test, dl_pred)

    print(f"[모델 2] BiGRU + Attention 테스트 정확도: {dl_acc:.4f}")
    print("\n[BiGRU + Attention 분류 리포트]")
    print(classification_report(y_test, dl_pred, target_names=labels, digits=4))

    # 모델 & 토크나이저 & 라벨 맵 저장
    model.save(MODELS_DIR / "bigru_attention.keras")
    with open(MODELS_DIR / "tokenizer.json", "w", encoding="utf-8") as f:
        f.write(tokenizer.to_json())
    with open(MODELS_DIR / "label_map.json", "w", encoding="utf-8") as f:
        json.dump({"idx_to_label": idx_to_label, "max_len": MAX_LEN}, f, ensure_ascii=False, indent=2)

    # 3. PPT용 시각화 1: 모델 정확도 비교
    fig, ax = plt.subplots(figsize=(6, 4))
    names = ["TF-IDF + LogReg", "BiGRU + Attention"]
    accs = [lr_acc * 100, dl_acc * 100]
    bars = ax.bar(names, accs, color=["#64748b", "#2563eb"], width=0.5)
    ax.set_ylim(0, 110)
    ax.set_ylabel("테스트 정확도 (%)")
    ax.set_title("경제 기사 분야 분류 모델 성능 비교")
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, acc + 2, f"{acc:.1f}%", ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "model_comparison.png", dpi=150)
    plt.close()

    # 4. PPT용 시각화 2: Confusion Matrix
    cm = confusion_matrix(y_test, dl_pred)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=20)
    ax.set_yticklabels(labels)
    ax.set_xlabel("예측 분야")
    ax.set_ylabel("실제 분야")
    ax.set_title("BiGRU + Attention 혼동 행렬")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    # 5. PPT용 시각화 3: Attention 가중치 예시
    attn_extractor = Model(
        inputs=model.input,
        outputs=[model.output, model.get_layer("attention_layer").output[1]],
    )
    sample_sentence = "국채와 회사채 간 신용 스프레드가 확대되며 비우량 기업의 자금 조달이 어려워졌다"
    cleaned_sample = clean_text(sample_sentence)
    tokens = cleaned_sample.split()[:MAX_LEN]
    seq = pad_sequences(tokenizer.texts_to_sequences([cleaned_sample]), maxlen=MAX_LEN, padding="post")
    probs, weights = attn_extractor.predict(seq, verbose=0)
    pred_label = idx_to_label[str(int(np.argmax(probs[0])))]
    token_weights = weights[0][: len(tokens)]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(len(tokens)), token_weights, color="#2563eb")
    ax.set_xticks(range(len(tokens)))
    ax.set_xticklabels(tokens, rotation=30, ha="right")
    ax.set_ylabel("Attention 가중치")
    ax.set_title(f"Attention 근거 단어 시각화 (예측 분야: {pred_label})")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "attention_example.png", dpi=150)
    plt.close()

    top_idx = np.argsort(token_weights)[::-1][:3]
    top_words = [(tokens[i], round(float(token_weights[i]), 3)) for i in top_idx]
    print(f"\n[Attention 예시] 문장: {sample_sentence}")
    print(f"예측 분야: {pred_label} | 핵심 단서 Top-3: {top_words}")
    print(f"PPT용 그래프 저장 완료: {OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
