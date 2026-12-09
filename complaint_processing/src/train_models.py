"""Train and save agency (5-class) and department (56-class) klue/bert-base classifiers."""

import os
os.environ["USE_TF"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import copy
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

SEED = 42
MODEL_NAME = "klue/bert-base"
MAX_LEN = 256
BATCH_SIZE = 16
CENTRAL_AGENCIES = {"국토교통부", "고용노동부", "중소벤처기업부", "국립아시아문화전당"}


def clean_question_text(text: str) -> str:
    """Remove form prefixes, anonymization masking, and extra whitespace."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"(?:^|\n)\s*제목\s*:\s*", " ", text)
    text = re.sub(r"(?:^|\n)\s*Q\s*:\s*", " ", text)
    text = re.sub(r"(?:^|\n)\s*고객\s*:\s*", " ", text)
    text = re.sub(r"(?:질의\s*요지|질문)\s*:\s*", " ", text)
    text = re.sub(r"<\s*질의\s*사항\s*>", " ", text)
    text = re.sub(r"[○●▲△■□◆◇※]+", " ", text)
    text = re.sub(r"(?:^|\s)ㅇ\s+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


class ComplaintDataset(Dataset):
    """PyTorch Dataset for tokenized complaint texts."""

    def __init__(self, texts, labels, tokenizer, max_len: int):
        self.texts = texts.tolist()
        self.labels = labels.tolist()
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def evaluate(model, loader, device):
    """Run inference and return true labels, predicted labels, and probabilities."""
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(batch["label"].numpy())
    probs = np.vstack(all_probs)
    labels = np.concatenate(all_labels)
    preds = probs.argmax(axis=1)
    return labels, preds, probs


def train_and_save(
    df_task: pd.DataFrame,
    target_col: str,
    save_dir: Path,
    tokenizer,
    device: torch.device,
    epochs: int,
    lr: float = 3e-5,
) -> dict:
    """Fine-tune klue/bert-base on df_task[target_col] and save best checkpoint."""
    le = LabelEncoder()
    df_task = df_task.copy()
    df_task["label"] = le.fit_transform(df_task[target_col])
    num_labels = len(le.classes_)

    train_df, valid_df = train_test_split(
        df_task, test_size=0.2, random_state=SEED, stratify=df_task["label"]
    )
    train_df = train_df.reset_index(drop=True)
    valid_df = valid_df.reset_index(drop=True)

    train_loader = DataLoader(
        ComplaintDataset(train_df["clean_text"], train_df["label"], tokenizer, MAX_LEN),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    valid_loader = DataLoader(
        ComplaintDataset(valid_df["clean_text"], valid_df["label"], tokenizer, MAX_LEN),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=num_labels
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_f1 = -1.0
    best_state = None
    best_metrics = {}

    print(
        f"\n=== Training [{target_col}] | Train={len(train_df):,} | Valid={len(valid_df):,} | Classes={num_labels} ==="
    )
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                loss = model(
                    input_ids=input_ids, attention_mask=attention_mask, labels=labels
                ).loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        y_true, y_pred, y_prob = evaluate(model, valid_loader, device)
        acc = accuracy_score(y_true, y_pred)
        mf1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        top3 = top_k_accuracy_score(
            y_true, y_prob, k=min(3, num_labels), labels=np.arange(num_labels)
        )
        elapsed = time.time() - t0
        print(
            f"Epoch {epoch}/{epochs} ({elapsed:.1f}s) | loss={avg_loss:.4f} | acc={acc:.4f} | macro_f1={mf1:.4f} | top3={top3:.4f}"
        )

        if mf1 > best_f1:
            best_f1 = mf1
            best_state = copy.deepcopy(model.state_dict())
            best_metrics = {
                "accuracy": round(float(acc), 4),
                "macro_f1": round(float(mf1), 4),
                "top3_accuracy": round(float(top3), 4),
                "num_classes": int(num_labels),
                "train_size": int(len(train_df)),
                "valid_size": int(len(valid_df)),
            }

    model.load_state_dict(best_state)
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    (save_dir / "labels.json").write_text(
        json.dumps(le.classes_.tolist(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (save_dir / "metrics.json").write_text(
        json.dumps(best_metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved model to {save_dir} | Best metrics: {best_metrics}")
    return best_metrics


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")

    project_root = Path(__file__).resolve().parent.parent
    df = pd.read_csv(project_root / "data" / "processed" / "complaints.csv", low_memory=False)
    df["clean_text"] = df["question_text"].apply(clean_question_text)
    df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # 1) Agency 5-class model (4 central agencies + 지방행정기관)
    df["agency_group"] = df["source"].apply(
        lambda s: s if s in CENTRAL_AGENCIES else "지방행정기관"
    )
    train_and_save(
        df_task=df,
        target_col="agency_group",
        save_dir=project_root / "models" / "agency_bert",
        tokenizer=tokenizer,
        device=device,
        epochs=3,
    )

    # 2) Department 56-class model (MIN_SAMPLES = 30)
    df["consulting_category"] = df["consulting_category"].fillna("").astype(str).str.strip()
    df_valid_dept = df[~df["consulting_category"].isin(["", "-"])].copy()
    vc = df_valid_dept["consulting_category"].value_counts()
    df_dept = df_valid_dept[
        df_valid_dept["consulting_category"].isin(vc[vc >= 30].index)
    ].reset_index(drop=True)

    train_and_save(
        df_task=df_dept,
        target_col="consulting_category",
        save_dir=project_root / "models" / "department_bert",
        tokenizer=tokenizer,
        device=device,
        epochs=5,
    )


if __name__ == "__main__":
    main()
