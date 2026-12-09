"""Inference and routing module for agency and department prediction."""

import os
os.environ["USE_TF"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import re
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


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


def summarize_complaint(text: str, max_chars: int = 160) -> str:
    """Create a concise summary by stripping boilerplate greetings and keeping key sentences."""
    cleaned = clean_question_text(text)
    if not cleaned:
        return ""
    # Split into sentences and drop pure greeting/closing boilerplate
    sentences = [s.strip() for s in re.split(r"(?<=[.?!])\s+", cleaned) if s.strip()]
    filtered = [
        s for s in sentences
        if not re.match(r"^(안녕하십니까|안녕하세요|수고\s*많으십니다|감사합니다|노고에\s*감사)", s)
    ]
    core = " ".join(filtered) if filtered else cleaned
    if len(core) <= max_chars:
        return core
    return core[: max_chars - 3].rstrip() + "..."


class _BertHead:
    """Wrapper for a saved sequence classification model and its label list."""

    def __init__(self, model_dir: Path, device: torch.device):
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, local_files_only=True
        ).to(device)
        self.model.eval()
        self.labels = json.loads((model_dir / "labels.json").read_text(encoding="utf-8"))
        self.device = device

    def predict_top_k(self, text: str, top_k: int = 3, max_len: int = 256) -> list[tuple[str, float]]:
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=max_len,
            padding="max_length",
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = self.model(
                input_ids=enc["input_ids"].to(self.device),
                attention_mask=enc["attention_mask"].to(self.device),
            ).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
        k = min(top_k, len(self.labels))
        top_idx = np.argsort(probs)[::-1][:k]
        return [(self.labels[i], float(probs[i])) for i in top_idx]


class ComplaintRouter:
    """Predicts agency (5-class), department (56-class), routing action, and summary."""

    def __init__(self, models_dir: Path | None = None):
        if models_dir is None:
            models_dir = Path(__file__).resolve().parent.parent / "models"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.agency_head = _BertHead(models_dir / "agency_bert", self.device)
        self.dept_head = _BertHead(models_dir / "department_bert", self.device)

    def route(self, query: str, dept_threshold: float = 0.5) -> dict:
        cleaned = clean_question_text(query)
        agency_top3 = self.agency_head.predict_top_k(cleaned, top_k=3)
        dept_top3 = self.dept_head.predict_top_k(cleaned, top_k=3)

        top_agency, agency_conf = agency_top3[0]
        top_dept, dept_conf = dept_top3[0]
        action = "직통 연결" if dept_conf >= dept_threshold else "후보 부서 되묻기 (Top-3 확인)"

        return {
            "cleaned_text": cleaned,
            "summary": summarize_complaint(query),
            "agency": {
                "top1": top_agency,
                "confidence": round(agency_conf * 100, 1),
                "top3": [(name, round(p * 100, 1)) for name, p in agency_top3],
            },
            "department": {
                "top1": top_dept,
                "confidence": round(dept_conf * 100, 1),
                "top3": [(name, round(p * 100, 1)) for name, p in dept_top3],
            },
            "routing_action": action,
        }
