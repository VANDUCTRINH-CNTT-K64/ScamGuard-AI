"""Run inference with a fine-tuned PhoBERT classifier."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LABELS = ["legitimate", "phishing", "scam_loan", "promotion"]


class FraudDetector:
    def __init__(self, model_path: str | Path, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def predict(self, text: str) -> dict:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=256,
        ).to(self.device)
        probabilities = self.model(**inputs).logits.softmax(dim=-1)[0]
        label_id = int(probabilities.argmax())
        return {
            "label": self.model.config.id2label.get(label_id, LABELS[label_id]),
            "confidence": float(probabilities[label_id]),
            "scores": {
                self.model.config.id2label.get(i, LABELS[i]): float(p)
                for i, p in enumerate(probabilities)
            },
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify a Vietnamese message")
    parser.add_argument("model", help="Path to saved Hugging Face model")
    parser.add_argument("text", help="Message to classify")
    args = parser.parse_args()
    print(FraudDetector(args.model).predict(args.text))


if __name__ == "__main__":
    main()
