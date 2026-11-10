"""Load and run the dummy mBERT / IndicBERT emotion models."""

import argparse
import json
from pathlib import Path

LABELS = ["happiness", "anger", "sadness", "fear", "surprise", "disgust"]
MODELS = ("mbert", "indicbert")


def model_dir(name):
    root = Path(__file__).resolve().parents[1]
    return root / "models" / "dummy" / name


class DummyEmotionModel:
    def __init__(self, name, device=None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if name not in MODELS:
            raise ValueError(f"Unknown model '{name}'. Choose from {list(MODELS)}")
        self.name = name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        path = model_dir(name)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(path)
            .to(self.device)
            .eval()
        )

    def predict(self, texts, max_length=64):
        import torch

        if isinstance(texts, str):
            texts = [texts]
        encoded = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            logits = self.model(**encoded).logits
        probs = torch.softmax(logits, dim=-1)
        confidence, indices = probs.max(dim=-1)
        return [
            {
                "text": text,
                "label": LABELS[index],
                "confidence": float(score),
                "probs": {
                    label: float(p)
                    for label, p in zip(LABELS, row.cpu().tolist())
                },
            }
            for text, index, score, row in zip(
                texts, indices.cpu().tolist(), confidence.cpu().tolist(), probs
            )
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(MODELS) + ["both"], default="both")
    parser.add_argument("--text", nargs="+", required=True)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    names = MODELS if args.model == "both" else (args.model,)
    results = {}
    for name in names:
        clf = DummyEmotionModel(name, device=args.device)
        results[name] = clf.predict(args.text, max_length=args.max_length)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
