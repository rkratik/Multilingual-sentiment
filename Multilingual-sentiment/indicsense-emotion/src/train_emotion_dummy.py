"""Train and evaluate an emotion classifier on the synthetic dummy dataset."""

import argparse
import csv
import json
import random
from pathlib import Path

LABELS = ["happiness", "anger", "sadness", "fear", "surprise", "disgust"]
TEXT_COL = "text"
LABEL_COL = "label"

MODEL_IDS = {
    "mbert": "bert-base-multilingual-cased",
    "indicbert": "ai4bharat/IndicBERTv2-MLM-only",
}


def read_split(path):
    with open(path, "r", encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r[TEXT_COL].strip()]
    texts = [r[TEXT_COL].strip() for r in rows]
    labels = [r[LABEL_COL].strip().lower() for r in rows]
    return texts, labels


def set_seed(seed):
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def macro_scores(y_true, y_pred):
    n = len(y_true)
    accuracy = sum(t == p for t, p in zip(y_true, y_pred)) / n
    per_class = {}
    f1s = []
    for label in LABELS:
        tp = sum(t == label and p == label for t, p in zip(y_true, y_pred))
        fp = sum(t != label and p == label for t, p in zip(y_true, y_pred))
        fn = sum(t == label and p != label for t, p in zip(y_true, y_pred))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1}
        f1s.append(f1)
    return {"accuracy": accuracy, "macro_f1": sum(f1s) / len(f1s), "per_class": per_class}


def write_predictions(path, texts, gold, pred, confidence):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["text", "gold", "prediction", "confidence"])
        for row in zip(texts, gold, pred, confidence):
            writer.writerow([row[0], row[1], row[2], f"{row[3]:.4f}"])


def save_result(out_dir, name, metrics):
    path = out_dir / "metrics.json"
    results = {}
    if path.exists():
        with open(path, "r", encoding="utf-8") as fh:
            results = json.load(fh)
    results[name] = metrics
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)


def train_tfidf(data_dir, out_dir):
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion, Pipeline
    from sklearn.linear_model import LogisticRegression

    train_x, train_y = read_split(data_dir / "dummy_train.csv")
    dev_x, dev_y = read_split(data_dir / "dummy_dev.csv")
    test_x, test_y = read_split(data_dir / "dummy_test.csv")

    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=50000)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=50000)),
        ]
    )
    model = Pipeline(
        [
            ("features", features),
            ("clf", LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced")),
        ]
    )
    model.fit(train_x, train_y)

    dev_pred = model.predict(dev_x)
    dev_metrics = macro_scores(dev_y, dev_pred)
    print(f"tfidf dev: acc={dev_metrics['accuracy']:.4f} macro_f1={dev_metrics['macro_f1']:.4f}")

    test_pred = model.predict(test_x)
    proba = model.predict_proba(test_x)
    confidence = [max(row) for row in proba]
    test_metrics = macro_scores(test_y, test_pred)
    print(f"tfidf test: acc={test_metrics['accuracy']:.4f} macro_f1={test_metrics['macro_f1']:.4f}")

    model_path = out_dir / "tfidf_logreg.joblib"
    joblib.dump(model, model_path)
    write_predictions(out_dir / "predictions_tfidf.csv", test_x, test_y, test_pred, confidence)
    save_result(out_dir, "tfidf", {"dev": dev_metrics, "test": test_metrics})
    print(f"saved {model_path}")


def tokenize(texts, tokenizer, max_length):
    encoded = tokenizer(
        texts,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )
    return encoded["input_ids"], encoded["attention_mask"]


def train_transformer(model_id, slug, data_dir, out_dir, epochs, batch_size, max_length, lr, seed):
    import torch
    from torch.optim import AdamW
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_x, train_y = read_split(data_dir / "dummy_train.csv")
    dev_x, dev_y = read_split(data_dir / "dummy_dev.csv")
    test_x, test_y = read_split(data_dir / "dummy_test.csv")

    label2id = {label: i for i, label in enumerate(LABELS)}
    id2label = {i: label for label, i in label2id.items()}

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, num_labels=len(LABELS), id2label=id2label, label2id=label2id
    ).to(device)

    def make_loader(texts, labels, shuffle):
        input_ids, attention_mask = tokenize(texts, tokenizer, max_length)
        labels_t = torch.tensor([label2id[label] for label in labels], dtype=torch.long)
        dataset = TensorDataset(input_ids, attention_mask, labels_t)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

    train_loader = make_loader(train_x, train_y, shuffle=True)
    dev_loader = make_loader(dev_x, dev_y, shuffle=False)
    test_loader = make_loader(test_x, test_y, shuffle=False)

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(1, epochs * len(train_loader))
    warmup_steps = int(0.1 * total_steps)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    def evaluate(loader):
        model.eval()
        gold, pred, conf = [], [], []
        with torch.no_grad():
            for input_ids, attention_mask, labels_t in loader:
                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                probs = torch.softmax(logits, dim=-1)
                values, indices = probs.max(dim=-1)
                pred.extend(id2label[i] for i in indices.cpu().tolist())
                conf.extend(values.cpu().tolist())
                gold.extend(id2label[i] for i in labels_t.tolist())
        return gold, pred, conf, macro_scores(gold, pred)

    best_state = None
    best_dev_f1 = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for input_ids, attention_mask, labels_t in train_loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels_t = labels_t.to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            loss = torch.nn.functional.cross_entropy(logits, labels_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            running_loss += loss.item()
        _, _, _, dev_metrics = evaluate(dev_loader)
        print(
            f"{slug} epoch {epoch}/{epochs} loss={running_loss / len(train_loader):.4f} "
            f"dev_macro_f1={dev_metrics['macro_f1']:.4f}"
        )
        if dev_metrics["macro_f1"] > best_dev_f1:
            best_dev_f1 = dev_metrics["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.to(device)
    _, dev_pred, _, dev_metrics = evaluate(dev_loader)
    test_gold, test_pred, test_conf, test_metrics = evaluate(test_loader)
    print(f"{slug} test: acc={test_metrics['accuracy']:.4f} macro_f1={test_metrics['macro_f1']:.4f}")

    model_dir = out_dir / slug
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    write_predictions(out_dir / f"predictions_{slug}.csv", test_x, test_gold, test_pred, test_conf)
    save_result(out_dir, slug, {"model_id": model_id, "dev": dev_metrics, "test": test_metrics})
    print(f"saved {model_dir}")


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=root / "data" / "dummy")
    parser.add_argument("--out-dir", type=Path, default=root / "models" / "dummy")
    parser.add_argument("--backend", choices=["tfidf", "transformers"], default="tfidf")
    parser.add_argument("--models", default="mbert,indicbert")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.backend == "tfidf":
        train_tfidf(args.data_dir, args.out_dir)
        return

    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        if name not in MODEL_IDS:
            raise ValueError(f"Unknown model '{name}'. Choose from {list(MODEL_IDS)}")
        local_dir = root / "models" / "pretrained" / name
        model_id = str(local_dir) if local_dir.exists() else MODEL_IDS[name]
        train_transformer(
            model_id,
            name,
            args.data_dir,
            args.out_dir,
            args.epochs,
            args.batch_size,
            args.max_length,
            args.lr,
            args.seed,
        )


if __name__ == "__main__":
    main()
