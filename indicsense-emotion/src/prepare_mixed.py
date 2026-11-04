import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


RAW = Path("data/raw")
PROC = Path("data/processed")
PROC.mkdir(parents=True, exist_ok=True)

KEEP = {"joy": "happiness", "anger": "anger", "sadness": "sadness", "fear": "fear", "surprise": "surprise"}


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
    return rows


def filter_and_map(rows):
    out = []
    for r in rows:
        lab = r.get("label")
        if lab is None:
            continue
        lab_l = lab.lower()
        if lab_l not in KEEP:
            continue
        norm = KEEP[lab_l]
        out.append({
            "id": r.get("id"),
            "text": r.get("text"),
            "label": norm,
            "language_label": r.get("language_label"),
        })
    return out


def write_csv(path, rows, columns):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (r.get(k) if r.get(k) is not None else "") for k in columns})


def load_processed_train(path):
    # expects CSV with tweet column; rename to text
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            text = r.get("tweet") or r.get("text")
            label = r.get("label")
            rows.append({"text": text, "label": label, "source": "ter"})
    return rows


def counts_by(rows, key):
    c = Counter()
    for r in rows:
        c[r.get(key)] += 1
    return c


def main():
    full_path = RAW / "emotion_full_silver.jsonl"
    dev_path = RAW / "emotion_dev.jsonl"
    gold_path = RAW / "emotion_gold_9class.jsonl"

    full = filter_and_map(read_jsonl(full_path))
    dev = filter_and_map(read_jsonl(dev_path))
    gold = filter_and_map(read_jsonl(gold_path))

    # build set of normalized texts from gold: lowercased and stripped
    gold_texts = set()
    for r in gold:
        t = r.get("text")
        if t is None:
            continue
        gold_texts.add(t.lower().strip())

    def remove_if_in_gold(rows):
        out = []
        removed = 0
        for r in rows:
            t = r.get("text")
            if t is None:
                continue
            if t.lower().strip() in gold_texts:
                removed += 1
            else:
                out.append(r)
        return out, removed

    full_f, rem_full = remove_if_in_gold(full)
    dev_f, rem_dev = remove_if_in_gold(dev)
    print(f"Removed {rem_full} from full and {rem_dev} from dev due to overlap with gold")

    # Save gold and dev with columns id, text, label, language_label
    gold_out_path = PROC / "gold_5class.csv"
    dev_out_path = PROC / "dev_5class.csv"
    write_csv(gold_out_path, gold, ["id", "text", "label", "language_label"])
    write_csv(dev_out_path, dev_f, ["id", "text", "label", "language_label"])

    # Build train_mixed
    proc_train = PROC / "train.csv"
    if not proc_train.exists():
        raise SystemExit(f"Expected processed train at {proc_train} but it does not exist")
    ter_rows = load_processed_train(proc_train)

    full_rows_for_train = []
    for r in full_f:
        full_rows_for_train.append({"text": r.get("text"), "label": r.get("label"), "source": "full"})

    train_mixed = ter_rows + full_rows_for_train
    train_mixed_path = PROC / "train_mixed.csv"
    write_csv(train_mixed_path, train_mixed, ["text", "label", "source"])

    # Print class counts and language_label counts for each saved file, and counts by source for train_mixed
    def print_stats(rows, name):
        print(f"Stats for {name}:")
        print(" class counts:", counts_by(rows, "label"))
        if any(r.get("language_label") is not None for r in rows):
            print(" language_label counts:", counts_by(rows, "language_label"))

    print_stats(gold, "gold_5class.csv")
    print_stats(dev_f, "dev_5class.csv")

    # read train_mixed back for counts by source
    print("Stats for train_mixed.csv:")
    print(" class counts:", counts_by(train_mixed, "label"))
    print(" source counts:", counts_by(train_mixed, "source"))


if __name__ == "__main__":
    main()
