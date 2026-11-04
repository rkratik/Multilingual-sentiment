# mBERT vs IndicBERT — Emotion Detection Pseudocode

Task: 6-class emotion classification for Hinglish / Indic text.
Labels: `happiness, anger, sadness, fear, surprise, disgust`.

This document describes how the same pipeline is run twice, once with
**mBERT** (`bert-base-multilingual-cased`) and once with **IndicBERT**
(`ai4bharat/indic-bert`), so the two can be compared fairly.

---

## 0. Inputs

Real data (from `src/prepare_data.py` / `src/prepare_mixed.py`):

| File | Use |
|---|---|
| `data/processed/train.csv` or `train_mixed.csv` | training (deduplicated against test) |
| `data/processed/test.csv` | held-out test |
| `data/processed/gold_5class.csv` | extra human-labelled test set only |

Dummy data (from `src/make_dummy_data.py`, for smoke tests only):

```
data/dummy/dummy_train.csv   # 48 rows, 8 per class
data/dummy/dummy_dev.csv     # 12 rows, 2 per class
data/dummy/dummy_test.csv    # 12 rows, 2 per class
columns: id, text, label, language_label
```

`label` is already lowercase. `language_label` is metadata only (never a model
input). The dummy set is synthetic and MUST NOT be used to report results.

Label space:

```
LABELS = ["happiness", "anger", "sadness", "fear", "surprise", "disgust"]
label2id = {label: i for i, label in enumerate(LABELS)}
id2label = {i: label for label, i in label2id.items()}
```

---

## 1. Shared preprocessing

```
FUNCTION load_split(path):
    df = read_csv(path, dtype=str)
    df = df.dropna(subset=["text", "label"])
    df = df[df.label in LABELS]
    # optional, label-free normalization from normalization_pairs.json
    IF use_normalization:
        df.text = lookup_normalization(df.text, normalization_pairs.json, fallback=identity)
    RETURN df

FUNCTION build_dataset(df, tokenizer, max_length=128):
    encodings = tokenizer(
        list(df.text),
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )
    dataset = Dataset({
        "input_ids": encodings.input_ids,
        "attention_mask": encodings.attention_mask,
        "labels": [label2id[y] for y in df.label],
    })
    RETURN dataset
```

Notes:
- Lowercasing is skipped — mBERT is the **cased** variant.
- Tweets are short; `max_length` 96–128 is usually enough.
- Normalization is optional and label-free; if used, document that it was
  applied before both models so the comparison stays fair.

---

## 2. Shared fine-tuning algorithm (both models)

```
FUNCTION train(model_id, train_df, dev_df, test_df, gold_df):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        num_labels=len(LABELS),
        id2label=id2label,
        label2id=label2id,
    ).to(device)

    train_ds = build_dataset(train_df, tokenizer)
    dev_ds   = build_dataset(dev_df,   tokenizer)
    test_ds  = build_dataset(test_df,  tokenizer)
    gold_ds  = build_dataset(gold_df,  tokenizer)

    # optional: class-weighted loss for label imbalance
    class_weights = inverse_frequency(train_df.label).to(device)
    loss_fn = CrossEntropyLoss(weight=class_weights)

    optimizer = AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    total_steps = epochs * ceil(len(train_ds) / batch_size)
    scheduler = linear_warmup_decay(optimizer, warmup_ratio=0.1, total_steps)

    best_dev_f1 = -1
    best_checkpoint = None

    FOR epoch IN 1..epochs:
        model.train()
        FOR batch IN DataLoader(train_ds, batch_size, shuffle=True):
            batch = move_to_device(batch)
            logits = model(
                input_ids=batch.input_ids,
                attention_mask=batch.attention_mask,
            ).logits
            loss = loss_fn(logits, batch.labels)
            loss.backward()
            clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        dev_metrics = evaluate(model, dev_ds)
        IF dev_metrics.macro_f1 > best_dev_f1:
            best_dev_f1 = dev_metrics.macro_f1
            best_checkpoint = save(model, tokenizer, f"models/{model_id_slug}/best")

    # reload best checkpoint, then evaluate once on test + gold
    model = load(best_checkpoint)
    test_metrics = evaluate(model, test_ds)
    gold_metrics = evaluate(model, gold_ds)
    RETURN test_metrics, gold_metrics


FUNCTION evaluate(model, dataset):
    model.eval()
    y_true, y_pred = [], []
    WITH torch.no_grad():
        FOR batch IN DataLoader(dataset, batch_size=64):
            logits = model(**move_to_device(batch)).logits
            preds = argmax(softmax(logits, dim=-1), dim=-1)
            y_true.extend(batch.labels.cpu())
            y_pred.extend(preds.cpu())

    RETURN {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "per_class_f1": f1_score(y_true, y_pred, average=None, labels=range(len(LABELS))),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(len(LABELS))),
        "report": classification_report(y_true, y_pred, target_names=LABELS),
    }
```

Recommended defaults: `batch_size=16`, `epochs=3–5`, `lr=2e-5`,
`max_length=128`, `warmup_ratio=0.1`, seed fixed (e.g. 42), mixed precision
(`fp16`/`bf16`) when a GPU is available.

---

## 3. Model A — mBERT

```
FUNCTION run_mbert(train_df, dev_df, test_df, gold_df):
    model_id = "bert-base-multilingual-cased"
    RETURN train(model_id, train_df, dev_df, test_df, gold_df)
```

What happens inside the model:
1. WordPiece tokenizer splits Hinglish/Indic text into subword pieces
   (vocabulary ≈ 119k, 104 languages). Latin-script Hinglish is well covered.
2. 12-layer Transformer encoder produces a contextual `[CLS]` representation.
3. A linear classification head maps the `[CLS]` vector to 6 logits.
4. Softmax gives `P(emotion | text)`; the highest-probability label is returned.

Strengths: handles code-mixed Hinglish and Latin script naturally.
Weakness: Indic-script morphology is less specialized than IndicBERT.

---

## 4. Model B — IndicBERT

```
FUNCTION run_indicbert(train_df, dev_df, test_df, gold_df):
    model_id = "ai4bharat/IndicBERTv2-MLM-only"
    RETURN train(model_id, train_df, dev_df, test_df, gold_df)
```

What happens inside the model:
1. Indic tokenizer (250k vocabulary) trained on 12 Indic languages; strong
   coverage of Devanagari, Bengali, Tamil, Telugu, etc.
2. 278M-parameter BERT-style encoder produces contextual token embeddings.
3. The same 6-way classification head + softmax is attached and fine-tuned.

Practical notes:
- The original v1 checkpoint `ai4bharat/indic-bert` is a gated repo on the Hub;
  this project uses the publicly downloadable `ai4bharat/IndicBERTv2-MLM-only`.
- Native-script text usually benefits most from IndicBERT.
- Pure Latin-script Hinglish is weaker because pretraining is mostly native
  script; mitigate with `normalization_pairs.json` (transliteration/normalization)
  applied identically before both models, or report a language-wise breakdown.
- Verify the tokenizer emits useful pieces for Latin tokens before training.

---

## 5. Inference (identical for both)

```
FUNCTION predict(text, model, tokenizer):
    inputs = tokenizer(
        text, truncation=True, padding=True,
        max_length=128, return_tensors="pt",
    ).to(device)
    WITH torch.no_grad():
        logits = model(**inputs).logits
    probs = softmax(logits, dim=-1)[0]
    label = id2label[argmax(probs).item()]
    RETURN label, probs
```

---

## 6. Fair comparison driver

```
FUNCTION main():
    train_df, dev_df, test_df, gold_df = load_all_splits()
    # guardrails
    ASSERT no overlap(train_df, test_df)          # dedupe by tweet_id/text
    ASSERT gold_df used for evaluation only

    results = {}
    FOR runner IN [run_mbert, run_indicbert]:
        set_seed(42)
        test_metrics, gold_metrics = runner(train_df, dev_df, test_df, gold_df)
        results[runner.name] = {test_metrics, gold_metrics}

    write_csv(results, "models/comparison_mbert_vs_indicbert.csv")
    plot_confusion(results, "models/confusion_mbert.png", "models/confusion_indicbert.png")
    RETURN results
```

Report: accuracy, macro-F1, per-class F1, confusion matrix on `test.csv`
(and separately on `gold_5class.csv`). Compare mBERT vs IndicBERT on the same
splits, same seed, same hyperparameters.

---

## 7. Runnable implementation

The pseudocode above is implemented in `src/train_emotion_dummy.py`:

```
# 1. (re)generate the synthetic splits
python src/make_dummy_data.py

# 2. lightweight baseline (TF-IDF + LogisticRegression)
python src/train_emotion_dummy.py --backend tfidf

# 3. fine-tune mBERT and/or IndicBERT on the dummy splits
python src/train_emotion_dummy.py --backend transformers --models mbert,indicbert \
    --epochs 8 --batch-size 8 --max-length 64 --lr 3e-5
```

If `models/pretrained/{mbert,indicbert}` exist, the script loads those local
checkpoints; otherwise it downloads `MODEL_IDS[name]` from the Hub.

Outputs (under `models/dummy/`):

```
tfidf_logreg.joblib, predictions_tfidf.csv
mbert/ (model + tokenizer),  predictions_mbert.csv
indicbert/ (model + tokenizer), predictions_indicbert.csv
metrics.json  (dev/test accuracy, macro-F1, per-class P/R/F1)
```

Dummy-data smoke-test results (8 epochs, CPU): mBERT test acc 0.50 / macro-F1
0.47; IndicBERT test acc 0.42 / macro-F1 0.35; TF-IDF baseline 0.25 / 0.17.
These numbers are meaningless for the real task — 12 test rows with disjoint
vocabulary — and exist only to prove the pipeline runs end to end.

---

## 8. Guardrails (from AGENTS.md)

1. Remove every train row whose `tweet_id` or normalized text appears in test
   before training (`src/prepare_data.py` already does this).
2. Never train or tune on `emotion_gold_9class.jsonl` / `gold_5class.csv` —
   evaluation only.
3. `normalization_pairs.json` is label-free; document any augmentation.
4. Dummy data (`data/dummy/`) is for smoke tests and pseudocode walkthroughs
   only; never report metrics from it.
