# Dummy emotion dataset

Synthetic, hand-written examples used only to smoke-test the mBERT/IndicBERT
pipeline described in `../../PSEUDOCODE.md`. These rows are **not real
annotations** and must never be used for training the real model, model
selection, or reported evaluation.

Generated reproducibly by:

```
python src/make_dummy_data.py
```

Files:

| File | Rows | Per class |
|---|---|---|
| `dummy_train.csv` | 48 | 8 |
| `dummy_dev.csv` | 12 | 2 |
| `dummy_test.csv` | 12 | 2 |

Schema: `id, text, label, language_label`

- `label` ∈ happiness, anger, sadness, fear, surprise, disgust
- `language_label` ∈ Hinglish, Hindi, Bengali, Tamil, Telugu (metadata only)
- UTF-8 encoded
- Deterministic stratified split (`seed=42`) so all six classes appear in
  every split.

Use these files to verify data loading, tokenization, the training loop, and
inference. Swap the paths in the pseudocode for `data/processed/train.csv`,
`data/processed/test.csv`, and `data/processed/gold_5class.csv` for real runs.
