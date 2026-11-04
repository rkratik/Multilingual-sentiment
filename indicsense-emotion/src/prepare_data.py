import os
import csv
import json
from collections import Counter

import pandas as pd


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def load_csv(path):
    return pd.read_csv(path, dtype=str)


def onehot_to_label(df):
    df = df.copy()
    label_cols = ['anger', 'disgust', 'fear', 'happiness', 'sadness', 'surprise']
    def row_label(r):
        for c in label_cols:
            val = r.get(c)
            if pd.isna(val):
                continue
            try:
                v = int(float(val))
            except Exception:
                v = 1 if str(val).strip().lower() in ('1', 'true', 'yes') else 0
            if v == 1:
                return c
        return None

    df['label'] = df.apply(row_label, axis=1)
    return df


def main():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    raw = os.path.join(root, 'data', 'raw')
    out = os.path.join(root, 'data', 'processed')
    ensure_dir(out)

    train_path = os.path.join(raw, 'emotion_train_ter.csv')
    test_path = os.path.join(raw, 'emotion_test_ter.csv')
    gold_path = os.path.join(raw, 'emotion_gold_9class.jsonl')

    train = load_csv(train_path)
    test = load_csv(test_path)

    # Ensure tweet_id is string
    train['tweet_id'] = train['tweet_id'].astype(str)
    test['tweet_id'] = test['tweet_id'].astype(str)

    # Use 'tweet' column as the text field; create a normalized key for comparisons
    if 'tweet' not in train.columns or 'tweet' not in test.columns:
        raise ValueError("Expected 'tweet' column in train and test CSVs")

    def normalize_text(s):
        if pd.isna(s):
            return ''
        return str(s).strip().lower()

    train['_tweet_key'] = train['tweet'].apply(normalize_text)
    test['_tweet_key'] = test['tweet'].apply(normalize_text)

    print(f"Initial counts -> train: {len(train)}, test: {len(test)}")

    # 1. Remove train rows whose tweet_id OR tweet text appears in test
    test_ids = set(test['tweet_id'].unique())
    test_texts = set(test['_tweet_key'].unique())
    before = len(train)
    train = train[~(train['tweet_id'].isin(test_ids) | train['_tweet_key'].isin(test_texts))].copy()
    after = len(train)
    print(f"Removed {before-after} rows from train matching test by tweet_id or text")

    # 2/3. Remove duplicate texts inside train and inside test (keep first occurrence)
    before = len(train)
    train = train.drop_duplicates(subset=['_tweet_key'], keep='first').copy()
    print(f"Removed {before - len(train)} duplicate texts from train (kept first)")
    before = len(test)
    test = test.drop_duplicates(subset=['_tweet_key'], keep='first').copy()
    print(f"Removed {before - len(test)} duplicate texts from test (kept first)")

    # 4. Drop any text in train that has conflicting labels across duplicates.
    # Since we deduplicated by _tweet_key keeping first, we need to detect keys that had >1 distinct labels in original train.
    # Re-load original train to check conflicts (before dedup and removals by test)
    full_train = load_csv(train_path)
    full_train['tweet_id'] = full_train['tweet_id'].astype(str)
    full_train['_tweet_key'] = full_train['tweet'].apply(normalize_text)
    # convert one-hot to label for conflict detection
    full_train = onehot_to_label(full_train)
    # find keys with >1 labels
    label_groups = full_train.groupby('_tweet_key')['label'].nunique()
    conflict_keys = set(label_groups[label_groups > 1].index.tolist())
    before = len(train)
    train = train[~train['_tweet_key'].isin(conflict_keys)].copy()
    print(f"Removed {before - len(train)} rows from train due to conflicting labels across duplicates")

    # 3. Convert 6 one-hot columns into a single label column
    label_cols = ['anger', 'disgust', 'fear', 'happiness', 'sadness', 'surprise']
    for col in label_cols:
        if col not in train.columns and col not in test.columns:
            raise ValueError(f"Expected column {col} in train/test CSVs")

    # convert one-hot to label using top-level helper
    train = onehot_to_label(train)
    test = onehot_to_label(test)

    # Print counts after processing but before final save
    print('\nFinal counts before save:')
    print(f"train rows: {len(train)}")
    print(f"test rows: {len(test)}")

    # 5. Print class counts for train and test
    print('\nTrain label counts:')
    print(train['label'].fillna('UNKNOWN').value_counts())
    print('\nTest label counts:')
    print(test['label'].fillna('UNKNOWN').value_counts())

    # 6. Save to requested filenames with only tweet_id, tweet, label
    train_out = os.path.join(out, 'train.csv')
    test_out = os.path.join(out, 'test.csv')
    train[['tweet_id', 'tweet', 'label']].to_csv(train_out, index=False)
    test[['tweet_id', 'tweet', 'label']].to_csv(test_out, index=False)
    print(f"Saved processed train to {train_out} and test to {test_out}")

    # 5. Process gold 9class -> keep subset, lowercase, map Joy->happiness
    keep = {'Joy': 'happiness', 'Anger': 'anger', 'Sadness': 'sadness', 'Fear': 'fear', 'Surprise': 'surprise'}
    gold_out = os.path.join(out, 'gold_5class.csv')
    rows = []
    if os.path.exists(gold_path):
        with open(gold_path, 'r', encoding='utf8') as fh:
            for line in fh:
                obj = json.loads(line)
                label = obj.get('label') or obj.get('emotion') or obj.get('gold_label')
                if label is None:
                    continue
                if label not in keep:
                    continue
                mapped = keep[label]
                text = obj.get('text') or obj.get('tweet') or obj.get('tweet_text') or obj.get('content')
                tid = obj.get('tweet_id') or obj.get('id')
                rows.append({'tweet_id': tid, 'text': text, 'label': mapped})
    else:
        print(f"Warning: gold file not found at {gold_path}")

    # save gold
    pd.DataFrame(rows).to_csv(gold_out, index=False)
    print(f"Saved processed gold to {gold_out} with {len(rows)} rows")


if __name__ == '__main__':
    main()
