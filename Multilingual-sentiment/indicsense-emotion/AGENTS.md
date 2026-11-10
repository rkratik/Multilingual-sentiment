Project: IndicSense — Hinglish emotion detection

Summary
- Task: emotion detection for Hinglish text. This project covers only the emotion classification part (NOT sentiment).
- Target labels (6 classes used for training/evaluation): happiness, anger, sadness, fear, surprise, disgust.

Data files (location: data/raw/)
- emotion_train_ter.csv — training data. Note: some tweet_ids that occur in the test set also appear here; ALWAYS remove any test tweet_ids from this train file before training or producing processed train artifacts.
- emotion_test_ter.csv — official test data used for evaluation.
- emotion_gold_9class.jsonl — additional human-labelled test-only data. This file contains 9-class labels; use only the subset labels Joy, Anger, Sadness, Fear, Surprise for evaluation if needed. NEVER use this file for training — it is strictly test-only.
- normalization_pairs.json — pairs of (input, normalized) text for Hinglish normalization. This file contains normalization examples only and does not have emotion labels; use it for preprocessing/normalization augmentation but do not treat it as labeled emotion data.
- data/unused/ — ignore everything under this directory. These files are not part of the active dataset and should not be used for training or evaluation.

Processing and outputs
- Processed dataset artifacts (tokenized, cleaned, splits, features, etc.) should be written to data/processed/.
- Keep code that implements preprocessing, training, and evaluation in src/.
- Save models, checkpoints, and related artifacts in models/.

Important rules and notes for agents/workers
1. Deduplicate train/test: before creating any processed train split, remove any examples from emotion_train_ter.csv whose tweet_id appears in emotion_test_ter.csv. This is required to avoid leakage.
2. Do not train on emotion_gold_9class.jsonl. It is test-only and must never be used to update model weights or tune hyperparameters on the training path.
3. When using normalization_pairs.json for data augmentation or normalization, treat it as label-free; if you synthesize labels afterwards, make the provenance explicit and document the steps.
4. Do not use files from data/unused/ for experiments, model selection, or evaluation unless explicitly instructed and documented.
5. Keep processed artifacts and models out of data/raw/ — raw data must remain immutable.

Directory summary
- data/raw/ — immutable original inputs (train/test/gold/normalization). Do not overwrite.
- data/processed/ — derived and reproducible artifacts created by preprocessing scripts.
- src/ — code for preprocessing, training, evaluation, utilities.
- models/ — trained model artifacts, checkpoints, exports.

Contact / provenance
- If you modify how labels map between sources (for example mapping Joy -> happiness), document the mapping in a README or a mapping file under data/processed/ so results remain reproducible.
