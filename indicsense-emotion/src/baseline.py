import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)


def build_pipeline():
    word_vec = ('word', TfidfVectorizer(analyzer='word', ngram_range=(1,2), max_features=200000))
    char_vec = ('char', TfidfVectorizer(analyzer='char', ngram_range=(2,5), max_features=200000))
    feats = FeatureUnion([word_vec, char_vec])
    clf = LogisticRegression(class_weight='balanced', solver='saga', max_iter=2000, n_jobs=-1)
    pipe = Pipeline([('feats', feats), ('clf', clf)])
    return pipe


def plot_confusion(cm, labels, outpath, title='Confusion matrix'):
    fig, ax = plt.subplots(figsize=(8,6))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(cm.shape[1]), yticks=np.arange(cm.shape[0]), xticklabels=labels, yticklabels=labels, title=title)
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
    fmt = 'd'
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(int(cm[i, j]), fmt), ha='center', va='center', color='white' if cm[i, j] > thresh else 'black')
    fig.tight_layout()
    fig.savefig(outpath)
    plt.close(fig)


def run():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    proc = os.path.join(root, 'data', 'processed')
    models_dir = os.path.join(root, 'models')
    ensure_dir(models_dir)

    train = pd.read_csv(os.path.join(proc, 'train.csv'), dtype=str)
    test = pd.read_csv(os.path.join(proc, 'test.csv'), dtype=str)
    gold = pd.read_csv(os.path.join(proc, 'gold_5class.csv'), dtype=str)

    # drop NA rows
    train = train.dropna(subset=['tweet','label'])
    test = test.dropna(subset=['tweet','label'])
    gold = gold.dropna(subset=['text','label'])

    X_train = train['tweet'].astype(str).values
    y_train = train['label'].astype(str).values
    X_test = test['tweet'].astype(str).values
    y_test = test['label'].astype(str).values

    # gold has columns tweet_id, text, label per previous script
    X_gold = gold['text'].astype(str).values
    y_gold = gold['label'].astype(str).values

    pipe = build_pipeline()
    print('Training classifier...')
    pipe.fit(X_train, y_train)

    # predict on test
    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='macro')
    print('\nTest results:')
    print(f'Accuracy: {acc:.4f}, Macro-F1: {f1:.4f}')
    print(classification_report(y_test, y_pred, digits=4))

    labels = sorted(list(set(y_train)))
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    plot_confusion(cm, labels, os.path.join(models_dir, 'confusion_test.png'), title='Confusion matrix - test')

    # evaluate on gold (5 classes). Only evaluate labels present in gold
    y_gold_pred = pipe.predict(X_gold)
    accg = accuracy_score(y_gold, y_gold_pred)
    f1g = f1_score(y_gold, y_gold_pred, average='macro')
    print('\nGold results:')
    print(f'Accuracy: {accg:.4f}, Macro-F1: {f1g:.4f}')
    print(classification_report(y_gold, y_gold_pred, digits=4))
    gold_labels = sorted(list(set(y_gold)))
    cmg = confusion_matrix(y_gold, y_gold_pred, labels=gold_labels)
    plot_confusion(cmg, gold_labels, os.path.join(models_dir, 'confusion_gold.png'), title='Confusion matrix - gold')

    # save model
    model_path = os.path.join(models_dir, 'tfidf_logreg.joblib')
    joblib.dump(pipe, model_path)
    print(f'Saved model to {model_path}')


if __name__ == '__main__':
    run()
