"""Load saved sentiment models and predict on arbitrary text. Run as: python -m sentiment.predict"""
import os
import pickle

import torch

from sentiment.data import clean_text
from sentiment.train_lstm import LSTMClassifier, encode

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

LABELS = {0: "Negative", 1: "Positive"}

_tfidf_vectorizer = None
_tfidf_clf = None
_bow_vectorizer = None
_bow_clf = None
_lstm_model = None
_lstm_vocab = None


def _load_tfidf():
    global _tfidf_vectorizer, _tfidf_clf
    if _tfidf_vectorizer is None:
        with open(os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl"), "rb") as f:
            _tfidf_vectorizer = pickle.load(f)
        with open(os.path.join(MODELS_DIR, "lr_tfidf.pkl"), "rb") as f:
            _tfidf_clf = pickle.load(f)
    return _tfidf_vectorizer, _tfidf_clf


def _load_bow():
    global _bow_vectorizer, _bow_clf
    if _bow_vectorizer is None:
        with open(os.path.join(MODELS_DIR, "bow_vectorizer.pkl"), "rb") as f:
            _bow_vectorizer = pickle.load(f)
        with open(os.path.join(MODELS_DIR, "lr_bow.pkl"), "rb") as f:
            _bow_clf = pickle.load(f)
    return _bow_vectorizer, _bow_clf


def _load_lstm():
    global _lstm_model, _lstm_vocab
    if _lstm_model is None:
        with open(os.path.join(MODELS_DIR, "lstm_vocab.pkl"), "rb") as f:
            _lstm_vocab = pickle.load(f)
        _lstm_model = LSTMClassifier(len(_lstm_vocab))
        _lstm_model.load_state_dict(torch.load(os.path.join(MODELS_DIR, "lstm_sentiment.pt"), map_location="cpu"))
        _lstm_model.eval()
    return _lstm_model, _lstm_vocab


def predict_tfidf_lr(raw_text: str):
    vectorizer, clf = _load_tfidf()
    cleaned = clean_text(raw_text)
    X = vectorizer.transform([cleaned])
    label = int(clf.predict(X)[0])
    proba = float(clf.predict_proba(X)[0][label])
    return LABELS[label], proba


def predict_bow_lr(raw_text: str):
    vectorizer, clf = _load_bow()
    cleaned = clean_text(raw_text)
    X = vectorizer.transform([cleaned])
    label = int(clf.predict(X)[0])
    proba = float(clf.predict_proba(X)[0][label])
    return LABELS[label], proba


def predict_lstm(raw_text: str):
    model, vocab = _load_lstm()
    cleaned = clean_text(raw_text)
    ids, length = encode(cleaned, vocab)
    x = torch.tensor([ids], dtype=torch.long)
    lengths = torch.tensor([length], dtype=torch.long)
    with torch.no_grad():
        logit = model(x, lengths)
        prob = torch.sigmoid(logit).item()
    label = 1 if prob > 0.5 else 0
    confidence = prob if label == 1 else 1 - prob
    return LABELS[label], confidence


if __name__ == "__main__":
    sample = "This movie was absolutely wonderful, the acting was superb!"
    print("TF-IDF+LR:", predict_tfidf_lr(sample))
    print("BoW+LR:", predict_bow_lr(sample))
    print("LSTM:", predict_lstm(sample))
