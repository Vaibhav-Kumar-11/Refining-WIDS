"""Train and evaluate TF-IDF+LR and BoW+LR sentiment classifiers. Run as: python -m sentiment.train_classical"""
import json
import os
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from sentiment.data import load_imdb_subset

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
OUTPUTS_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")


def train_and_eval(vectorizer, train_texts, train_labels, test_texts, test_labels, name):
    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, train_labels)

    preds = clf.predict(X_test)
    acc = accuracy_score(test_labels, preds)
    f1 = f1_score(test_labels, preds)

    print(f"[{name}] Accuracy: {acc:.4f}  F1: {f1:.4f}  (vocab size: {len(vectorizer.vocabulary_)})")
    return clf, acc, f1


def main():
    train_texts, train_labels, test_texts, test_labels = load_imdb_subset()

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    results = {}

    tfidf_vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    tfidf_clf, tfidf_acc, tfidf_f1 = train_and_eval(
        tfidf_vec, train_texts, train_labels, test_texts, test_labels, "TF-IDF + LR"
    )
    results["tfidf_lr"] = {"accuracy": tfidf_acc, "f1": tfidf_f1, "vocab_size": len(tfidf_vec.vocabulary_)}
    with open(os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl"), "wb") as f:
        pickle.dump(tfidf_vec, f)
    with open(os.path.join(MODELS_DIR, "lr_tfidf.pkl"), "wb") as f:
        pickle.dump(tfidf_clf, f)

    bow_vec = CountVectorizer(max_features=5000, ngram_range=(1, 2))
    bow_clf, bow_acc, bow_f1 = train_and_eval(
        bow_vec, train_texts, train_labels, test_texts, test_labels, "BoW + LR"
    )
    results["bow_lr"] = {"accuracy": bow_acc, "f1": bow_f1, "vocab_size": len(bow_vec.vocabulary_)}
    with open(os.path.join(MODELS_DIR, "bow_vectorizer.pkl"), "wb") as f:
        pickle.dump(bow_vec, f)
    with open(os.path.join(MODELS_DIR, "lr_bow.pkl"), "wb") as f:
        pickle.dump(bow_clf, f)

    metrics_path = os.path.join(OUTPUTS_DIR, "metrics.json")
    existing = {}
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            existing = json.load(f)
    existing.update(results)
    with open(metrics_path, "w") as f:
        json.dump(existing, f, indent=2)

    print("Saved models + metrics to", metrics_path)


if __name__ == "__main__":
    main()
