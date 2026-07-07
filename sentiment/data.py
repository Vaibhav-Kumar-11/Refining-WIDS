"""Load, clean, and subsample the IMDB sentiment dataset (Week 1 style preprocessing)."""
import os
import re
import random

import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from datasets import load_dataset

RANDOM_SEED = 42
TRAIN_SIZE = 8000
TEST_SIZE = 2000

CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
CACHE_PATH = os.path.join(CACHE_DIR, "imdb_subset.csv")

_lemmatizer = WordNetLemmatizer()
_stopwords = set(stopwords.words("english"))
_html_tag_re = re.compile(r"<[^>]+>")
_non_alpha_re = re.compile(r"[^a-zA-Z\s]")


def clean_text(text: str) -> str:
    text = _html_tag_re.sub(" ", text)
    text = text.lower()
    text = _non_alpha_re.sub(" ", text)
    tokens = word_tokenize(text)
    tokens = [_lemmatizer.lemmatize(t) for t in tokens if t not in _stopwords and len(t) > 1]
    return " ".join(tokens)


def _balanced_subsample(dataset, n_per_class, seed=RANDOM_SEED):
    rng = random.Random(seed)
    by_label = {0: [], 1: []}
    for idx, label in enumerate(dataset["label"]):
        by_label[label].append(idx)
    chosen = []
    for label, idxs in by_label.items():
        rng.shuffle(idxs)
        chosen.extend(idxs[:n_per_class])
    rng.shuffle(chosen)
    return dataset.select(chosen)


def load_imdb_subset(force_rebuild: bool = False):
    """Returns (train_texts, train_labels, test_texts, test_labels): cleaned, balanced IMDB subsample."""
    if not force_rebuild and os.path.exists(CACHE_PATH):
        df = pd.read_csv(CACHE_PATH)
        train_df = df[df["split"] == "train"]
        test_df = df[df["split"] == "test"]
        return (
            train_df["text"].tolist(),
            train_df["label"].tolist(),
            test_df["text"].tolist(),
            test_df["label"].tolist(),
        )

    raw = load_dataset("imdb")
    train = _balanced_subsample(raw["train"], TRAIN_SIZE // 2)
    test = _balanced_subsample(raw["test"], TEST_SIZE // 2)

    train_texts = [clean_text(t) for t in train["text"]]
    test_texts = [clean_text(t) for t in test["text"]]
    train_labels = list(train["label"])
    test_labels = list(test["label"])

    os.makedirs(CACHE_DIR, exist_ok=True)
    out = pd.DataFrame(
        {
            "text": train_texts + test_texts,
            "label": train_labels + test_labels,
            "split": ["train"] * len(train_texts) + ["test"] * len(test_texts),
        }
    )
    out.to_csv(CACHE_PATH, index=False)

    return train_texts, train_labels, test_texts, test_labels


if __name__ == "__main__":
    tr_x, tr_y, te_x, te_y = load_imdb_subset()
    print(f"Train: {len(tr_x)} samples ({sum(tr_y)} positive)")
    print(f"Test: {len(te_x)} samples ({sum(te_y)} positive)")
    print("Sample cleaned review:", tr_x[0][:200])
