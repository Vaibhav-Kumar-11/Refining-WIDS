"""PCA + t-SNE visualization of the TF-IDF sentiment feature space. Run as: python -m sentiment.visualize"""
import json
import os
import pickle
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

from sentiment.data import load_imdb_subset

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
OUTPUTS_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")

SAMPLE_SIZE = 5000
PCA_COMPONENTS = 50
RANDOM_SEED = 42


def main():
    train_texts, train_labels, test_texts, test_labels = load_imdb_subset()
    all_texts = train_texts + test_texts
    all_labels = train_labels + test_labels

    rng = random.Random(RANDOM_SEED)
    indices = list(range(len(all_texts)))
    rng.shuffle(indices)
    indices = indices[:SAMPLE_SIZE]
    sample_texts = [all_texts[i] for i in indices]
    sample_labels = [all_labels[i] for i in indices]

    with open(os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl"), "rb") as f:
        vectorizer = pickle.load(f)

    X = vectorizer.transform(sample_texts)
    original_dim = X.shape[1]

    pca = PCA(n_components=PCA_COMPONENTS, random_state=RANDOM_SEED)
    X_pca = pca.fit_transform(X.toarray())
    reduction_pct = (1 - PCA_COMPONENTS / original_dim) * 100
    variance_retained = pca.explained_variance_ratio_.sum() * 100

    tsne = TSNE(n_components=2, random_state=RANDOM_SEED, perplexity=30, init="pca")
    X_tsne = tsne.fit_transform(X_pca)

    sil_score = silhouette_score(X_tsne, sample_labels)

    plt.figure(figsize=(8, 6))
    colors = ["#d62728" if lbl == 0 else "#2ca02c" for lbl in sample_labels]
    plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=colors, s=6, alpha=0.6)
    plt.title(f"t-SNE of IMDB sentiment (TF-IDF -> PCA-{PCA_COMPONENTS} -> t-SNE), n={len(sample_texts)}")
    plt.xlabel("t-SNE dim 1")
    plt.ylabel("t-SNE dim 2")
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#2ca02c", markersize=8, label="Positive"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#d62728", markersize=8, label="Negative"),
    ]
    plt.legend(handles=handles)
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    plt.savefig(os.path.join(OUTPUTS_DIR, "pca_tsne.png"), dpi=150, bbox_inches="tight")

    print(f"Original TF-IDF dim: {original_dim}")
    print(f"PCA dim: {PCA_COMPONENTS} ({reduction_pct:.1f}% reduction, {variance_retained:.1f}% variance retained)")
    print(f"Silhouette score (t-SNE, true labels): {sil_score:.4f}")
    print(f"Samples visualized: {len(sample_texts)}")

    metrics_path = os.path.join(OUTPUTS_DIR, "metrics.json")
    existing = {}
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            existing = json.load(f)
    existing["visualization"] = {
        "n_samples": len(sample_texts),
        "original_dim": original_dim,
        "pca_dim": PCA_COMPONENTS,
        "reduction_pct": reduction_pct,
        "variance_retained_pct": variance_retained,
        "silhouette_score": sil_score,
    }
    with open(metrics_path, "w") as f:
        json.dump(existing, f, indent=2)


if __name__ == "__main__":
    main()
