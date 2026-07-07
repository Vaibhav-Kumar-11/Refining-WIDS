"""Run the full sentiment pipeline end-to-end: data -> classical models -> LSTM -> visualization.
Run as: python run_all.py
"""
from sentiment import train_classical, train_lstm, visualize


def main():
    print("=== Training TF-IDF/BoW + Logistic Regression ===")
    train_classical.main()
    print("\n=== Training LSTM ===")
    train_lstm.main()
    print("\n=== PCA + t-SNE visualization ===")
    visualize.main()
    print("\nAll done. See outputs/metrics.json and outputs/pca_tsne.png")


if __name__ == "__main__":
    main()
