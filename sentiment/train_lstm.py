"""Train and evaluate a PyTorch embedding+LSTM sentiment classifier. Run as: python -m sentiment.train_lstm"""
import json
import os
import pickle
from collections import Counter

import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import Dataset, DataLoader

from sentiment.data import load_imdb_subset

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
OUTPUTS_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")

VOCAB_SIZE = 10000
MAX_LEN = 200
EMBED_DIM = 100
HIDDEN_DIM = 128
BATCH_SIZE = 64
EPOCHS = 6
LR = 1e-3
SEED = 42

PAD_IDX = 0
UNK_IDX = 1


def build_vocab(texts, vocab_size=VOCAB_SIZE):
    counter = Counter()
    for text in texts:
        counter.update(text.split())
    most_common = counter.most_common(vocab_size - 2)
    vocab = {"<pad>": PAD_IDX, "<unk>": UNK_IDX}
    for i, (word, _) in enumerate(most_common, start=2):
        vocab[word] = i
    return vocab


def encode(text, vocab, max_len=MAX_LEN):
    """Returns (padded_ids, true_length) — length lets the LSTM ignore padding via packing."""
    ids = [vocab.get(tok, UNK_IDX) for tok in text.split()[:max_len]]
    length = max(len(ids), 1)
    if len(ids) < max_len:
        ids = ids + [PAD_IDX] * (max_len - len(ids))
    if not ids:
        ids = [PAD_IDX] * max_len
    return ids, length


class SentimentDataset(Dataset):
    def __init__(self, texts, labels, vocab):
        self.encoded = [encode(t, vocab) for t in texts]
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        ids, length = self.encoded[idx]
        return (
            torch.tensor(ids, dtype=torch.long),
            length,
            torch.tensor(self.labels[idx], dtype=torch.float32),
        )


class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=EMBED_DIM, hidden_dim=HIDDEN_DIM):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x, lengths):
        embedded = self.embedding(x)
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        out = self.fc(self.dropout(hidden[-1]))
        return out.squeeze(1)


def main():
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_texts, train_labels, test_texts, test_labels = load_imdb_subset()
    vocab = build_vocab(train_texts)

    train_ds = SentimentDataset(train_texts, train_labels, vocab)
    test_ds = SentimentDataset(test_texts, test_labels, vocab)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

    model = LSTMClassifier(len(vocab)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.BCEWithLogitsLoss()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for x, lengths, y in train_loader:
            x, y = x.to(device), y.to(device)
            lengths = torch.as_tensor(lengths)
            optimizer.zero_grad()
            logits = model(x, lengths)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)
        avg_loss = total_loss / len(train_ds)
        print(f"Epoch {epoch}/{EPOCHS} - loss: {avg_loss:.4f}")

    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, lengths, y in test_loader:
            x = x.to(device)
            lengths = torch.as_tensor(lengths)
            logits = model(x, lengths)
            preds = (torch.sigmoid(logits) > 0.5).long().cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(y.long().tolist())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    print(f"[LSTM] Accuracy: {acc:.4f}  F1: {f1:.4f}")

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(MODELS_DIR, "lstm_sentiment.pt"))
    with open(os.path.join(MODELS_DIR, "lstm_vocab.pkl"), "wb") as f:
        pickle.dump(vocab, f)

    metrics_path = os.path.join(OUTPUTS_DIR, "metrics.json")
    existing = {}
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            existing = json.load(f)
    existing["lstm"] = {"accuracy": acc, "f1": f1, "vocab_size": len(vocab), "epochs": EPOCHS}
    with open(metrics_path, "w") as f:
        json.dump(existing, f, indent=2)

    print("Saved LSTM model + metrics.")


if __name__ == "__main__":
    main()
