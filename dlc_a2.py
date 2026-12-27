"""Shared code for DLC Assignment 2: models, encoders and scoring helpers.

Used by the notebooks and by predict.py, so a saved checkpoint is always
rebuilt with exactly the same class definitions.
"""
import random
import re

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

PAD, UNK = 0, 1


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------- URLs ----------
def normalise_url(url):
    """Lower-case and strip the scheme, a leading 'www.' and a trailing '/'."""
    u = str(url).strip().lower()
    u = re.sub(r"^https?://", "", u)
    u = re.sub(r"^www\.", "", u)
    return u.rstrip("/")


def build_char_vocab(urls):
    chars = sorted(set("".join(urls)))
    return {c: i + 2 for i, c in enumerate(chars)}          # 0 = padding, 1 = unknown


def encode_urls(urls, vocab, max_len):
    out = np.zeros((len(urls), max_len), dtype=np.int64)
    for r, u in enumerate(urls):
        ids = [vocab.get(c, UNK) for c in str(u)[:max_len]]
        out[r, :len(ids)] = ids
    return out


class CharCNN(nn.Module):
    """Embedding(V, 32) -> Conv1d(k=5, 128) -> ReLU -> global max pool -> dropout -> Linear -> 1 logit."""

    def __init__(self, vocab_size, emb=32, filters=128, kernel=5, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=PAD)
        self.conv = nn.Conv1d(emb, filters, kernel_size=kernel)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(filters, 1)

    def forward(self, x):                      # x: (batch, L) character indices
        h = self.emb(x).transpose(1, 2)        # (batch, emb, L)
        h = torch.relu(self.conv(h))           # (batch, filters, L - kernel + 1)
        h = h.max(dim=2).values                # global max pooling over positions
        return self.out(self.drop(h)).squeeze(1)


# ---------- HDFS event sequences ----------
def parse_events(text):
    """'[E5,E22,E5]' or 'E5 E22 E5' -> ['E5', 'E22', 'E5']."""
    return re.findall(r"E\d+", str(text))


def build_event_vocab(sequences):
    events = sorted({e for s in sequences for e in s}, key=lambda e: int(e[1:]))
    return {e: i + 2 for i, e in enumerate(events)}         # 0 = padding, 1 = unknown


def encode_events(sequences, vocab, max_len):
    out = np.zeros((len(sequences), max_len), dtype=np.int64)
    lengths = np.zeros(len(sequences), dtype=np.int64)
    for r, s in enumerate(sequences):
        ids = [vocab.get(e, UNK) for e in s[:max_len]]
        out[r, :len(ids)] = ids
        lengths[r] = max(len(ids), 1)          # an empty sequence is scored as one padding step
    return out, lengths


class LogRNN(nn.Module):
    """Embedding(E, 16) -> one LSTM layer (64 units, packed) -> last hidden state -> Linear -> 1 logit."""

    def __init__(self, n_events, emb=16, hidden=64):
        super().__init__()
        self.emb = nn.Embedding(n_events, emb, padding_idx=PAD)
        self.rnn = nn.LSTM(emb, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(self.emb(x), lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.rnn(packed)           # h: (1, batch, hidden) = state after the last real event
        return self.out(h[-1]).squeeze(1)


# ---------- scoring ----------
@torch.no_grad()
def predict_scores(model, *arrays, batch=2048):
    """Sigmoid scores in [0, 1] for numpy inputs, in batches."""
    model.eval()
    out = []
    for i in range(0, len(arrays[0]), batch):
        parts = [torch.from_numpy(a[i:i + batch]) for a in arrays]
        out.append(torch.sigmoid(model(*parts)).numpy())
    return np.concatenate(out) if out else np.zeros(0)
