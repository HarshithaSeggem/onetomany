"""
Dataset utilities.

Put your downloaded Kaggle Shakespeare file (any .txt or .csv) inside a
'data/' folder next to this script. This code will automatically find it.
"""

import os
import glob
import random

import torch
from torch.utils.data import Dataset


def load_local_dataset(data_dir="data", cache_path="data/combined_text.txt"):
    """Finds a .txt or .csv file in data_dir, reads it, and caches plain text."""
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            return f.read()

    candidates = glob.glob(os.path.join(data_dir, "*.txt")) + glob.glob(os.path.join(data_dir, "*.csv"))
    candidates = [c for c in candidates if os.path.abspath(c) != os.path.abspath(cache_path)]

    if not candidates:
        raise FileNotFoundError(
            f"No .txt or .csv file found in '{data_dir}/'. "
            f"Put your unzipped Kaggle dataset file there."
        )

    source_file = max(candidates, key=os.path.getsize)
    print(f"Loading dataset from: {source_file}")

    if source_file.endswith(".csv"):
        import pandas as pd
        df = pd.read_csv(source_file)
        text_col = max(df.columns, key=lambda c: df[c].astype(str).str.len().sum())
        text = "\n".join(df[text_col].astype(str).tolist())
    else:
        with open(source_file, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()

    os.makedirs(data_dir, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        f.write(text)

    return text


class Vocab:
    """Character-level vocabulary with PAD/START/END special tokens."""

    def __init__(self, text):
        chars = sorted(set(text))
        self.specials = ["<PAD>", "<START>", "<END>"]
        self.itos = self.specials + chars
        self.stoi = {ch: i for i, ch in enumerate(self.itos)}
        self.pad = self.stoi["<PAD>"]
        self.start = self.stoi["<START>"]
        self.end = self.stoi["<END>"]

    def encode(self, s):
        return [self.stoi[c] for c in s if c in self.stoi]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids if i not in (self.pad, self.start, self.end))

    def __len__(self):
        return len(self.itos)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write("".join(self.itos[len(self.specials):]))

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            chars_text = f.read()
        return cls(chars_text)


class OneToManyDataset(Dataset):
    """
    Each sample = (short seed string, the text that follows it).

    This is what makes training genuinely "one-to-many": the seed is
    encoded ONCE into a hidden state, and the decoder must generate the
    entire following passage from that single representation.
    """

    def __init__(self, text, vocab, seed_len=8, target_len=120, n_samples=20000):
        self.text = text
        self.vocab = vocab
        self.seed_len = seed_len
        self.target_len = target_len
        self.n_samples = n_samples
        self.max_start = max(1, len(text) - seed_len - target_len - 1)

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        start = random.randint(0, self.max_start - 1)
        seed_str = self.text[start:start + self.seed_len]
        target_str = self.text[start + self.seed_len: start + self.seed_len + self.target_len]

        seed_ids = self.vocab.encode(seed_str)
        target_ids = [self.vocab.start] + self.vocab.encode(target_str) + [self.vocab.end]

        return torch.tensor(seed_ids, dtype=torch.long), torch.tensor(target_ids, dtype=torch.long)


def collate_batch(batch, pad_value=0):
    """Pads seed and target sequences within a batch to equal length."""
    seeds, targets = zip(*batch)
    seed_lens = [len(s) for s in seeds]
    target_lens = [len(t) for t in targets]
    max_seed = max(seed_lens)
    max_target = max(target_lens)

    padded_seeds = torch.full((len(batch), max_seed), pad_value, dtype=torch.long)
    padded_targets = torch.full((len(batch), max_target), pad_value, dtype=torch.long)

    for i, (s, t) in enumerate(zip(seeds, targets)):
        padded_seeds[i, :len(s)] = s
        padded_targets[i, :len(t)] = t

    return padded_seeds, padded_targets