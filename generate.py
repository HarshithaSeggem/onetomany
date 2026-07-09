"""
Load a trained checkpoint and generate text from a seed string.

CLI usage:
    python generate.py --seed "ROMEO:" --max_len 300
"""

import argparse
import os

import torch

from dataset import Vocab
from model import OneToManyRNN


def load_model(checkpoint_dir="checkpoints", device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = Vocab.load(os.path.join(checkpoint_dir, "vocab.txt"))
    ckpt = torch.load(os.path.join(checkpoint_dir, "model.pt"), map_location=device)

    model = OneToManyRNN(
        vocab_size=ckpt["vocab_size"],
        embed_dim=ckpt["embed_dim"],
        hidden_dim=ckpt["hidden_dim"],
        n_layers=ckpt["n_layers"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, vocab, device


def generate_text(model, vocab, device, seed_text, max_len=300):
    seed_ids = vocab.encode(seed_text) or [vocab.start]
    seed_tensor = torch.tensor([seed_ids], dtype=torch.long, device=device)
    generated_ids = model.generate(seed_tensor, vocab.start, vocab.end, max_len=max_len)
    return seed_text + vocab.decode(generated_ids)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_dir", default="checkpoints")
    parser.add_argument("--seed", default="ROMEO:")
    parser.add_argument("--max_len", type=int, default=300)
    args = parser.parse_args()

    model, vocab, device = load_model(args.checkpoint_dir)
    print(generate_text(model, vocab, device, args.seed, args.max_len))