"""
Train the one-to-many RNN on your local Shakespeare dataset (from Kaggle).

Usage:
    python train.py --epochs 15 --batch_size 64

Produces:
    checkpoints/model.pt   - trained weights
    checkpoints/vocab.txt  - vocabulary (needed to reload the model)
"""

import argparse
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import load_local_dataset, Vocab, OneToManyDataset, collate_batch
from model import OneToManyRNN


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    text = load_local_dataset(args.data_dir)
    print(f"Loaded dataset with {len(text)} characters.")

    vocab = Vocab(text)
    print(f"Vocab size: {len(vocab)}")

    dataset = OneToManyDataset(
        text, vocab,
        seed_len=args.seed_len,
        target_len=args.target_len,
        n_samples=args.samples_per_epoch,
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=lambda b: collate_batch(b, pad_value=vocab.pad),
    )

    model = OneToManyRNN(
        vocab_size=len(vocab),
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad)

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    vocab.save(os.path.join(args.checkpoint_dir, "vocab.txt"))

    model.train()
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        for step, (seed, target) in enumerate(loader):
            seed, target = seed.to(device), target.to(device)

            optimizer.zero_grad()
            logits = model(seed, target, teacher_forcing_ratio=args.teacher_forcing)
            loss = criterion(logits.reshape(-1, logits.size(-1)), target[:, 1:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            total_loss += loss.item()
            if step % 50 == 0:
                print(f"Epoch {epoch} Step {step}/{len(loader)} Loss {loss.item():.4f}")

        avg_loss = total_loss / len(loader)
        print(f"== Epoch {epoch} finished. Avg loss: {avg_loss:.4f} ==")
        torch.save({
            "model_state": model.state_dict(),
            "vocab_size": len(vocab),
            "embed_dim": args.embed_dim,
            "hidden_dim": args.hidden_dim,
            "n_layers": args.n_layers,
        }, os.path.join(args.checkpoint_dir, "model.pt"))

    print(f"Training complete. Checkpoint saved to {args.checkpoint_dir}/model.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--checkpoint_dir", default="checkpoints")
    parser.add_argument("--seed_len", type=int, default=8)
    parser.add_argument("--target_len", type=int, default=120)
    parser.add_argument("--samples_per_epoch", type=int, default=20000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--n_layers", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--teacher_forcing", type=float, default=0.5)
    args = parser.parse_args()
    train(args)