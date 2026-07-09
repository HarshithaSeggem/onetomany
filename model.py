"""
One-to-Many RNN
================
Classic RNN taxonomy: ONE input -> MANY outputs.

- Encoder: reads a short seed string once and compresses it into a single
  hidden state (many-to-one).
- Decoder: starts from that hidden state and generates a full passage of
  text one character at a time, feeding each generated character back in
  as the next input (one-to-many / autoregressive generation).
"""

import torch
import torch.nn as nn


class Encoder(nn.Module):
    """Reads the seed string and produces the initial hidden state for the decoder."""

    def __init__(self, vocab_size, embed_dim, hidden_dim, n_layers=1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn = nn.LSTM(embed_dim, hidden_dim, n_layers, batch_first=True)

    def forward(self, x):
        # x: (batch, seed_len)
        embedded = self.embedding(x)
        _, (h, c) = self.rnn(embedded)
        return h, c


class Decoder(nn.Module):
    """Autoregressively generates a sequence given an initial hidden state."""

    def __init__(self, vocab_size, embed_dim, hidden_dim, n_layers=1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn = nn.LSTM(embed_dim, hidden_dim, n_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward_step(self, x, h, c):
        # x: (batch, 1)
        embedded = self.embedding(x)
        out, (h, c) = self.rnn(embedded, (h, c))
        logits = self.fc(out.squeeze(1))
        return logits, h, c

    def forward(self, h, c, target_seq, teacher_forcing_ratio=0.5):
        """
        target_seq: (batch, seq_len) where position 0 is <START>.
        Returns logits for positions 1..seq_len-1.
        """
        batch_size, seq_len = target_seq.shape
        vocab_size = self.fc.out_features
        device = target_seq.device
        outputs = torch.zeros(batch_size, seq_len - 1, vocab_size, device=device)

        x = target_seq[:, 0].unsqueeze(1)  # <START> token for every sample
        for t in range(1, seq_len):
            logits, h, c = self.forward_step(x, h, c)
            outputs[:, t - 1] = logits
            use_teacher_forcing = torch.rand(1).item() < teacher_forcing_ratio
            x = target_seq[:, t].unsqueeze(1) if use_teacher_forcing else logits.argmax(dim=1, keepdim=True)
        return outputs


class OneToManyRNN(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=256, n_layers=1):
        super().__init__()
        self.encoder = Encoder(vocab_size, embed_dim, hidden_dim, n_layers)
        self.decoder = Decoder(vocab_size, embed_dim, hidden_dim, n_layers)

    def forward(self, seed, target_seq, teacher_forcing_ratio=0.5):
        h, c = self.encoder(seed)
        return self.decoder(h, c, target_seq, teacher_forcing_ratio)

    @torch.no_grad()
    def generate(self, seed, start_token, end_token, max_len=400):
        """seed: (1, seed_len) tensor. Returns a list of generated token ids."""
        self.eval()
        h, c = self.encoder(seed)
        x = torch.tensor([[start_token]], device=seed.device)
        generated = []
        for _ in range(max_len):
            logits, h, c = self.decoder.forward_step(x, h, c)
            next_token = logits.argmax(dim=1).item()
            if next_token == end_token:
                break
            generated.append(next_token)
            x = torch.tensor([[next_token]], device=seed.device)
        return generated