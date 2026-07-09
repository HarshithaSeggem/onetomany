"""
Streamlit deployment for the One-to-Many RNN text generator.

Run locally:
    streamlit run app.py

Deploy for free on Streamlit Community Cloud:
    1. Push this whole folder (incl. checkpoints/model.pt, checkpoints/vocab.txt)
       to a public GitHub repo.
    2. Go to https://share.streamlit.io -> "New app" -> pick the repo/branch
       -> set main file path to app.py -> Deploy.
"""

import os

import streamlit as st
import torch

from dataset import Vocab
from model import OneToManyRNN

CHECKPOINT_DIR = "checkpoints"


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab_path = os.path.join(CHECKPOINT_DIR, "vocab.txt")
    model_path = os.path.join(CHECKPOINT_DIR, "model.pt")

    if not (os.path.exists(vocab_path) and os.path.exists(model_path)):
        return None, None, device

    vocab = Vocab.load(vocab_path)
    ckpt = torch.load(model_path, map_location=device)
    model = OneToManyRNN(
        vocab_size=ckpt["vocab_size"],
        embed_dim=ckpt["embed_dim"],
        hidden_dim=ckpt["hidden_dim"],
        n_layers=ckpt["n_layers"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, vocab, device


def generate_text(model, vocab, device, seed_text, max_len):
    seed_ids = vocab.encode(seed_text) or [vocab.start]
    seed_tensor = torch.tensor([seed_ids], dtype=torch.long, device=device)
    generated_ids = model.generate(seed_tensor, vocab.start, vocab.end, max_len=max_len)
    return seed_text + vocab.decode(generated_ids)


st.set_page_config(page_title="One-to-Many RNN Text Generator", page_icon="✍️")
st.title("✍️ One-to-Many RNN Text Generator")
st.caption(
    "A single seed word is encoded once, then a decoder RNN generates the "
    "rest of the passage one character at a time — a classic one-to-many "
    "architecture, trained on Shakespeare text."
)

model, vocab, device = load_model()

if model is None:
    st.error(
        "No trained checkpoint found. Run `python train.py` first — it will "
        "read your Kaggle dataset from the `data/` folder and save "
        "`checkpoints/model.pt` and `checkpoints/vocab.txt`, which this app needs."
    )
else:
    seed = st.text_input("Seed text", value="ROMEO:")
    max_len = st.slider("Max characters to generate", 50, 800, 300, step=50)

    if st.button("Generate", type="primary"):
        with st.spinner("Generating..."):
            output = generate_text(model, vocab, device, seed, max_len)
        st.text_area("Generated text", value=output, height=300)