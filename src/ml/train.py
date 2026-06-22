"""
train.py — Trains the LSA semantic search model on the portfolio corpus
and saves it to lsa_model.npz.

Run this whenever data.json changes (new certifications, projects, or
roadmap entries) to keep the embedding space up to date.

Usage:
    python3 train.py
"""
from pathlib import Path
from corpus import build_tokenized_corpus
from lsa import LSAEmbedder

MODEL_PATH = Path(__file__).parent / "lsa_model.npz"
N_COMPONENTS = 8


def main():
    tokenized, raw, merges = build_tokenized_corpus()
    print(f"Training on {len(raw)} documents "
          f"({sum(len(d) for d in tokenized)} tokens total, "
          f"{len(merges)} bigram phrases detected)")

    model = LSAEmbedder(n_components=N_COMPONENTS)
    model.fit(tokenized)
    model.save(str(MODEL_PATH), merges=merges)

    print(f"Vocabulary size: {len(model.vocab)}")
    print(f"Top singular values: {model.S_k.round(3).tolist()}")
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
