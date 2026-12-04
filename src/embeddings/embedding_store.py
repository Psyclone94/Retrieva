
import numpy as np
from pathlib import Path


EMBEDDINGS_PATH = Path("data/processed/embeddings.npy")


def save_embeddings(embeddings):

    EMBEDDINGS_PATH.parent.mkdir(parents=True, exist_ok=True)

    np.save(EMBEDDINGS_PATH, embeddings)

    print(f"Saved embeddings to {EMBEDDINGS_PATH}")


def load_embeddings():

    embeddings = np.load(EMBEDDINGS_PATH)

    print(f"Loaded embeddings: {embeddings.shape}")

    return embeddings
