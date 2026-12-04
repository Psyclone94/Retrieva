import numpy as np

from src.embeddings.embedding_model import generate_embeddings


texts = [
    "Treatment options for lung cancer",
    "Therapeutic approaches for pulmonary malignancies",
    "How to bake chocolate cake"
]

embeddings = generate_embeddings(texts)

print("Shape:", embeddings.shape)

# Calculate L2 norms
norms = np.linalg.norm(embeddings, axis=1)

print("\nOriginal norms:")
print(norms)

# Normalize embeddings
normalized_embeddings = embeddings / norms[:, np.newaxis]

print("\nNormalized norms:")
print(np.linalg.norm(normalized_embeddings, axis=1))