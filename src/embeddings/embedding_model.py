
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_embedding_model():
    """
    Load the Sentence Transformer embedding model.
    """
    model = SentenceTransformer(MODEL_NAME)
    return model


def generate_embeddings(texts: list[str]):
    """
    Convert a list of texts into numerical embeddings.
    """
    model = load_embedding_model()

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    return embeddings
