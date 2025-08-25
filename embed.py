"""
embed.py
--------
Backwards-compatible embedding helper for all-mpnet-base-v2.

Exposes:
- class MPNetEmbedder (preferred by new code)
- embed_texts(), embed_one(), DIM, DEVICE (for older scripts)
"""
from __future__ import annotations

from typing import List
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Load once per process
_model = SentenceTransformer(MODEL_NAME, device=DEVICE)
DIM = int(_model.get_sentence_embedding_dimension())


class MPNetEmbedder:
    """Reusable encoder; returns L2-normalized float32 vectors (cosine-ready)."""

    def __init__(self, model: SentenceTransformer | None = None):
        self._model = model or _model
        self.dim = int(self._model.get_sentence_embedding_dimension())
        self.device = DEVICE

    def encode_texts(self, texts: List[str], batch_size: int = 128) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype="float32")
        vecs = self._model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,   # unit vectors → inner product == cosine
            show_progress_bar=False,
        ).astype("float32")
        return vecs

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode_texts([text])[0]


# ---- Back-compat helpers for older scripts ---------------------------------
def embed_texts(texts: List[str], batch_size: int = 128) -> np.ndarray:
    return MPNetEmbedder().encode_texts(texts, batch_size=batch_size)

def embed_one(text: str) -> np.ndarray:
    return MPNetEmbedder().encode_one(text)
