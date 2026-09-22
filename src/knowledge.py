"""RAG engine: load documents, embed them, and retrieve relevant chunks.

Pipeline: load_documents -> chunk_text -> KnowledgeBase.add (embed) ->
KnowledgeBase.search (retrieve). `build()` ties it all together.
"""
import os
from typing import Callable

import numpy as np

TEXT_EXTENSIONS = {".txt", ".md"}
KNOWLEDGE_DIR = "knowledge"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"


# --- loading --------------------------------------------------------------

def _read_pdf(path: str) -> str:
    from pypdf import PdfReader

    reader = PdfReader(path)
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _read_file(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return _read_pdf(path)
    if ext in TEXT_EXTENSIONS:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    return ""  # unsupported file type


def load_documents(folder: str) -> list[str]:
    """Return the text of every supported file in `folder`."""
    if not os.path.isdir(folder):
        return []
    docs = []
    for name in sorted(os.listdir(folder)):
        text = _read_file(os.path.join(folder, name))
        if text.strip():
            docs.append(text)
    return docs


# --- chunking -------------------------------------------------------------

def chunk_text(text: str, size: int = 500, overlap: int = 50) -> list[str]:
    """Split text into overlapping windows so retrieval stays focused."""
    text = text.strip()
    if len(text) <= size:
        return [text] if text else []
    step = size - overlap
    chunks = []
    for start in range(0, len(text), step):
        chunk = text[start : start + size]
        if chunk.strip():
            chunks.append(chunk)
        if start + size >= len(text):
            break
    return chunks


# --- embedding + retrieval ------------------------------------------------

def _default_embed(texts: list[str]) -> np.ndarray:
    from fastembed import TextEmbedding

    if not hasattr(_default_embed, "_model"):
        _default_embed._model = TextEmbedding(model_name=EMBED_MODEL)
    return np.array(list(_default_embed._model.embed(texts)), dtype=float)


class KnowledgeBase:
    def __init__(self, embed_fn: Callable[[list[str]], np.ndarray] | None = None):
        self.embed_fn = embed_fn or _default_embed
        self.chunks: list[str] = []
        self.vectors: np.ndarray | None = None

    def add(self, chunks: list[str]) -> None:
        if not chunks:
            return
        vecs = self.embed_fn(chunks)
        self.chunks.extend(chunks)
        self.vectors = vecs if self.vectors is None else np.vstack([self.vectors, vecs])

    def search(self, query: str, k: int = 3) -> list[str]:
        if not self.chunks or self.vectors is None:
            return []
        q = self.embed_fn([query])[0]
        # Cosine similarity: dot product of normalized vectors.
        norms = np.linalg.norm(self.vectors, axis=1) * np.linalg.norm(q)
        norms[norms == 0] = 1e-9  # avoid divide-by-zero
        sims = (self.vectors @ q) / norms
        top = np.argsort(-sims)[:k]
        return [self.chunks[i] for i in top]

    def __len__(self) -> int:
        return len(self.chunks)


def build(folder: str = KNOWLEDGE_DIR, embed_fn=None) -> KnowledgeBase:
    """Load every document in `folder`, chunk, embed, and return a ready KB."""
    kb = KnowledgeBase(embed_fn=embed_fn)
    all_chunks: list[str] = []
    for doc in load_documents(folder):
        all_chunks.extend(chunk_text(doc))
    kb.add(all_chunks)
    return kb
