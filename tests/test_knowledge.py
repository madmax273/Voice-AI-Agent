from unittest.mock import patch
import numpy as np
from src import knowledge


# --- chunking -------------------------------------------------------------

def test_chunk_text_short_text_is_one_chunk():
    assert knowledge.chunk_text("hello world", size=500) == ["hello world"]


def test_chunk_text_splits_long_text_with_overlap():
    text = "abcdefghij" * 10  # 100 chars
    chunks = knowledge.chunk_text(text, size=40, overlap=10)
    # Every chunk is at most `size` long.
    assert all(len(c) <= 40 for c in chunks)
    # Reassembled (accounting for overlap) it covers the whole text.
    assert chunks[0] == text[:40]
    # The second chunk starts 30 chars in (size - overlap), so it overlaps.
    assert chunks[1].startswith(text[30:40])


# --- loading --------------------------------------------------------------

def test_load_documents_reads_text_and_markdown(tmp_path):
    (tmp_path / "a.txt").write_text("plain text file", encoding="utf-8")
    (tmp_path / "b.md").write_text("# markdown file", encoding="utf-8")
    (tmp_path / "ignore.png").write_bytes(b"not text")

    docs = knowledge.load_documents(str(tmp_path))
    joined = "\n".join(docs)
    assert "plain text file" in joined
    assert "markdown file" in joined
    assert "not text" not in joined


def test_load_documents_extracts_pdf(tmp_path):
    (tmp_path / "doc.pdf").write_bytes(b"%PDF-fake")
    with patch("src.knowledge._read_pdf", return_value="pdf content here"):
        docs = knowledge.load_documents(str(tmp_path))
    assert "pdf content here" in "\n".join(docs)


# --- retrieval ------------------------------------------------------------

def _fake_embed(texts):
    """Deterministic 3-dim embeddings keyed off a keyword, for fast tests."""
    vecs = []
    for t in texts:
        low = t.lower()
        if "cat" in low:
            vecs.append([1.0, 0.0, 0.0])
        elif "dog" in low:
            vecs.append([0.0, 1.0, 0.0])
        else:
            vecs.append([0.0, 0.0, 1.0])
    return np.array(vecs, dtype=float)


def test_search_returns_most_relevant_chunk():
    kb = knowledge.KnowledgeBase(embed_fn=_fake_embed)
    kb.add(["Cats are independent pets.", "Dogs are loyal.", "The sky is blue."])
    results = kb.search("tell me about a cat", k=1)
    assert results == ["Cats are independent pets."]


def test_search_on_empty_kb_returns_empty():
    kb = knowledge.KnowledgeBase(embed_fn=_fake_embed)
    assert kb.search("anything", k=3) == []
