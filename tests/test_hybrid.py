import numpy as np

from src.rag.retrieve import HybridIndex, Index
from tests.test_rag import chunks


class BagEmbedder:
    """deterministic stand-in for a sentence model: hashed bag of words + one 'meaning' synonym, normalised"""
    SAME = {"sticky": "bleeding", "shiny": "bleeding"}

    def encode(self, texts, query=False):
        out = np.zeros((len(texts), 256))
        for i, t in enumerate(texts):
            for w in t.lower().split():
                w = self.SAME.get(w.strip(".,:?"), w.strip(".,:?"))
                out[i, hash(w) % 256] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def test_hybrid_and_dense_return_k_chunks_from_the_index():
    ch = chunks()
    h = HybridIndex(ch, BagEmbedder(), mode="hybrid")
    d = HybridIndex(ch, BagEmbedder(), mode="dense")
    for idx in (h, d):
        res = idx.search("how should a pothole be repaired", 3)
        assert len(res) == 3 and all(c in idx.chunks for _, c in res)
        assert [s for s, _ in res] == sorted([s for s, _ in res], reverse=True)


def test_hybrid_keeps_bm25_hits_when_semantic_agrees():
    ch = chunks()
    bm = Index(ch).search("pothole treatment", 1)[0][1]["id"]
    hy = HybridIndex(ch, BagEmbedder()).search("pothole treatment", 5)
    assert bm in [c["id"] for _, c in hy]
