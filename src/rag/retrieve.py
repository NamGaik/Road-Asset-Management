"""
Retrieval over clause chunks (no external libraries).

 * Index.search      - BM25, titles and ancestor titles up-weighted. For FREE-TEXT questions (chatbot).
 * Index.coverage    - how much of the question the best chunk actually covers (0-1): a refusal signal for
                       out-of-scope questions, calibrate the cut-off with src.rag.eval_retrieval (negative queries).
 * structured_lookup - for the CLOSED vocabulary the report needs (defect x {treatment, severity, causes}) find the clause
                       by the document's own structure ('Treatment' under 'Potholes') instead of ranking free text.
                       A long BM25 query like 'pothole treatment repair filling patching premix' prefers the equipment
                       clause 'Pothole Filling/Patching' over the treatment clause - structure cannot make that mistake.
"""
import json
import math
import re
from collections import Counter
from pathlib import Path

STOP = set("the of and to in a is are be by or for as on at with that this from it its may can shall should which an "
           "has have been into than then these those such also when where while not no any all "
           "how what why which who whom does do did could would about used use".split())


def stem(w):
    if w.endswith("ing") and len(w) > 5:
        w = w[:-3]
    elif w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith("es") and len(w) > 4 and (w[-3] in "sxz" or w.endswith(("ches", "shes"))):
        w = w[:-2]
    elif w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        w = w[:-1]
    # trailing silent 'e' so cause/causes, surface/surfaces, pothole/potholes reduce to the same stem
    # (before this, 'causes' -> 'caus' but 'cause' stayed 'cause', so singular mentions never matched)
    return w[:-1] if w.endswith("e") and len(w) > 4 else w


def tok(s):
    return [stem(w) for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP and len(w) > 1]


SYNONYMS = {"treat": ["treatment"], "treated": ["treatment"], "treating": ["treatment"], "repair": ["treatment"], "repaired": ["treatment"], "fix": ["treatment"], "remedy": ["treatment"],
            "remedial": ["treatment"], "grade": ["severity"], "classify": ["severity"], "levels": ["severity"],
            "often": ["frequency"], "frequently": ["frequency"], "reason": ["causes"], "why": ["causes"]}


def expand(query):
    extra = [x for w in re.findall(r"[a-z]+", query.lower()) for x in SYNONYMS.get(w, [])]
    return query + " " + " ".join(extra)


def load_chunks(paths):
    out = []
    for p in ([paths] if isinstance(paths, (str, Path)) else paths):
        out += [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
    return out


class Index:
    def __init__(self, chunks, boost=3, k1=1.5, b=0.75, min_body=40):
        # heading-only chunks carry no content: their titles already reach their children through `path`
        chunks = [c for c in chunks if len(c["text"]) - len(c["title"]) >= min_body]
        self.chunks, self.k1, self.b = chunks, k1, b
        self.tf = []
        for c in chunks:
            head = tok(f"{c.get('path', '')} {c['title']}") * boost
            self.tf.append(Counter(head + tok(c["text"])))
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / max(len(self.len), 1)
        df = Counter(w for t in self.tf for w in t)
        n = len(chunks)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    def coverage(self, query):
        """0-1: idf-weighted share of the question's content words found in the best-matching chunk. A word counts as
        covered if it OR one of its synonyms is there (a synonym is an alternative, not an extra requirement). Words that
        appear nowhere in the document count as informative (median idf), so an off-topic question scores ~0."""
        groups = []
        for w in re.findall(r"[a-z0-9]+", query.lower()):
            if w in STOP or len(w) < 2:
                continue
            groups.append({stem(w)} | {stem(x) for x in SYNONYMS.get(w, [])})
        if not groups or not self.tf:
            return 0.0
        typical = sorted(self.idf.values())[len(self.idf) // 2]
        weight = [max((self.idf.get(t, 0.0) for t in g), default=0.0) or typical for g in groups]
        tot = sum(weight)
        return max(sum(wt for wt, g in zip(weight, groups) if g & tf.keys()) for tf in self.tf) / tot

    def search(self, query, k=5):
        q = tok(expand(query))
        scored = []
        for i, t in enumerate(self.tf):
            s = 0.0
            for w in q:
                if w in t:
                    f = t[w]
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            if s > 0:
                scored.append((s, self.chunks[i]))
        scored.sort(key=lambda x: -x[0])
        return scored[:k]


ROLE_WORDS = {"treatment": {"treatment", "repair", "remedial"}, "severity": {"severity"}, "causes": {"cause"}}


def structured_lookup(chunks, defect, role):
    """Clauses whose PARENT heading names the defect and whose OWN title names the role, in document order.
    defect e.g. 'pothole' / 'alligator' / 'longitudinal' / 'transverse'; role in ROLE_WORDS.
    Example: 7.5.3.5 'Treatment' under 'Potholes'. 'Pothole Filling/Patching' under 'Tools And Equipment' does not match,
    because the defect is in its own title, not its parent's."""
    want, roles = set(tok(defect)), {stem(w) for w in ROLE_WORDS[role]}   # titles are compared after stemming
    hits = [c for c in chunks
            if want <= set(tok((c.get("path") or "").split(" > ")[-1])) and roles & set(tok(c["title"]))]
    return sorted(hits, key=lambda c: (c["page"], c.get("part", 1)))


# ---------------------------------------------------------------- semantic + hybrid retrieval
# Settings FIXED before evaluating on the held-out questions (no tuning on them): model, RRF k=60, top-50 per method.
DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RRF_K, POOL = 60, 50


class HFEmbedder:
    """sentence embeddings with plain transformers (CLS pooling + L2 norm, as the BGE models expect)"""
    def __init__(self, name=DEFAULT_EMBED_MODEL):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).eval()
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.dev)
        self.prefix = BGE_QUERY_PREFIX if "bge" in name.lower() else ""

    def encode(self, texts, query=False, batch=32):
        out = []
        for i in range(0, len(texts), batch):
            t = [(self.prefix + x) if query else x for x in texts[i:i + batch]]
            enc = self.tok(t, padding=True, truncation=True, max_length=512, return_tensors="pt").to(self.dev)
            with self.torch.no_grad():
                h = self.model(**enc).last_hidden_state[:, 0]
            out.append(self.torch.nn.functional.normalize(h, dim=-1).cpu())
        return self.torch.cat(out).numpy()


def chunk_text(c, limit=1500):
    return f"{c.get('path', '')} {c['title']}: {c['text'][:limit]}"


class HybridIndex(Index):
    """BM25 (parent class) + dense embeddings, fused by reciprocal rank fusion. mode = 'hybrid' or 'dense'."""
    def __init__(self, chunks, embedder=None, mode="hybrid", **kw):
        super().__init__(chunks, **kw)
        self.embedder = embedder or HFEmbedder()
        self.mode = mode
        self.emb = self.embedder.encode([chunk_text(c) for c in self.chunks])

    def dense(self, query, k):
        import numpy as np
        q = self.embedder.encode([query], query=True)[0]
        sims = self.emb @ q
        order = np.argsort(-sims)[:k]
        return [(float(sims[i]), self.chunks[i]) for i in order]

    def search(self, query, k=5):
        dense = self.dense(query, POOL)
        if self.mode == "dense":
            return dense[:k]
        fused = {}
        for ranking in (super().search(query, POOL), dense):
            for r, (_, c) in enumerate(ranking, 1):
                key = id(c)
                fused.setdefault(key, [0.0, c])[0] += 1.0 / (RRF_K + r)
        return sorted(((s, c) for s, c in fused.values()), key=lambda x: -x[0])[:k]
