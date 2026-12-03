"""
How often does retrieval return the RIGHT clause - and does it stay silent when nothing in the document answers?

eval_set.csv columns: query, expected [, split]
  expected = acceptable clause ids separated by '|'   or   NONE  for an out-of-scope question (should NOT be answered)
  split    = dev (queries used while tuning) | heldout (written afterwards / by someone else). Quote the HELDOUT numbers:
             tuning synonyms on the dev queries makes dev scores optimistic.
!! The shipped eval_set.csv is a DRAFT: the team must verify every expected clause against the PDF, and add queries
!! written by people who did not see the retrieval code (guide, engineers).

Usage:
    python -m src.rag.eval_retrieval --index index/irc82_2015.jsonl --eval src/rag/eval_set.csv [--verbose]
    python -m src.rag.eval_retrieval --index index/irc82_2015.jsonl --lookups        # which clause does each defect resolve to?
Out-of-scope questions are judged with --min-coverage (0-1, see Index.coverage); the script prints the score ranges of
in-scope and out-of-scope questions so you can pick a cut-off from data instead of guessing.
"""
import argparse
import csv
import statistics as st

from src.rag.make_report import DEFECTS
from src.rag.retrieve import Index, load_chunks, structured_lookup


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", nargs="+", required=True)
    ap.add_argument("--eval", default=None)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--min-coverage", type=float, default=0.5,
                    help="answer only if the best chunk covers at least this share of the question (default 0.5)")
    ap.add_argument("--retriever", choices=["bm25", "hybrid", "dense"], default="bm25",
                    help="bm25 = keyword search; dense = semantic embeddings; hybrid = both fused (RRF)")
    ap.add_argument("--embed-model", default=None, help="embedding model for dense/hybrid (default BAAI/bge-small-en-v1.5)")
    ap.add_argument("--lookups", action="store_true", help="print the clause the report would cite for each defect/purpose")
    args = ap.parse_args()
    if args.retriever == "bm25":
        idx = Index(load_chunks(args.index))
    else:
        from src.rag.retrieve import HFEmbedder, HybridIndex
        emb = HFEmbedder(args.embed_model) if args.embed_model else HFEmbedder()
        idx = HybridIndex(load_chunks(args.index), emb, mode=args.retriever)
    print(f"retriever: {args.retriever}" + (f" ({args.embed_model or 'BAAI/bge-small-en-v1.5'})" if args.retriever != "bm25" else ""))

    if args.lookups:
        print("clause the report would cite (structure first) - CHECK THESE AGAINST THE PDF:")
        for key, (name, kw, _, _) in DEFECTS.items():
            for role in ("treatment", "severity", "causes"):
                hits = structured_lookup(idx.chunks, kw, role)
                shown = [f"{c['id']} p.{c['page']} ({len(c['text'])} chars)" for c in hits[:3]] or ["NOT FOUND -> BM25 fallback"]
                print(f"  {name:26s} {role:9s} -> {shown}")
    if not args.eval:
        return

    rows = list(csv.DictReader(open(args.eval, encoding="utf-8")))
    stats = {}                                    # split -> counters
    cov_in, cov_out = [], []
    for r in rows:
        split = (r.get("split") or "dev").strip() or "dev"
        S = stats.setdefault(split, {"n": 0, "h1": 0, "h3": 0, "h5": 0, "mrr": 0.0, "neg": 0, "neg_ok": 0})
        cov = idx.coverage(r["query"])
        if r["expected"].strip().upper() == "NONE":
            S["neg"] += 1
            ok = cov < args.min_coverage
            S["neg_ok"] += ok
            cov_out.append(cov)
            if args.verbose or not ok:
                print(("OK  " if ok else "ANSWERED-BUT-OUT-OF-SCOPE"), f"[{split}]", r["query"], f"| coverage {cov:.2f}")
            continue
        exp = {e.strip() for e in r["expected"].split("|")}
        got = [c["id"].split("#")[0] for _, c in idx.search(r["query"], 5)]
        rank = next((i for i, g in enumerate(got, 1) if g in exp), None)
        S["n"] += 1
        for k in (1, 3, 5):
            S[f"h{k}"] += bool(rank and rank <= k)
        S["mrr"] += 1 / rank if rank else 0
        cov_in.append(cov)
        if args.verbose or not rank:
            print((f"OK@{rank} " if rank else "MISS"), f"[{split}]", r["query"], "| expected", sorted(exp), "| got", got[:3],
                  f"| coverage {cov:.2f}")
    print()
    for split, S in sorted(stats.items()):
        n = max(S["n"], 1)
        line = (f"{split:8s} {S['n']:3d} in-scope queries | hit@1 {S['h1'] / n:.0%} | hit@3 {S['h3'] / n:.0%} | "
                f"hit@5 {S['h5'] / n:.0%} | MRR {S['mrr'] / n:.2f}")
        if S["neg"]:
            line += f" || {S['neg']} out-of-scope: correctly not answered {S['neg_ok']}/{S['neg']}"
        print(line)
    if cov_in and cov_out:
        lo, hi = min(cov_in), max(cov_out)
        print(f"coverage: in-scope min {lo:.2f} / median {st.median(cov_in):.2f} | out-of-scope max {hi:.2f} -> "
              + (f"separable: any --min-coverage between {hi:.2f} and {lo:.2f} works" if hi < lo
                 else "OVERLAP: no single cut-off separates them; add more negative/positive queries before trusting a refusal rule"))


if __name__ == "__main__":
    main()
