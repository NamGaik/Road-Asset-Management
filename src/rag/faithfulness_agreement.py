"""
Human faithfulness review of the LLM paragraphs, with two (or more) independent raters.

Step 1 - rating sheet from one or more report_llm.checks.csv files (one per model):
    python -m src.rag.faithfulness_agreement sheet --checks qwen1.5b=report_llm_qwen15.checks.csv \
        qwen7b=report_llm_qwen7b.checks.csv --raters rater_A rater_B --out faithfulness_ratings.csv
  The sheet is SHUFFLED and the model name is hidden behind an item id (key in <out>.key.csv) so raters are blind.
  Each rater fills their own columns independently, reading each paragraph against the cited clauses in the PDF:
    <rater>_label : faithful | minor | major      (minor = small citation/number slip; major = wrong clause, invented
                                                  fact or number, wrong treatment)
Step 2 - after rating:
    python -m src.rag.faithfulness_agreement score --ratings faithfulness_ratings.csv --out faithfulness_summary.csv
  Reports per model: auto-check pass rate, share rated faithful / minor / major per rater, and Cohen's kappa between
  raters (unweighted and linear-weighted on the ordered scale faithful < minor < major).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

LEVELS = ["faithful", "minor", "major"]


def cohen_kappa(a, b, labels=LEVELS, weighted=False):
    idx = {l: i for i, l in enumerate(labels)}
    k = len(labels)
    m = np.zeros((k, k))
    for x, y in zip(a, b):
        m[idx[x], idx[y]] += 1
    n = m.sum()
    if n == 0:
        return float("nan")
    w = (np.abs(np.subtract.outer(range(k), range(k))) / (k - 1)) if weighted else (1 - np.eye(k))
    exp = np.outer(m.sum(1), m.sum(0)) / n
    den = (w * exp).sum()
    return 1 - (w * m).sum() / den if den > 0 else float("nan")


def make_sheet(checks, raters, out, seed=0):
    parts = []
    for spec in checks:
        name, path = spec.split("=", 1)
        d = pd.read_csv(path)
        text = d["draft_2"].where(d["draft_2"].notna() & (d["draft_2"].astype(str).str.len() > 0), d["draft_1"]) \
            if "draft_2" in d else d["draft_1"]
        parts.append(pd.DataFrame({"model": name, "stretch_id": d["stretch_id"], "auto_check": d["status"],
                                   "paragraph": text}))
    allp = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)
    allp["item"] = [f"P{i:03d}" for i in range(len(allp))]
    allp[["item", "model", "auto_check"]].to_csv(Path(out).with_suffix(".key.csv"), index=False)
    sheet = allp[["item", "stretch_id", "paragraph"]].copy()
    for r in raters:
        sheet[f"{r}_label"] = ""
        sheet[f"{r}_comment"] = ""
    sheet.to_csv(out, index=False)
    return sheet


def score(ratings_path):
    r = pd.read_csv(ratings_path)
    key = pd.read_csv(Path(ratings_path).with_suffix(".key.csv"))
    d = r.merge(key, on="item")
    raters = [c[:-6] for c in d.columns if c.endswith("_label")]
    for c in raters:
        d[f"{c}_label"] = d[f"{c}_label"].astype(str).str.strip().str.lower()
        bad = ~d[f"{c}_label"].isin(LEVELS)
        if bad.any():
            raise SystemExit(f"{c}: {bad.sum()} rows without a valid label ({LEVELS})")
    rows = []
    for model, g in d.groupby("model"):
        row = {"model": model, "n": len(g), "auto_check_pass": float(g.auto_check.str.startswith("passed").mean())}
        for c in raters:
            for l in LEVELS:
                row[f"{c}_{l}"] = float((g[f"{c}_label"] == l).mean())
        if len(raters) >= 2:
            a, b = g[f"{raters[0]}_label"], g[f"{raters[1]}_label"]
            row["kappa"] = cohen_kappa(a, b)
            row["kappa_linear"] = cohen_kappa(a, b, weighted=True)
            row["both_faithful"] = float(((a == "faithful") & (b == "faithful")).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sheet")
    s.add_argument("--checks", nargs="+", required=True, help="name=path/to/report_llm.checks.csv")
    s.add_argument("--raters", nargs="+", default=["rater_A", "rater_B"])
    s.add_argument("--out", default="faithfulness_ratings.csv")
    c = sub.add_parser("score")
    c.add_argument("--ratings", required=True)
    c.add_argument("--out", default="faithfulness_summary.csv")
    a = ap.parse_args(argv)
    if a.cmd == "sheet":
        sh = make_sheet(a.checks, a.raters, a.out)
        print(f"Wrote {a.out} ({len(sh)} paragraphs, blind) and {Path(a.out).with_suffix('.key.csv')} (do not show raters)")
    else:
        res = score(a.ratings)
        res.to_csv(a.out, index=False)
        print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
