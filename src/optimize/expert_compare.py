"""
Independent check of the plans against road engineers' own priorities (the optimizer's objective is ours, an engineer's
judgement is not).

Step 1 - make the rating sheet (one row per stretch with any detected damage):
    python -m src.optimize.expert_compare template --inventory results/stretch_inventory.csv \
        --out results/expert/expert_ratings.csv
  Give each engineer the sheet, the damage map and the sampled frames of each stretch (first_image..last_image).
  Each engineer fills THEIR OWN column independently (do not discuss first): priority 1 = treat first, 2 = next, ...
  Ties are allowed. Leave blank = "would not treat". Engineers must not see the optimizer's plans.

Step 2 - compare (after the sheet is filled):
    python -m src.optimize.expert_compare compare --ratings results/expert/expert_ratings.csv \
        --curve-dir results/baselines_plans --out results/expert
  Reports, for every method and budget: share of the engineers' top-k stretches that the plan treats (k = number of
  stretches the plan treats), and agreement between engineers (Kendall tau-b on the stretches both ranked).
  --curve-dir needs plan files written by `python -m src.optimize.baselines ... --save-plans DIR`.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def kendall_tau_b(x, y):
    """Kendall tau-b without scipy (O(n^2), n is small)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    conc = disc = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = np.sign(x[i] - x[j]), np.sign(y[i] - y[j])
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif dx == dy:
                conc += 1
            else:
                disc += 1
    den = np.sqrt((conc + disc + tx) * (conc + disc + ty))
    return (conc - disc) / den if den > 0 else float("nan")


def make_template(inv, out, raters=("engineer_A", "engineer_B")):
    d = inv[inv["damage_score"].fillna(0) > 0].copy()
    cols = ["stretch_id", "drive", "length_m", "start_lat", "start_lon", "end_lat", "end_lon", "first_image", "last_image"]
    t = d[[c for c in cols if c in d.columns]].sample(frac=1, random_state=0)   # shuffled: no hint from the order
    for r in raters:
        t[f"{r}_priority"] = ""
    t["notes"] = ""
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(out, index=False)
    return t


def consensus(ratings):
    """mean priority over raters (blank = not treated = worst priority + 1)"""
    cols = [c for c in ratings.columns if c.endswith("_priority")]
    r = ratings[cols].apply(pd.to_numeric, errors="coerce")
    r = r.fillna(r.max() + 1)
    return ratings.assign(consensus=r.mean(axis=1)), cols


def top_k_hit(plan_treated, expert_rank, k):
    """share of the expert's k highest-priority stretches that the plan treats (ties at the cut-off all count as top-k)"""
    if k == 0:
        return float("nan")
    cut = np.sort(expert_rank.to_numpy())[k - 1]
    top = set(expert_rank[expert_rank <= cut].index)
    return len(top & plan_treated) / len(top)


def compare(ratings, plans_dir):
    ratings, cols = consensus(ratings)
    out = {"inter_rater": []}
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a = pd.to_numeric(ratings[cols[i]], errors="coerce")
            b = pd.to_numeric(ratings[cols[j]], errors="coerce")
            m = a.notna() & b.notna()
            out["inter_rater"].append({"a": cols[i], "b": cols[j], "n_both": int(m.sum()),
                                       "kendall_tau_b": kendall_tau_b(a[m], b[m])})
    rank = ratings.set_index("stretch_id")["consensus"]
    rows = []
    for f in sorted(Path(plans_dir).glob("plan_*.csv")):
        parts = f.stem.split("_")                                   # plan_<method>_<budget>
        method, budget = "_".join(parts[1:-1]), parts[-1]
        p = pd.read_csv(f)
        treated = set(p.loc[p.treatment != "none", "stretch_id"]) & set(rank.index)
        k = len(treated)
        rows.append({"method": method, "budget_inr": int(budget), "stretches_treated": k,
                     "expert_topk_hit": top_k_hit(treated, rank, min(k, len(rank)))})
    return pd.DataFrame(rows), pd.DataFrame(out["inter_rater"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("template")
    t.add_argument("--inventory", required=True)
    t.add_argument("--raters", nargs="+", default=["engineer_A", "engineer_B"])
    t.add_argument("--out", default="expert_ratings.csv")
    c = sub.add_parser("compare")
    c.add_argument("--ratings", required=True)
    c.add_argument("--curve-dir", required=True, help="folder with plan_<method>_<budget>.csv files")
    c.add_argument("--out", default="expert_out")
    a = ap.parse_args(argv)
    if a.cmd == "template":
        t = make_template(pd.read_csv(a.inventory), a.out, a.raters)
        print(f"Wrote {a.out}: {len(t)} damaged stretches, columns to fill: {[f'{r}_priority' for r in a.raters]}")
        return
    res, irr = compare(pd.read_csv(a.ratings), a.curve_dir)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "expert_agreement.csv", index=False)
    irr.to_csv(out / "inter_rater.csv", index=False)
    print("Agreement between engineers (Kendall tau-b; 1 = same order, 0 = unrelated):")
    print(irr.round(3).to_string(index=False))
    print("\nShare of the engineers' (consensus) top-k stretches each plan treats:")
    print(res.pivot(index="budget_inr", columns="method", values="expert_topk_hit").round(2).to_string())


if __name__ == "__main__":
    main()
