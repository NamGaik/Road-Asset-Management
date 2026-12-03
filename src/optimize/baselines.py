"""
Baselines and budget curves for the maintenance optimizer (answers the reviewer questions "compared with what?" and
"is the gain only at one budget?").

Methods (all choose at most one treatment per stretch, all respect the same rupee budget, all use the same costs):
    mckp_safety      OUR method: exact multiple-choice knapsack maximising safety risk removed (budget_optimizer.py)
    mckp_condition   exact knapsack maximising the condition score (no traffic, equal defect weights) - previous baseline
    worst_first      engineer's rule of thumb: stretches in order of damage_score (worst first); each gets its
                     "standard" treatment (patching if potholes were seen, else crack sealing if cracks, else nothing);
                     a stretch that no longer fits the budget is skipped and the next one is tried
    worst_first_resurface   same order, but every chosen stretch is resurfaced (whole-stretch renewal)
    greedy_ratio     classic knapsack heuristic: (stretch, treatment) options in order of safety-risk-removed per rupee,
                     take an option if its stretch is still untreated and it fits the budget
    random           stretches in random order, standard treatment, skip if over budget (mean of --random-draws orders)

Scores reported for every method and budget:
    safety_pct        safety risk removed, % of the maximum (resurface everything) - OUR objective, so biased to us
    condition_pct     condition score removed, % of the maximum - the baseline's objective, biased to mckp_condition
    unseen_pct        mean over --draws random hazard-weight and exposure re-weightings (log-normal, sigma 0.5) of the
                      safety risk removed, % of that draw's maximum. The plans are fixed (made with the base weights), so
                      this score was not optimised by any method.
    pothole_det_pct   share of all pothole detections on treated stretches x removal effectiveness - no weights at all
    stretches_treated

Outputs (in --out): budget_curve.csv (one row per method x budget), summary.csv (mean of each score over the budget grid
= normalised area under the budget curve, and how often mckp_safety >= each baseline), summary_upto_4lakh.csv (same,
budgets <= Rs 4 lakh only: the rule-based methods never resurface, so above that they stop spending).

Usage
    python -m src.optimize.baselines --inventory results/stretch_inventory.csv --risk results/stretch_risk.csv \
        --out results/baselines
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.optimize import budget_optimizer as bo

PAPER_BUDGETS = [25_000, 50_000, 100_000, 200_000, 400_000]


def standard_treatment(inv, treat, classes):
    """index into treat for each stretch: pothole_patching if potholes seen, else crack_sealing if any crack, else none"""
    names = list(treat["treatment"])
    t_none, t_patch, t_seal = names.index("none"), names.index("pothole_patching"), names.index("crack_sealing")
    pot = inv["pothole_frame_share"].fillna(0).to_numpy(float)
    crack = sum(inv[f"{c}_frame_share"].fillna(0).to_numpy(float) for c in classes if c != "pothole")
    return np.where(pot > 0, t_patch, np.where(crack > 0, t_seal, t_none))


def fill_in_order(order, option, cost, budget):
    """walk stretches in `order`, give each its `option` if it still fits; returns the selection (0 = none)"""
    sel = np.zeros(cost.shape[0], dtype=int)
    left = budget
    for i in order:
        t = option[i]
        if t and cost[i, t] <= left:
            sel[i] = t
            left -= cost[i, t]
    return sel


def worst_order(inv):
    key = inv["damage_score"].fillna(0).to_numpy(float) if "damage_score" in inv else np.zeros(len(inv))
    tie = inv["pothole_frame_share"].fillna(0).to_numpy(float)
    return np.lexsort((-tie, -key))                     # primary: damage_score desc, then pothole share desc


def greedy_ratio(benefit, cost, budget):
    opts = [(benefit[i, t] / cost[i, t], i, t) for i in range(benefit.shape[0]) for t in range(1, benefit.shape[1])
            if cost[i, t] > 0 and benefit[i, t] > 0]
    opts.sort(key=lambda x: -x[0])
    sel, left = np.zeros(benefit.shape[0], dtype=int), budget
    for _, i, t in opts:
        if sel[i] == 0 and cost[i, t] <= left:
            sel[i] = t
            left -= cost[i, t]
    return sel


def unseen_draws(inv, treat, classes, n, sigma=0.5, seed=7):
    """n benefit matrices under random hazard weights and exposure noise (same draws for every method)"""
    rng = np.random.default_rng(seed)
    shares = np.stack([inv[f"{c}_frame_share"].fillna(0).to_numpy(float) for c in classes], axis=1)
    rem = treat[[f"removes_{c}" for c in classes]].to_numpy(float)
    base = np.array([bo.HAZARD[c] for c in classes])
    expo = inv["exposure"].to_numpy(float)
    out = []
    for _ in range(n):
        haz = base * rng.lognormal(0, sigma, len(classes))
        e = expo * rng.lognormal(0, sigma, len(expo))
        out.append(e[:, None] * ((shares * haz) @ rem.T))
    return out


def score(sel, safety, cond, cost, draws, pot_det, rem_pot):
    idx = np.arange(len(sel))
    unseen = [100 * d[idx, sel].sum() / d.max(axis=1).sum() for d in draws if d.max(axis=1).sum() > 0]
    tot_pot = pot_det.sum()
    return {"cost_inr": float(cost[idx, sel].sum()),
            "safety_pct": 100 * safety[idx, sel].sum() / safety.max(axis=1).sum(),
            "condition_pct": 100 * cond[idx, sel].sum() / cond.max(axis=1).sum(),
            "unseen_pct": float(np.mean(unseen)) if unseen else float("nan"),
            "pothole_det_pct": 100 * (pot_det * rem_pot[sel]).sum() / tot_pot if tot_pot else float("nan"),
            "stretches_treated": int((sel > 0).sum())}


def run(inv, risk, treat, budgets, unit_inr=1000.0, n_draws=500, random_draws=200, seed=3, save_plans=None,
        plan_budgets=PAPER_BUDGETS):
    classes = bo.pick_classes(inv)
    inv, treat = bo.load_inputs(inv, risk, treat, classes)
    safety, cond, cost = bo.build_matrices(inv, treat, classes)
    units = np.ceil(cost / unit_inr).astype(int)
    feas = units * unit_inr          # every method checks the budget with the SAME rounded costs as the exact solver
    std = standard_treatment(inv, treat, classes)
    order = worst_order(inv)
    resurf = np.full(len(inv), list(treat["treatment"]).index("resurfacing"))
    resurf[inv["damage_score"].fillna(0).to_numpy(float) <= 0] = 0          # never renew an undamaged stretch
    draws = unseen_draws(inv, treat, classes, n_draws)
    pot_det = inv["pothole_detections"].fillna(0).to_numpy(float) if "pothole_detections" in inv else \
        inv["pothole_frame_share"].fillna(0).to_numpy(float)
    rem_pot = treat["removes_pothole"].to_numpy(float)
    rng = np.random.default_rng(seed)
    rand_orders = [rng.permutation(len(inv)) for _ in range(random_draws)]
    rows = []
    for b in budgets:
        plans = {"mckp_safety": bo.solve_mck(safety, units, int(b // unit_inr))[0],
                 "mckp_condition": bo.solve_mck(cond, units, int(b // unit_inr))[0],
                 "worst_first": fill_in_order(order, std, feas, b),
                 "worst_first_resurface": fill_in_order(order, resurf, feas, b),
                 "greedy_ratio": greedy_ratio(safety, feas, b)}
        for m, sel in plans.items():
            if save_plans and b in plan_budgets:
                Path(save_plans).mkdir(parents=True, exist_ok=True)
                pd.DataFrame({"stretch_id": inv.stretch_id, "treatment": treat.treatment.to_numpy()[sel],
                              "cost_inr": cost[np.arange(len(sel)), sel]}).to_csv(
                    Path(save_plans) / f"plan_{m}_{int(b)}.csv", index=False)
            rows.append({"budget_inr": b, "method": m, **score(sel, safety, cond, cost, draws, pot_det, rem_pot)})
        rs = pd.DataFrame([score(fill_in_order(o, std, feas, b), safety, cond, cost, draws[:50], pot_det, rem_pot)
                           for o in rand_orders])
        rows.append({"budget_inr": b, "method": "random", **rs.mean().to_dict()})
    return pd.DataFrame(rows), float(cost.max(axis=1).sum())


def summarize(curve, ours="mckp_safety", max_budget=None):
    metrics = ["safety_pct", "condition_pct", "unseen_pct", "pothole_det_pct"]
    if max_budget:
        curve = curve[curve.budget_inr <= max_budget]
    s = curve.groupby("method")[metrics].mean().add_suffix("_auc")
    piv = {m: curve.pivot(index="budget_inr", columns="method", values=m) for m in metrics}
    for m in metrics:
        s[f"{m}_ours_ge_share"] = [float((piv[m][ours] >= piv[m][k] - 1e-9).mean()) for k in s.index]
    return s.reset_index()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--risk")
    ap.add_argument("--treatments", default=str(bo.DEFAULT_TREATMENTS))
    ap.add_argument("--points", type=int, default=30, help="budgets on a log grid from Rs 10,000 to resurface-all")
    ap.add_argument("--draws", type=int, default=500)
    ap.add_argument("--random-draws", type=int, default=200)
    ap.add_argument("--save-plans", default=None, help="folder for plan_<method>_<budget>.csv at the paper's budgets "
                    "(the LLM study in notebook 04 uses plan_mckp_safety_400000.csv)")
    ap.add_argument("--out", default="baselines_out")
    a = ap.parse_args(argv)
    inv = pd.read_csv(a.inventory)
    risk = pd.read_csv(a.risk) if a.risk else None
    treat = pd.read_csv(a.treatments)
    full = bo.build_matrices(*bo.load_inputs(inv, risk, treat))[2].max(axis=1).sum()
    grid = sorted(set(np.round(np.geomspace(10_000, full, a.points), -3).tolist() + PAPER_BUDGETS))
    curve, full = run(inv, risk, treat, grid, n_draws=a.draws, random_draws=a.random_draws,
                      save_plans=a.save_plans)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    curve.to_csv(out / "budget_curve.csv", index=False)
    summ = summarize(curve)
    summ.to_csv(out / "summary.csv", index=False)
    low = summarize(curve, max_budget=max(PAPER_BUDGETS))
    low.to_csv(out / "summary_upto_4lakh.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"{len(inv)} stretches, resurface-all Rs {full:,.0f}, {len(grid)} budgets\n")
    print("=== at the paper's budgets (% of maximum) ===")
    sub = curve[curve.budget_inr.isin(PAPER_BUDGETS)]
    for m in ["safety_pct", "unseen_pct", "pothole_det_pct", "condition_pct"]:
        print(f"\n{m}")
        print(sub.pivot(index="budget_inr", columns="method", values=m).round(1).to_string())
    print("\n=== mean over the whole budget grid (normalised area under the curve) and share of budgets where "
          "mckp_safety >= the method ===")
    print(summ.round(3).to_string(index=False))
    print(f"\n=== same, budgets up to Rs {max(PAPER_BUDGETS):,} only (the rule-based methods stop spending above about "
          "this: they never resurface, so the full grid flatters the knapsack methods) ===")
    print(low.round(3).to_string(index=False))
    print(f"\nSaved {out / 'budget_curve.csv'} and {out / 'summary.csv'}")


if __name__ == "__main__":
    main()
