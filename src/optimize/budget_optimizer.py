"""
Safety-weighted maintenance budget optimizer.

For every 100 m stretch pick ONE treatment (none / crack sealing / pothole patching / resurfacing) so that, for a
fixed budget, an objective is maximised EXACTLY (multiple-choice knapsack solved by dynamic programming):
    safety    : safety risk removed = exposure_i * sum_c hazard_c * share_ic * removes_tc
                (potholes hazard 3, alligator 2, longitudinal 1, transverse 1; exposure = traffic_factor*(1+accident_risk))
    condition : plain condition improvement = 100 * mean_c(share_ic * removes_tc)   (equal weights, no traffic/accidents)
                -> this is the BASELINE that mimics "optimise the condition score only"
Both plans are then scored on BOTH measures at the same budget, so the headline result is e.g.
"for the same budget the safety-weighted plan removes X% more safety risk than the condition-only plan".

Inputs
    --inventory   stretch_inventory.csv from src.pipeline.detect_stretches (needs stretch_id, length_m, <class>_frame_share)
    --risk        OPTIONAL stretch_risk.csv: stretch_id, traffic_factor (1 = average), accident_risk (0 = none)   [Teammate 2]
    --treatments  treatments.csv (default: the one next to this file = Maharashtra PWD SSR 2022-23 rates)                                   [Teammate 3]
Outputs (in --out): comparison.csv, plan_<objective>_<budget>.csv

Class sets: works with the 4 RDD crack types (pothole, alligator, longitudinal, transverse) AND with the merged 'crack'
class of the 4-class detector (inventory has crack_frame_share). With a merged crack, treatments.csv may carry
removes_crack; if it does not, removes_crack = mean of the three crack-type columns.

HONEST NOTE on the headline number: the safety-weighted plan maximises safety risk removed and is then scored on safety risk
removed, so it cannot lose on that measure by construction. --robust N re-scores both plans under N random hazard-weight
sets (and exposure noise) that the optimiser did NOT see: that shows whether the gain is real or just fitted to my weights.
It is a sensitivity analysis, not validation against real accident data.

Costs in treatments.csv: Maharashtra PWD SSR 2022-23 item rates excl. GST (items in its 'source' column). The share of
road width treated and the removes_* effectiveness values are ASSUMPTIONS (tested by --robust / --cost-noise).

Usage
    python -m src.optimize.budget_optimizer --inventory stretch_inventory.csv --risk stretch_risk.csv --out opt_out
    python -m src.optimize.budget_optimizer --synthetic 120 --out opt_demo          # SYNTHETIC demo network, not real data
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ["pothole", "alligator_crack", "longitudinal_crack", "transverse_crack"]   # default / synthetic class set
MERGED = ["pothole", "crack"]                                                        # when only a merged crack exists
SUBTYPES = ["alligator_crack", "longitudinal_crack", "transverse_crack"]
HAZARD = {"pothole": 3.0, "alligator_crack": 2.0, "longitudinal_crack": 1.0, "transverse_crack": 1.0,
          "crack": 4.0 / 3.0}
DEFAULT_TREATMENTS = Path(__file__).with_name("treatments.csv")


def pick_classes(inv):
    """Use the 3 crack types when the inventory has them all (old behaviour); otherwise the merged 'crack'."""
    if all(f"{c}_frame_share" in inv.columns for c in SUBTYPES):
        return list(CLASSES)
    if "crack_frame_share" in inv.columns:
        return list(MERGED)
    return list(CLASSES)          # nothing known: all-zero shares, as before


def load_inputs(inv, risk, treat, classes=None):
    inv = inv.copy()
    classes = classes or pick_classes(inv)
    for c in classes:
        col = f"{c}_frame_share"
        if col not in inv.columns:
            inv[col] = 0.0
    if risk is not None:
        inv = inv.merge(risk[["stretch_id", "traffic_factor", "accident_risk"]], on="stretch_id", how="left")
    for col, default in (("traffic_factor", 1.0), ("accident_risk", 0.0)):
        if col not in inv.columns:
            inv[col] = default
        inv[col] = inv[col].fillna(default)
    inv["exposure"] = inv["traffic_factor"] * (1.0 + inv["accident_risk"])
    treat = treat.copy()
    if "crack" in classes and "removes_crack" not in treat.columns:
        treat["removes_crack"] = treat[[f"removes_{c}" for c in SUBTYPES]].mean(axis=1)
    if "none" not in set(treat["treatment"]):
        treat = pd.concat([pd.DataFrame([{"treatment": "none", "cost_per_m": 0, **{f"removes_{c}": 0 for c in classes}}]),
                           treat], ignore_index=True)
    return inv.reset_index(drop=True), treat.reset_index(drop=True)


def build_matrices(inv, treat, classes=None, hazard=None):
    classes = classes or pick_classes(inv)
    hazard = hazard or HAZARD
    shares = np.stack([inv[f"{c}_frame_share"].to_numpy(float) for c in classes], axis=1)       # n x C
    haz = np.array([hazard[c] for c in classes], dtype=float)
    rem = treat[[f"removes_{c}" for c in classes]].to_numpy(float)                                # T x C
    safety = inv["exposure"].to_numpy(float)[:, None] * ((shares * haz) @ rem.T)                  # n x T
    cond = 100.0 * (shares @ rem.T) / len(classes)                                                # n x T
    cost = inv["length_m"].to_numpy(float)[:, None] * treat["cost_per_m"].to_numpy(float)[None, :]  # n x T
    return safety, cond, cost


def solve_mck(benefit, cost_units, budget_units):
    """Exact multiple-choice knapsack: choose exactly one option per row, total cost <= budget, maximise benefit."""
    n, T = benefit.shape
    B = int(budget_units)
    dp = np.zeros(B + 1)
    choice = np.zeros((n, B + 1), dtype=np.int16)
    for i in range(n):
        best = np.full(B + 1, -np.inf)
        arg = np.zeros(B + 1, dtype=np.int16)
        for t in range(T):
            c = int(cost_units[i, t])
            if c > B:
                continue
            cand = np.full(B + 1, -np.inf)
            cand[c:] = dp[:B + 1 - c] + benefit[i, t]
            better = cand > best
            best[better] = cand[better]
            arg[better] = t
        dp = best
        choice[i] = arg
    sel, b = np.zeros(n, dtype=int), B
    for i in range(n - 1, -1, -1):
        t = choice[i, b]
        sel[i] = t
        b -= int(cost_units[i, t])
    return sel, float(dp[B])


def evaluate(sel, safety, cond, cost):
    idx = np.arange(len(sel))
    return safety[idx, sel].sum(), cond[idx, sel].sum(), cost[idx, sel].sum()


def robustness(sel_safety, sel_cond, inv, treat, classes, n=500, sigma=0.5, seed=7):
    """Re-score the two FIXED plans under n random hazard-weight sets (log-normal, relative spread `sigma`) and random
    exposure noise. Returns dict: share of draws where the safety plan removes >= the condition plan, and the
    5th/50th/95th percentile of its relative gain (%). Plans are not re-optimised - that is the point."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(sel_safety))
    base = np.array([HAZARD[c] for c in classes], dtype=float)
    shares = np.stack([inv[f"{c}_frame_share"].to_numpy(float) for c in classes], axis=1)
    rem = treat[[f"removes_{c}" for c in classes]].to_numpy(float)
    expo = inv["exposure"].to_numpy(float)
    gains, wins = [], 0
    for _ in range(n):
        haz = base * rng.lognormal(0.0, sigma, len(classes))
        e = expo * rng.lognormal(0.0, sigma, len(expo))
        ben = e[:, None] * ((shares * haz) @ rem.T)
        a, b = ben[idx, sel_safety].sum(), ben[idx, sel_cond].sum()
        wins += a >= b - 1e-12
        gains.append(100 * (a / b - 1) if b > 0 else 0.0)
    q = np.percentile(gains, [5, 50, 95])
    return {"draws": n, "safety_plan_wins_share": wins / n, "gain_pct_p5": q[0], "gain_pct_p50": q[1], "gain_pct_p95": q[2]}


def detector_noise(inv, treat, classes, cost_units, budget_units, n=200, miss=0.3, fp=0.03, seed=11):
    """What if the detector is wrong? Treat the inventory as the truth, simulate a detector that misses each damaged
    frame with prob `miss` and flags each undamaged frame with prob `fp` (per defect type), RE-PLAN both objectives on
    the noisy inventory, and score the plans on the true one. Returns: share of draws where the safety plan still removes
    >= the condition plan's safety risk, median gain (%), and the median share of the risk reduction a plan made with
    PERFECT detections would achieve."""
    rng = np.random.default_rng(seed)
    frames = inv["frames_sampled"].fillna(31).to_numpy(float) if "frames_sampled" in inv else np.full(len(inv), 31.0)
    frames = np.maximum(frames, 1)
    true_s, true_c, cost = build_matrices(inv, treat, classes)
    best_true, _ = solve_mck(true_s, cost_units, budget_units)
    best_val = true_s[np.arange(len(inv)), best_true].sum()
    wins, gains, kept = 0, [], []
    for _ in range(n):
        noisy = inv.copy()
        for c in classes:
            k = np.rint(inv[f"{c}_frame_share"].fillna(0).to_numpy(float) * frames)
            seen = rng.binomial(k.astype(int), 1 - miss) + rng.binomial((frames - k).astype(int), fp)
            noisy[f"{c}_frame_share"] = seen / frames
        ns, nc, _ = build_matrices(noisy, treat, classes)
        sel_s, _ = solve_mck(ns, cost_units, budget_units)
        sel_c, _ = solve_mck(nc, cost_units, budget_units)
        a = true_s[np.arange(len(inv)), sel_s].sum()
        b = true_s[np.arange(len(inv)), sel_c].sum()
        wins += a >= b - 1e-12
        gains.append(100 * (a / b - 1) if b > 0 else 0.0)
        kept.append(100 * a / best_val if best_val > 0 else 100.0)
    return {"draws": n, "miss": miss, "fp": fp, "wins_share": wins / n, "gain_pct_p50": float(np.median(gains)),
            "pct_of_perfect_p50": float(np.median(kept))}


def cost_noise(safety, cond, cost, budget_inr, unit_inr, base_sel, n=200, spread=0.3, seed=13):
    """What if the rates came from another state's schedule? Multiply each TREATMENT's cost by an independent random
    factor in [1-spread, 1+spread] (so the cost RATIOS between treatments change too), re-plan both objectives at the same
    rupee budget, and report: median overlap (Jaccard) of the treated stretches with the base safety plan, share of
    stretches given the same treatment, and how often the safety plan still removes >= the condition plan's safety risk."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(base_sel))
    base_set = set(np.flatnonzero(base_sel > 0))
    jac, same, wins = [], [], 0
    for _ in range(n):
        f = rng.uniform(1 - spread, 1 + spread, cost.shape[1])
        units = np.ceil(cost * f / unit_inr).astype(int)
        s_sel, _ = solve_mck(safety, units, int(budget_inr // unit_inr))
        c_sel, _ = solve_mck(cond, units, int(budget_inr // unit_inr))
        new_set = set(np.flatnonzero(s_sel > 0))
        u = base_set | new_set
        jac.append(len(base_set & new_set) / len(u) if u else 1.0)
        same.append(float((s_sel == base_sel).mean()))
        wins += safety[idx, s_sel].sum() >= safety[idx, c_sel].sum() - 1e-12
    return {"jaccard_p50": float(np.median(jac)), "jaccard_p5": float(np.percentile(jac, 5)),
            "same_treatment_p50": float(np.median(same)), "wins_share": wins / n}


def synthetic(n, seed):
    rng = np.random.default_rng(seed)
    base = rng.beta(0.6, 4.0, size=n)
    inv = pd.DataFrame({"stretch_id": [f"S{i:03d}" for i in range(n)], "length_m": 100.0})
    for c, k in zip(CLASSES, (1.0, 0.5, 1.2, 0.8)):
        inv[f"{c}_frame_share"] = np.clip(base * k * rng.uniform(0.2, 1.8, n), 0, 1)
    risk = pd.DataFrame({"stretch_id": inv.stretch_id,
                         "traffic_factor": rng.choice([0.5, 1, 2, 4], n, p=[0.4, 0.3, 0.2, 0.1]),
                         "accident_risk": rng.gamma(1.0, 0.5, n) * (rng.random(n) < 0.3)})
    return inv, risk


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventory")
    ap.add_argument("--risk")
    ap.add_argument("--treatments", default=str(DEFAULT_TREATMENTS))
    ap.add_argument("--synthetic", type=int, default=0, help="N stretches of SYNTHETIC demo data (not real)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--budget-fracs", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.5],
                    help="budgets as a fraction of the cost of resurfacing every stretch")
    ap.add_argument("--budget-inr", type=float, nargs="+", default=None, help="explicit budgets in rupees")
    ap.add_argument("--unit-inr", type=float, default=1000.0, help="DP cost resolution in rupees")
    ap.add_argument("--robust", type=int, default=0,
                    help="N random hazard/exposure draws to re-score the two plans (sensitivity analysis)")
    ap.add_argument("--cost-noise", type=int, default=0,
                    help="N draws with each treatment's cost changed by up to +-cost-spread (another state's rates?)")
    ap.add_argument("--cost-spread", type=float, default=0.3)
    ap.add_argument("--detector-noise", type=int, default=0,
                    help="N draws of simulated detector errors (missed + false detections), plans re-made each draw")
    ap.add_argument("--noise-levels", nargs="+", default=["0.3:0.03", "0.6:0.05"],
                    help="miss:false-positive rate per frame, e.g. 0.3:0.03 = 30%% of damaged frames missed, 3%% of clean "
                         "frames flagged")
    ap.add_argument("--out", default="opt_out")
    args = ap.parse_args(argv)

    if args.synthetic:
        inv, risk = synthetic(args.synthetic, args.seed)
        print("!! SYNTHETIC DEMO DATA - results below illustrate the method only; they are NOT findings about real roads !!")
    else:
        if not args.inventory:
            raise SystemExit("give --inventory stretch_inventory.csv (or --synthetic N)")
        inv = pd.read_csv(args.inventory)
        risk = pd.read_csv(args.risk) if args.risk else None
        if risk is None:
            print("note: no --risk file, so exposure = 1 for every stretch (safety weighting then only re-weights defect types)")
    treat = pd.read_csv(args.treatments)
    if treat["source"].astype(str).str.contains("PLACEHOLDER").any():
        print("!! treatments.csv still contains PLACEHOLDER costs - replace with real PWD rates before quoting results !!")
    classes = pick_classes(inv)
    print(f"defect classes used: {classes}")
    inv, treat = load_inputs(inv, risk, treat, classes)
    safety, cond, cost = build_matrices(inv, treat, classes)
    full_cost = cost.max(axis=1).sum()
    budgets = args.budget_inr or [f * full_cost for f in args.budget_fracs]
    cost_units = np.ceil(cost / args.unit_inr).astype(int)
    total_safety, total_cond = safety.max(axis=1).sum(), cond.max(axis=1).sum()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    print(f"{len(inv)} stretches | cost of resurfacing everything: Rs {full_cost:,.0f}")
    print(f"{'budget':>12s}  {'plan':10s} {'cost':>12s} {'safety removed':>15s} {'condition removed':>18s}")
    for bud in budgets:
        res, sels = {}, {}
        for name, ben in (("safety", safety), ("condition", cond)):
            sel, _ = solve_mck(ben, cost_units, int(bud // args.unit_inr))
            sels[name] = sel
            s, c, k = evaluate(sel, safety, cond, cost)
            res[name] = (s, c, k)
            rows.append({"budget_inr": round(bud), "plan": name, "cost_inr": round(k), "safety_removed": s,
                         "condition_removed": c, "safety_removed_pct_of_max": 100 * s / total_safety,
                         "condition_removed_pct_of_max": 100 * c / total_cond})
            pd.DataFrame({"stretch_id": inv.stretch_id, "treatment": treat.treatment.to_numpy()[sel],
                          "cost_inr": cost[np.arange(len(sel)), sel],
                          "safety_removed": safety[np.arange(len(sel)), sel],
                          "condition_removed": cond[np.arange(len(sel)), sel]}).to_csv(
                out / f"plan_{name}_{int(round(bud))}.csv", index=False)
            print(f"{bud:12,.0f}  {name:10s} {k:12,.0f} {s:15.3f} {c:18.3f}")
        if res["condition"][0] > 0:
            print(f"{'':12s}  -> safety-weighted plan removes {100 * (res['safety'][0] / res['condition'][0] - 1):+.1f}% "
                  f"safety risk vs the condition-only plan at the same budget  (true by construction - see --robust)")
        if args.robust:
            rb = robustness(sels["safety"], sels["condition"], inv, treat, classes, args.robust, seed=args.seed)
            rows[-1].update({k: v for k, v in rb.items() if k != "draws"})
            print(f"{'':12s}  -> under {rb['draws']} unseen hazard/exposure draws the safety plan is >= the condition plan in "
                  f"{rb['safety_plan_wins_share']:.0%} of draws; gain {rb['gain_pct_p5']:+.1f}% / {rb['gain_pct_p50']:+.1f}% / "
                  f"{rb['gain_pct_p95']:+.1f}% (5th / median / 95th pct)")
        if args.cost_noise:
            cn = cost_noise(safety, cond, cost, bud, args.unit_inr, sels["safety"], args.cost_noise, args.cost_spread,
                            seed=args.seed)
            rows[-1].update({f"costnoise_{k}": v for k, v in cn.items()})
            print(f"{'':12s}  -> treatment costs each changed by up to +-{args.cost_spread:.0%} ({args.cost_noise} draws): "
                  f"treated stretches overlap the original plan by {cn['jaccard_p50']:.0%} (median; worst 5%: "
                  f"{cn['jaccard_p5']:.0%}); same treatment on {cn['same_treatment_p50']:.0%} of stretches; safety plan "
                  f"still >= condition plan in {cn['wins_share']:.0%}")
        if args.detector_noise:
            for lvl in args.noise_levels:
                m, f = (float(x) for x in lvl.split(":"))
                dn = detector_noise(inv, treat, classes, cost_units, int(bud // args.unit_inr), args.detector_noise,
                                    m, f, seed=args.seed)
                rows[-1].update({f"noise_{lvl}_wins": dn["wins_share"], f"noise_{lvl}_gain_p50": dn["gain_pct_p50"],
                                 f"noise_{lvl}_pct_of_perfect": dn["pct_of_perfect_p50"]})
                print(f"{'':12s}  -> detector errors (miss {m:.0%}, false {f:.0%} of clean frames), {dn['draws']} draws: safety "
                      f"plan still >= condition plan in {dn['wins_share']:.0%}; median gain {dn['gain_pct_p50']:+.1f}%; "
                      f"achieves {dn['pct_of_perfect_p50']:.0f}% of the risk reduction of a plan with perfect detections")
    pd.DataFrame(rows).to_csv(out / "comparison.csv", index=False)
    print(f"\nSaved {out / 'comparison.csv'} and the plan_*.csv files")


if __name__ == "__main__":
    main()
