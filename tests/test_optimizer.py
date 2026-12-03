import itertools

import numpy as np
import pandas as pd

from src.optimize import budget_optimizer as bo


def test_dp_is_exact_against_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(120):
        n, T = int(rng.integers(2, 6)), int(rng.integers(2, 4))
        ben = rng.uniform(0, 10, (n, T)); ben[:, 0] = 0
        cost = rng.integers(0, 6, (n, T)); cost[:, 0] = 0
        B = int(rng.integers(0, 15))
        sel, val = bo.solve_mck(ben, cost, B)
        best = max(sum(ben[i, t] for i, t in enumerate(c)) for c in itertools.product(range(T), repeat=n)
                   if sum(cost[i, t] for i, t in enumerate(c)) <= B)
        assert abs(best - val) < 1e-9 and sum(cost[i, t] for i, t in enumerate(sel)) <= B


def _treat():
    return pd.read_csv(bo.DEFAULT_TREATMENTS)


def test_merged_crack_inventory_is_used_not_ignored():
    inv = pd.DataFrame({"stretch_id": ["a", "b"], "length_m": 100.0, "pothole_frame_share": [0.0, 0.0],
                        "crack_frame_share": [0.5, 0.0]})
    classes = bo.pick_classes(inv)
    assert classes == ["pothole", "crack"]
    inv2, tr = bo.load_inputs(inv, None, _treat(), classes)
    safety, cond, cost = bo.build_matrices(inv2, tr, classes)
    assert safety[0].max() > 0 and safety[1].max() == 0          # the cracked stretch has something to gain (old code: 0)


def test_three_type_inventory_keeps_the_old_class_set():
    inv = pd.DataFrame({"stretch_id": ["a"], "length_m": 100.0, **{f"{c}_frame_share": [0.1] for c in bo.SUBTYPES},
                        "pothole_frame_share": [0.1], "crack_frame_share": [0.2]})
    assert bo.pick_classes(inv) == bo.CLASSES


def test_robustness_is_reproducible_and_bounded():
    inv, risk = bo.synthetic(60, 1)
    inv, tr = bo.load_inputs(inv, risk, _treat(), bo.CLASSES)
    safety, cond, cost = bo.build_matrices(inv, tr, bo.CLASSES)
    units = np.ceil(cost / 1000).astype(int)
    B = int(0.2 * cost.max(axis=1).sum() // 1000)
    ss, _ = bo.solve_mck(safety, units, B)
    sc, _ = bo.solve_mck(cond, units, B)
    a = bo.robustness(ss, sc, inv, tr, bo.CLASSES, n=100)
    assert a == bo.robustness(ss, sc, inv, tr, bo.CLASSES, n=100)
    assert 0 <= a["safety_plan_wins_share"] <= 1 and a["gain_pct_p5"] <= a["gain_pct_p50"] <= a["gain_pct_p95"]
