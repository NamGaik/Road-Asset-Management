import itertools

import numpy as np
import pandas as pd

from src.optimize import baselines as bl
from src.optimize import budget_optimizer as bo
from src.optimize.expert_compare import kendall_tau_b, top_k_hit
from src.rag.faithfulness_agreement import cohen_kappa


def _inv(n=25, seed=0):
    inv, risk = bo.synthetic(n, seed)
    inv["damage_score"] = inv[[f"{c}_frame_share" for c in bo.CLASSES]].sum(axis=1)
    inv["pothole_detections"] = np.rint(inv["pothole_frame_share"] * 30)
    return inv, risk


def test_exact_knapsack_never_loses_on_its_own_objective():
    inv, risk = _inv()
    treat = pd.read_csv(bo.DEFAULT_TREATMENTS)
    curve, _ = bl.run(inv, risk, treat, [5_000, 20_000, 60_000, 150_000], n_draws=20, random_draws=10)
    piv = curve.pivot(index="budget_inr", columns="method", values="safety_pct")
    for m in piv.columns:
        assert (piv["mckp_safety"] >= piv[m] - 1e-9).all(), m
    piv = curve.pivot(index="budget_inr", columns="method", values="condition_pct")
    assert (piv["mckp_condition"] >= piv.drop(columns="mckp_condition").max(axis=1) - 1e-9).all()


def test_every_method_respects_the_budget():
    inv, risk = _inv()
    treat = pd.read_csv(bo.DEFAULT_TREATMENTS)
    budgets = [3_000, 30_000, 90_000]
    curve, _ = bl.run(inv, risk, treat, budgets, n_draws=5, random_draws=5)
    assert (curve.cost_inr <= curve.budget_inr + 1e-6).all()


def test_fill_in_order_skips_what_does_not_fit():
    cost = np.array([[0, 5], [0, 3], [0, 4]], float)
    sel = bl.fill_in_order([0, 1, 2], np.array([1, 1, 1]), cost, 8)
    assert list(sel) == [1, 1, 0]


def test_kendall_tau_b_matches_definition():
    assert kendall_tau_b([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0
    assert kendall_tau_b([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    x, y = [1, 2, 2, 3], [1, 3, 2, 2]
    c = d = 0
    for i, j in itertools.combinations(range(4), 2):
        s = np.sign(x[i] - x[j]) * np.sign(y[i] - y[j])
        c += s > 0
        d += s < 0
    assert abs(kendall_tau_b(x, y) - (c - d) / np.sqrt(5 * 5)) < 1e-12


def test_top_k_hit():
    rank = pd.Series({"a": 1, "b": 2, "c": 3, "d": 4})
    assert top_k_hit({"a", "b"}, rank, 2) == 1.0
    assert top_k_hit({"c", "d"}, rank, 2) == 0.0


def test_cohen_kappa():
    a = ["faithful", "minor", "major", "major"]
    assert cohen_kappa(a, a) == 1.0
    assert cohen_kappa(a, a, weighted=True) == 1.0
    # textbook 2x2-style check: agreement equal to chance -> 0
    assert abs(cohen_kappa(["faithful", "major"] * 2, ["faithful", "faithful", "major", "major"])) < 1e-12


def test_second_label_pack_skips_labelled_frames_and_their_neighbours():
    from src.data.make_label_pack import drop_near
    fr = pd.DataFrame({"drive": ["d0"] * 5 + ["d1"] * 2, "image_idx": [f"{i:07d}" for i in range(7)],
                       "cum_dist_m": [0, 5, 20, 40, 60, 5, 30]})
    ex = pd.DataFrame({"drive": ["d0"], "image_idx": ["0000002"]})
    kept = drop_near(fr, ex, 15)
    assert list(kept.image_idx) == ["0000000", "0000003", "0000004", "0000005", "0000006"]   # d1 untouched
