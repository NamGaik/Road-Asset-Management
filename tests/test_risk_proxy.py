import pandas as pd

from src.optimize.make_risk_proxy import compute_risk


def test_risk_proxy_normalisation():
    pf = pd.DataFrame({"stretch_id": ["a"] * 4 + ["b"] * 4 + ["c"] * 2,
                       "users": [4, 4, 4, 4, 1, 1, 1, 1, 0, 0], "vru": [2, 2, 2, 2, 1, 0, 1, 0, 0, 0],
                       "speed_kmph": [10] * 10})
    r = compute_risk(pf).set_index("stretch_id")
    assert abs(r.traffic_factor.mean() - 1) < 0.2                    # ~1 on average (clipping moves it slightly)
    assert r.loc["a", "accident_risk"] == 1.0 and r.loc["c", "accident_risk"] == 0.0
    assert r.loc["c", "traffic_factor"] == 0.25                      # clipped, never 0 (would erase the stretch)
    assert set(["stretch_id", "traffic_factor", "accident_risk"]) <= set(r.reset_index().columns)


def test_no_road_users_anywhere_gives_neutral_risk():
    pf = pd.DataFrame({"stretch_id": ["a", "b"], "users": [0, 0], "vru": [0, 0]})
    r = compute_risk(pf)
    assert (r.traffic_factor == 1.0).all() and (r.accident_risk == 0.0).all()


def test_detector_noise_with_zero_noise_reproduces_the_plain_result():
    import numpy as np
    from src.optimize import budget_optimizer as bo
    inv, risk = bo.synthetic(30, 3)
    inv["frames_sampled"] = 31
    for c in bo.CLASSES:                                   # shares that are whole frames, as in a real inventory
        inv[f"{c}_frame_share"] = np.rint(inv[f"{c}_frame_share"] * 31) / 31
    treat = pd.read_csv(bo.DEFAULT_TREATMENTS)
    classes = bo.pick_classes(inv)
    inv, treat = bo.load_inputs(inv, risk, treat, classes)
    s, c, cost = bo.build_matrices(inv, treat, classes)
    units = np.ceil(cost / 1000).astype(int)
    sel_s, _ = bo.solve_mck(s, units, 900)
    sel_c, _ = bo.solve_mck(c, units, 900)
    assert s[np.arange(30), sel_c].sum() > 0
    gain = 100 * (s[np.arange(30), sel_s].sum() / s[np.arange(30), sel_c].sum() - 1)
    dn = bo.detector_noise(inv, treat, classes, units, 900, n=5, miss=0.0, fp=0.0)
    assert dn["wins_share"] == 1.0 and abs(dn["pct_of_perfect_p50"] - 100) < 1e-9 and abs(dn["gain_pct_p50"] - gain) < 1e-9


def test_cost_noise_with_zero_spread_keeps_the_plan():
    import numpy as np
    from src.optimize import budget_optimizer as bo
    inv, risk = bo.synthetic(25, 4)
    treat = pd.read_csv(bo.DEFAULT_TREATMENTS)
    classes = bo.pick_classes(inv)
    inv, treat = bo.load_inputs(inv, risk, treat, classes)
    s, c, cost = bo.build_matrices(inv, treat, classes)
    sel, _ = bo.solve_mck(s, np.ceil(cost / 1000).astype(int), 700)
    cn = bo.cost_noise(s, c, cost, 700_000, 1000, sel, n=5, spread=0.0)
    assert cn["jaccard_p50"] == 1.0 and cn["same_treatment_p50"] == 1.0
