from PIL import Image
import math
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.pipeline import detect_stretches as ds
from src.pipeline.ground_plane import calibrate_height, est_width_m, width_class
from src.pipeline.schema import canonical, group_of, is_damage


# ---------- class schemes --------------------------------------------------------------------------------------------
def test_schema_groups():
    assert [group_of(x) for x in ("alligator_crack", "crack", "pothole", "manhole", "repair", "banana")] == \
           ["crack", "crack", "pothole", "manhole", "patch", "other"]
    assert not is_damage("manhole") and not is_damage("patch") and is_damage("crack")
    assert canonical("Repair") == "patch"


def _fake(stretch_ids, n=10):
    sampled = pd.DataFrame([{"stretch_id": s, "frame_id": f"d0/{s}_{i}"} for s in stretch_ids for i in range(n)])
    stretches = pd.DataFrame({"stretch_id": stretch_ids, "length_m": 100.0})
    return sampled, stretches


def _det(cls, frames, sid, sev="medium", **kw):
    return [{"frame_id": f"d0/{sid}_{i}", "stretch_id": sid, "class": cls, "conf": .6, "severity": sev,
             "area_frac": .01, **kw} for i in frames]


def test_four_class_model_cracks_reach_the_damage_score_and_manholes_do_not():
    sampled, stretches = _fake(["a", "b"])
    det = pd.DataFrame(_det("crack", range(6), "a") + _det("manhole", range(8), "b", sev="high"))
    inv = ds.aggregate(sampled, det, stretches, classes=["crack", "manhole", "patch", "pothole"]).set_index("stretch_id")
    assert inv.loc["a", "crack_frame_share"] == 0.6 and inv.loc["a", "damage_score"] > 0     # was 0.0 before the fix
    assert inv.loc["b", "manhole_frame_share"] == 0.8
    assert inv.loc["b", "damage_score"] == 0 and inv.loc["b", "worst_severity"] == "none"    # manholes are not damage
    assert "patch_frame_share" in inv.columns


def test_rdd_model_gets_union_crack_share_and_keeps_old_columns():
    sampled, stretches = _fake(["a"])
    det = pd.DataFrame(_det("longitudinal_crack", [0, 1, 2], "a") + _det("alligator_crack", [2, 3], "a"))
    inv = ds.aggregate(sampled, det, stretches, classes=ds.CLASSES)
    assert inv.loc[0, "crack_frame_share"] == 0.4            # frames 0,1,2,3 (frame 2 has both: counted once)
    assert inv.loc[0, "longitudinal_crack_frame_share"] == 0.3 and inv.loc[0, "alligator_crack_frame_share"] == 0.2
    assert "manhole_frame_share" not in inv.columns          # model cannot see manholes: no misleading 0 column


def test_low_coverage_flag_and_no_detections():
    sampled, stretches = _fake(["a"], n=3)
    inv = ds.aggregate(sampled, pd.DataFrame(columns=["frame_id", "stretch_id", "class", "conf", "severity"]),
                       stretches, classes=["crack", "pothole"])
    assert bool(inv.loc[0, "low_coverage"]) and inv.loc[0, "damage_score"] == 0 and inv.loc[0, "worst_severity"] == "none"


def test_sample_by_distance_skips_standing_still():
    fr = pd.DataFrame({"drive": "d0", "image_idx": [str(i) for i in range(8)],
                       "cum_dist_m": [0, 0, 0, 1, 3.1, 3.1, 6.3, 9.5]})
    assert ds.sample_by_distance(fr, 3.0)["cum_dist_m"].tolist() == [0, 3.1, 6.3, 9.5]


# ---------- the detector loop, with a fake model (no GPU, no weights) -------------------------------------------------
class FakeResult:
    def __init__(self, boxes, w=1920, h=1080):
        self.orig_shape = (h, w)
        self.boxes = SimpleNamespace(cls=SimpleNamespace(tolist=lambda: [b[0] for b in boxes]),
                                     conf=SimpleNamespace(tolist=lambda: [b[1] for b in boxes]),
                                     xyxy=SimpleNamespace(tolist=lambda: [list(b[2]) for b in boxes]))

    def save(self, filename):
        Path(filename).write_bytes(b"x")


class FakeModel:
    names = {0: "crack", 1: "manhole", 2: "patch", 3: "pothole"}

    def predict(self, paths, **kw):
        self.kw = kw
        return [FakeResult([(3, .7, (900, 800, 1000, 900))] if "hit" in str(p) else []) for p in paths]


def test_run_detector_passes_settings_and_returns_boxes(tmp_path):
    m = FakeModel()
    paths = [(0, tmp_path / "hit.jpg"), (1, tmp_path / "miss.jpg")]
    out = list(ds.run_detector(m, paths, 0.25, 1280, 16, "cpu", tmp_path, 5, agnostic_nms=True))
    assert m.kw["imgsz"] == 1280 and m.kw["agnostic_nms"] is True
    (i0, d0, wh), (i1, d1, _) = out
    assert wh == (1920, 1080) and d0[0]["class"] == "pothole" and d1 == []
    assert abs(d0[0]["area_frac"] - 100 * 100 / (1920 * 1080)) < 1e-9 and (tmp_path / "example_00.jpg").exists()


def test_default_image_size_is_the_validated_1280():
    import inspect
    src = inspect.getsource(ds.main)
    assert '"--imgsz", type=int, default=1280' in src


# ---------- ground plane: simulate a pinhole camera and recover the size ----------------------------------------------
def _project_pothole(width_m, z_near, cam_h, f, img_w, img_h, horizon_frac, length_m=0.6):
    """box (pixels) of a width_m x length_m rectangle on the road whose near edge is z_near metres ahead"""
    yh, cx = horizon_frac * img_h, img_w / 2
    z_far = z_near + length_m
    row = lambda z: yh + f * cam_h / z
    y2, y1 = row(z_near), row(z_far)
    half_near = f * (width_m / 2) / z_near                      # the near edge is the widest part of the box
    return cx - half_near, y1, cx + half_near, y2


def test_width_estimate_recovers_true_size_at_any_distance():
    for width in (0.2, 0.5, 0.9):
        for z in (5, 9, 15):
            for hf in (0.40, 0.50):
                x1, y1, x2, y2 = _project_pothole(width, z, 1.3, 1000, 1920, 1080, hf)
                assert abs(est_width_m(x1, x2, y2, 1920, 1080, 1.3, hf) - width) < 1e-6


def test_width_is_nan_above_the_horizon_and_calibration_recovers_camera_height():
    assert math.isnan(est_width_m(100, 200, 400, 1920, 1080, 1.3, 0.45))       # bottom edge above the horizon: not on the road
    true_h, rng = 1.45, np.random.default_rng(0)
    samples = []
    for z in rng.uniform(5, 14, 40):
        x1, y1, x2, y2 = _project_pothole(0.6, z, true_h, 1000, 1920, 1080, 0.45, length_m=0.6)
        samples.append(((x2 - x1) * (1 + rng.normal(0, .05)), y2, 1080))        # 5% box noise
    h, (q25, q75) = calibrate_height(samples, 0.6, 0.45)
    assert abs(h - true_h) < 0.06 and q25 <= h <= q75


def test_width_class_cutoffs():
    assert [width_class(w, .2, .5) for w in (.1, .2, .35, .5, .8, float("nan"))] == \
           ["small", "small", "medium", "medium", "large", None]


def test_aggregate_adds_pothole_widths_when_estimated():
    sampled, stretches = _fake(["a"])
    det = pd.DataFrame(_det("pothole", [0, 1], "a", est_width_m=0.3) + _det("pothole", [2], "a", est_width_m=0.6))
    inv = ds.aggregate(sampled, det, stretches, classes=["crack", "pothole"])
    assert inv.loc[0, "pothole_max_width_m"] == 0.6 and inv.loc[0, "pothole_worst_width_class"] == "large"


def test_calibrate_cli_recovers_height_from_label_exports(tmp_path):
    import subprocess
    import sys
    rng = np.random.default_rng(2)
    d = tmp_path / "e0"
    (d / "images").mkdir(parents=True), (d / "labels").mkdir()
    (d / "classes.txt").write_text("crack\nmanhole\npatch\npothole\n")
    for i, z in enumerate(rng.uniform(4, 8, 25)):
        x1, y1, x2, y2 = _project_pothole(0.6, z, 1.4, 1000, 1920, 1080, 0.45, length_m=0.6)
        Image.new("RGB", (1920, 1080)).save(d / "images" / f"d0_{i:07d}.jpg")
        cx, w, yc, h = (x1 + x2) / 2 / 1920, (x2 - x1) / 1920, (y1 + y2) / 2 / 1080, (y2 - y1) / 1080
        (d / "labels" / f"d0_{i:07d}.txt").write_text(f"1 {cx:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")
    r = subprocess.run([sys.executable, "-m", "src.pipeline.calibrate_ground", "--export", str(d)], capture_output=True,
                       text=True, cwd=Path(__file__).resolve().parents[1])
    assert r.returncode == 0, r.stderr
    est = float(r.stdout.split("camera height ~")[1].split("m")[0])
    assert abs(est - 1.4) < 0.1, r.stdout


def test_pothole_only_model_runs_through_optimizer_and_report(tmp_path):
    """the IDD fine-tuned model has one class; the inventory, optimizer and report must still work"""
    import subprocess, sys
    sampled, stretches = _fake(["a", "b", "c"])
    det = pd.DataFrame(_det("pothole", range(5), "a") + _det("pothole", range(1), "b"))
    inv = ds.aggregate(sampled, det, stretches, classes=["pothole"])
    assert inv.set_index("stretch_id").loc["a", "pothole_frame_share"] == 0.5
    assert "crack_frame_share" in inv.columns
    p = tmp_path / "inv.csv"
    inv.to_csv(p, index=False)
    r = subprocess.run([sys.executable, "-m", "src.optimize.budget_optimizer", "--inventory", str(p),
                        "--out", str(tmp_path / "opt")], capture_output=True, text=True,
                       cwd=Path(__file__).resolve().parents[1])
    assert r.returncode == 0, r.stderr[-800:]
    assert list((tmp_path / "opt").glob("plan_safety_*.csv"))
