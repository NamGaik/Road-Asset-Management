"""
Run a trained road-damage detector on GPS-tagged drive frames and build the stretch inventory
(pipeline Steps 3-4: detect -> severity -> aggregate per 100 m stretch).

Inputs
    --frames     frames.csv from src.data.idd_loader  (drive, image_idx, latitude, longitude, cum_dist_m, stretch_id ...)
    --stretches  stretches.csv from src.data.idd_loader
    --idd-root   folder containing primary/<drive>/leftCamImgs/*.jpg
    --weights    trained detector, e.g. .../yolo11n_e100/weights/best.pt

Outputs (in --out)
    sampled_frames.csv      frames actually run through the detector
    detections.csv          one row per detection (frame, class, conf, box, size, provisional severity)
    stretch_inventory.csv   one row per stretch with damage columns  <-- the shared stretch table
    damage_map.html         stretches coloured by damage score (if folium installed)
    examples/               a few annotated frames to check by eye

NOTE on counting: one physical pothole is visible in several consecutive frames, so raw detection
counts over-count. Stretch-level damage is therefore expressed as the SHARE of sampled frames that
show each damage type. Counting unique defects needs object tracking (planned later).

NOTE on severity: `severity` is PROVISIONAL, from the box's share of the image area (ignores perspective).
Optional ground-plane size (give --cam-height-m): adds est_width_m / width_class per pothole detection and
pothole_max_width_m / pothole_worst_width_class per stretch. The width cut-offs are the ones IRC:82-2015 uses to
define small/medium/large potholes (clause 7.5.3.4 - verify in the PDF). Depth cannot be measured from video.

NOTE on class sets: works with the 4 RDD classes (runs 1-3) AND the idd4 classes crack/manhole/patch/pothole (run 4).
manhole / patch are reported (<class>_frame_share) but are NOT damage: they never enter damage_score or worst_severity.
Every table has pothole_frame_share and crack_frame_share (a frame counts if ANY crack class fired in it).

NOTE on image size: the default is --imgsz 1280, the setting that scored best on the hand-labelled IDD frames
(640 was the old default). Every run also writes run_meta.json (weights, imgsz, conf, versions) for the report.

Usage (CPU is fine):
    python -m src.pipeline.detect_stretches --frames .../frames.csv --stretches .../stretches.csv \
        --idd-root /content/idd --weights .../best.pt --out /content/stretch_inventory
"""
import argparse
import json
import math
from datetime import date
from pathlib import Path

import pandas as pd

from src.pipeline.ground_plane import est_width_m, width_class
from src.pipeline.schema import CLASS_WEIGHT, canonical, group_of, is_damage

CLASSES = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]   # kept for old imports
# IRC:82-2015 clause 7.5.3.4 pothole definition (small ~200 mm wide, medium ~500 mm wide) - VERIFY in the PDF
POTHOLE_SMALL_MAX_M, POTHOLE_MEDIUM_MAX_M = 0.2, 0.5
SEVERITY_RANK = {"none": 0, "low": 1, "medium": 2, "high": 3}


def sample_by_distance(frames: pd.DataFrame, every_m: float) -> pd.DataFrame:
    """Keep one frame every `every_m` metres of travel (drops near-duplicate stationary frames)."""
    keep = []
    for _, g in frames.sort_values(["drive", "image_idx"]).groupby("drive", sort=True):
        last = -1e9
        for idx, d in zip(g.index, g["cum_dist_m"]):
            if d - last >= every_m:
                keep.append(idx)
                last = d
    return frames.loc[keep].reset_index(drop=True)


def provisional_severity(area_frac: float, low_max: float, med_max: float) -> str:
    if area_frac < low_max:
        return "low"
    if area_frac < med_max:
        return "medium"
    return "high"


def find_image(idd_primary: Path, drive: str, image_idx) -> Path:
    return idd_primary / drive / "leftCamImgs" / f"{str(image_idx).zfill(7)}.jpg"


def load_model(weights):
    from ultralytics import YOLO
    return YOLO(weights)


def run_detector(model, paths, conf, imgsz, batch, device, examples_dir, n_examples, agnostic_nms=False):
    """Yield (frame_row_index, list_of_detections, (img_w, img_h)). Takes a loaded model so aggregation can be
    tested with a fake model and no GPU."""
    names = model.names
    saved = 0
    for start in range(0, len(paths), batch):
        chunk = paths[start:start + batch]
        results = model.predict([str(p) for _, p in chunk], conf=conf, imgsz=imgsz, device=device,
                                agnostic_nms=agnostic_nms, verbose=False)
        for (row_i, _), r in zip(chunk, results):
            h, w = r.orig_shape
            dets = []
            for c, s, (x1, y1, x2, y2) in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(),
                                              r.boxes.xyxy.tolist()):
                dets.append({"class": names[int(c)], "conf": round(s, 3),
                             "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                             "area_frac": (x2 - x1) * (y2 - y1) / (w * h),
                             "bottom_frac": y2 / h})
            if dets and saved < n_examples and examples_dir is not None:
                r.save(filename=str(examples_dir / f"example_{saved:02d}.jpg"))
                saved += 1
            yield row_i, dets, (w, h)
        print(f"  processed {min(start + batch, len(paths))}/{len(paths)} frames")


def _frame_share(det, inv, classes, n_frames):
    """share of a stretch's sampled frames in which ANY of `classes` was detected"""
    d = det[det["class"].isin(classes)] if len(det) else det
    frames_with = d.groupby("stretch_id")["frame_id"].nunique() if len(d) else pd.Series(dtype=float)
    return (inv["stretch_id"].map(frames_with).fillna(0) / n_frames).round(3)


def aggregate(sampled: pd.DataFrame, det: pd.DataFrame, stretches: pd.DataFrame, classes=None,
              min_frames: int = 10) -> pd.DataFrame:
    """Turn per-detection rows into one row per stretch.

    classes = the detector's class names (model.names values); detections' classes are added automatically.
    Output columns: <class>_detections / <class>_frame_share for every class the model has,
    plus pothole_frame_share and crack_frame_share ALWAYS; worst_severity and damage_score use damage classes only.
    """
    inv = stretches.copy()
    n_frames = sampled.groupby("stretch_id").size().rename("frames_sampled")
    inv = inv.merge(n_frames, on="stretch_id", how="left").fillna({"frames_sampled": 0})
    nf = inv["frames_sampled"].clip(lower=1)
    inv["low_coverage"] = inv["frames_sampled"] < min_frames     # shares from a handful of frames are noise

    names = {str(c) for c in (classes or [])} | (set(det["class"].astype(str)) if len(det) else set())
    raw_by_group = {"pothole": [], "crack": [], "manhole": [], "patch": []}
    for n in sorted(names):
        g = group_of(n)
        if g in raw_by_group:
            raw_by_group[g].append(n)

    scored = []                                   # (canonical class, share column) that enter the damage score
    for n in sorted(names):
        if group_of(n) == "other":
            continue
        d = det[det["class"] == n] if len(det) else det
        inv[f"{canonical(n)}_detections"] = inv["stretch_id"].map(
            d.groupby("stretch_id").size() if len(d) else {}).fillna(0).astype(int)
        inv[f"{canonical(n)}_frame_share"] = _frame_share(det, inv, [n], nf)
        if is_damage(n):
            scored.append(canonical(n))
    for g in ("pothole", "crack"):                # always present, whatever the model's classes were
        inv[f"{g}_frame_share"] = _frame_share(det, inv, raw_by_group[g], nf)
    for g in ("manhole", "patch"):                # only when the model can see them (else 0 would mean 'unknown')
        if raw_by_group[g]:
            inv[f"{g}_frame_share"] = _frame_share(det, inv, raw_by_group[g], nf)

    dmg = det[det["class"].map(is_damage)] if len(det) else det
    if len(dmg):
        worst = dmg.assign(rank=dmg["severity"].map(SEVERITY_RANK)).groupby("stretch_id")["rank"].max()
        inv["worst_severity"] = inv["stretch_id"].map(worst).fillna(0).map({v: k for k, v in SEVERITY_RANK.items()})
    else:
        inv["worst_severity"] = "none"

    if scored:
        total_w = sum(CLASS_WEIGHT[c] for c in scored)
        inv["damage_score"] = (100 * sum(CLASS_WEIGHT[c] * inv[f"{c}_frame_share"] for c in scored) / total_w).round(1)
    else:
        inv["damage_score"] = 0.0

    if len(det) and "est_width_m" in det.columns and det["est_width_m"].notna().any():
        pw = det[(det["class"].map(group_of) == "pothole") & det["est_width_m"].notna()]
        g = pw.groupby("stretch_id")["est_width_m"]
        inv["pothole_median_width_m"] = inv["stretch_id"].map(g.median()).round(3)
        inv["pothole_max_width_m"] = inv["stretch_id"].map(g.max()).round(3)
        inv["pothole_worst_width_class"] = inv["pothole_max_width_m"].map(
            lambda w: width_class(w, POTHOLE_SMALL_MAX_M, POTHOLE_MEDIUM_MAX_M))
    return inv


def save_map(inv: pd.DataFrame, frames: pd.DataFrame, out: Path):
    try:
        import folium
    except ImportError:
        print("(pip install folium for the damage map)")
        return
    m = folium.Map(location=[frames.latitude.mean(), frames.longitude.mean()], zoom_start=15,
                   tiles="Esri.WorldStreetMap")  # OSM tiles refuse pages opened from a file (HTTP 403)

    def colour(score):
        return "#1D9E75" if score < 5 else "#EF9F27" if score < 15 else "#E24B4A"

    for _, s in inv.iterrows():
        pts = frames[frames.stretch_id == s.stretch_id][["latitude", "longitude"]].values.tolist()
        if len(pts) < 2:
            continue
        tip = (f"{s.stretch_id} | score {s.damage_score} | worst {s.worst_severity}<br>"
               f"pothole frames {s.pothole_frame_share:.0%}, crack frames {s.crack_frame_share:.0%}")
        folium.PolyLine(pts, weight=7, color=colour(s.damage_score), tooltip=tip).add_to(m)
    m.save(str(out / "damage_map.html"))
    print(f"Saved {out / 'damage_map.html'}  (green <5, amber 5-15, red >=15 - provisional thresholds)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--stretches", required=True)
    ap.add_argument("--idd-root", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", default="data/stretch_inventory")
    ap.add_argument("--every-m", type=float, default=3.0, help="sample one frame per N metres driven")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=1280,
                    help="inference size. 1280 scored best on the hand-labelled IDD frames (old default was 640)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="'cpu', '0' for GPU; default = auto")
    ap.add_argument("--agnostic-nms", action="store_true",
                    help="one box per object across classes (useful with the 4-class manhole/patch/pothole model)")
    ap.add_argument("--sev-low-max", type=float, default=0.005, help="box < 0.5%% of image = low")
    ap.add_argument("--sev-med-max", type=float, default=0.02, help="box < 2%% of image = medium, else high")
    ap.add_argument("--cam-height-m", type=float, default=None,
                    help="camera height above the road (m); enables est_width_m / width classes (see ground_plane.py)")
    ap.add_argument("--horizon-frac", type=float, default=0.45, help="horizon row as a fraction of image height")
    ap.add_argument("--min-frames", type=int, default=10, help="stretches with fewer sampled frames get low_coverage=True")
    ap.add_argument("--examples", type=int, default=12, help="annotated example frames to save")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "examples").mkdir(parents=True, exist_ok=True)
    frames = pd.read_csv(args.frames, dtype={"image_idx": str})
    stretches = pd.read_csv(args.stretches)

    primary = Path(args.idd_root) / "primary"
    if not primary.exists():
        hits = sorted(p for p in Path(args.idd_root).rglob("primary") if p.is_dir())
        if not hits:
            raise SystemExit(f"No 'primary' folder under {args.idd_root} - unzip IDD first")
        primary = hits[0]

    sampled = sample_by_distance(frames, args.every_m)
    sampled["frame_id"] = sampled["drive"] + "/" + sampled["image_idx"].str.zfill(7)
    paths = [(i, find_image(primary, d, x)) for i, d, x in zip(sampled.index, sampled.drive, sampled.image_idx)]
    missing = sum(not p.exists() for _, p in paths)
    print(f"{len(frames)} GPS frames -> {len(sampled)} sampled (one per {args.every_m} m). Missing images: {missing}")
    if missing:
        raise SystemExit("Some images are missing - check --idd-root")
    sampled.to_csv(out / "sampled_frames.csv", index=False)

    model = load_model(args.weights)
    model_classes = [model.names[k] for k in sorted(model.names)]
    print(f"Model classes: {model_classes} | imgsz {args.imgsz} | conf {args.conf}")
    rows = []
    for row_i, dets, (w, h) in run_detector(model, paths, args.conf, args.imgsz, args.batch, args.device,
                                            out / "examples", args.examples, args.agnostic_nms):
        f = sampled.loc[row_i]
        for d in dets:
            d.update({"frame_id": f.frame_id, "drive": f.drive, "stretch_id": f.stretch_id,
                      "latitude": f.latitude, "longitude": f.longitude,
                      "severity": provisional_severity(d["area_frac"], args.sev_low_max, args.sev_med_max)})
            if args.cam_height_m and group_of(d["class"]) == "pothole":
                d["est_width_m"] = est_width_m(d["x1"], d["x2"], d["y2"], w, h, args.cam_height_m, args.horizon_frac)
                d["width_class"] = width_class(d["est_width_m"], POTHOLE_SMALL_MAX_M, POTHOLE_MEDIUM_MAX_M)
            rows.append(d)
    cols = ["frame_id", "drive", "stretch_id", "latitude", "longitude", "class", "conf", "x1", "y1", "x2", "y2",
            "area_frac", "bottom_frac", "severity"] + (["est_width_m", "width_class"] if args.cam_height_m else [])
    det = pd.DataFrame(rows, columns=cols)
    det.to_csv(out / "detections.csv", index=False)

    inv = aggregate(sampled, det, stretches, classes=model_classes, min_frames=args.min_frames)
    inv.to_csv(out / "stretch_inventory.csv", index=False)
    meta = {"date": str(date.today()), "weights": args.weights, "imgsz": args.imgsz, "conf": args.conf,
            "every_m": args.every_m, "model_classes": model_classes, "agnostic_nms": args.agnostic_nms,
            "cam_height_m": args.cam_height_m, "horizon_frac": args.horizon_frac,
            "frames_sampled": int(len(sampled)), "detections": int(len(det))}
    try:
        import ultralytics
        meta["ultralytics"] = ultralytics.__version__
    except Exception:
        pass
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2))

    print(f"\n{len(det)} detections in {det['frame_id'].nunique() if len(det) else 0} frames")
    print(det["class"].value_counts().to_string() if len(det) else "no detections")
    cols = [c for c in ["stretch_id", "frames_sampled", "pothole_frame_share", "crack_frame_share",
                        "worst_severity", "damage_score"] if c in inv.columns]
    print("\nTop 10 most damaged stretches:")
    print(inv.sort_values("damage_score", ascending=False)[cols].head(10).to_string(index=False))
    if inv["low_coverage"].any():
        print(f"(note: {int(inv['low_coverage'].sum())} stretches have < {args.min_frames} sampled frames - low_coverage=True)")
    save_map(inv, frames, out)
    print(f"Saved {out / 'stretch_inventory.csv'} and run_meta.json")


if __name__ == "__main__":
    main()
