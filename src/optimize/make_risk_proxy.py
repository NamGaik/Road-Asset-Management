"""
Build stretch_risk.csv (the optimizer's exposure input) from the survey video itself, with a stock COCO-pretrained YOLO.

There is no traffic count or accident record for these IDD streets, so this file is a MEASURED PROXY, not accident data:
  traffic_factor = road users seen per sampled frame (person, bicycle, motorcycle, car, bus, truck) in that stretch,
                   divided by the average over all stretches (1 = average), clipped to [0.25, 4]
  accident_risk  = vulnerable road users (pedestrians, cyclists, two-wheeler riders) per frame in that stretch,
                   divided by the highest stretch value (0 = none seen, 1 = the most exposed stretch)
  The optimizer then uses exposure = traffic_factor * (1 + accident_risk).
Why vulnerable road users: a pothole is most dangerous to two-wheelers and pedestrians. The weighting is an ASSUMPTION
of this project; say so in the report. Counts come from one drive at one time of day: a snapshot, not a traffic survey.

Usage (CPU is fine, ~5 min for ~1,100 frames):
    python -m src.optimize.make_risk_proxy --sampled /content/stretch_inventory/sampled_frames.csv \
        --idd-root /content/idd --out stretch_risk.csv
"""
import argparse
from pathlib import Path

import pandas as pd

ROAD_USERS = ("person", "bicycle", "motorcycle", "car", "bus", "truck")
VULNERABLE = ("person", "bicycle", "motorcycle")


def compute_risk(per_frame: pd.DataFrame) -> pd.DataFrame:
    """per_frame: one row per sampled frame with stretch_id, users, vru (+ optional speed_kmph) -> one row per stretch"""
    agg = {"frames": ("users", "size"), "users_per_frame": ("users", "mean"), "vru_per_frame": ("vru", "mean")}
    if "speed_kmph" in per_frame:
        agg["median_speed_kmph"] = ("speed_kmph", "median")
    g = per_frame.groupby("stretch_id").agg(**agg).reset_index()
    mean_users = g["users_per_frame"].mean()
    g["traffic_factor"] = (g["users_per_frame"] / mean_users).clip(0.25, 4.0) if mean_users > 0 else 1.0
    max_vru = g["vru_per_frame"].max()
    g["accident_risk"] = g["vru_per_frame"] / max_vru if max_vru > 0 else 0.0
    g["source"] = "PROXY from survey video (COCO YOLO road-user counts) - not traffic counts or accident records"
    return g.round(3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sampled", required=True, help="sampled_frames.csv written by src.pipeline.detect_stretches")
    ap.add_argument("--idd-root", required=True)
    ap.add_argument("--weights", default="yolo11n.pt", help="stock COCO model (downloaded automatically)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="stretch_risk.csv")
    a = ap.parse_args()

    from ultralytics import YOLO
    from src.pipeline.detect_stretches import find_image
    s = pd.read_csv(a.sampled, dtype={"image_idx": str})
    primary = Path(a.idd_root) / "primary"
    if not primary.exists():
        hits = sorted(p for p in Path(a.idd_root).rglob("primary") if p.is_dir())
        if not hits:
            raise SystemExit(f"No 'primary' folder under {a.idd_root} - unzip IDD first")
        primary = hits[0]
    paths = [str(find_image(primary, d, x)) for d, x in zip(s.drive, s.image_idx)]
    model = YOLO(a.weights)
    names = model.names
    users, vru = [], []
    for i in range(0, len(paths), a.batch):
        for r in model.predict(paths[i:i + a.batch], imgsz=a.imgsz, conf=a.conf, device=a.device, verbose=False):
            cls = [names[int(c)] for c in r.boxes.cls.tolist()]
            users.append(sum(c in ROAD_USERS for c in cls))
            vru.append(sum(c in VULNERABLE for c in cls))
        print(f"  {min(i + a.batch, len(paths))}/{len(paths)} frames")
    s["users"], s["vru"] = users, vru
    risk = compute_risk(s)
    risk.to_csv(a.out, index=False)
    print(risk.sort_values("traffic_factor", ascending=False).head(10).to_string(index=False))
    print(f"\nSaved {a.out}  ({len(risk)} stretches) - a PROXY: describe it as such in the report")


if __name__ == "__main__":
    main()
