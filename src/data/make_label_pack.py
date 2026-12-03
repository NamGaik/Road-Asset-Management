"""
Pick ~N moving, GPS-tagged IDD frames spread EVENLY over every 100 m stretch of every drive,
and package them for hand-labelling (Label Studio / CVAT).

Why evenly spread: gives a fair evaluation set across all drives/stretches, with frames far enough
apart (~15-25 m) to not be near-duplicates. Frames with no damage are kept ON PURPOSE (negatives).

Output (in --out, plus --out.zip):
    images/<drive>_<image_idx>.jpg     the frames to label
    index.csv                          file, drive, image_idx, stretch_id, lat, lon  (join labels to stretches later)
    label_config.xml                   paste into Label Studio: Labeling Setup -> Custom template
    LABELING_RULES.txt                 the class definitions - follow these for every frame

Usage:
    python -m src.data.make_label_pack --frames .../frames.csv --idd-root /content/idd --out /content/label_pack --n 200
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from src.pipeline.detect_stretches import find_image

LABEL_CONFIG = """<View>
  <Image name="image" value="$image"/>
  <RectangleLabels name="label" toName="image">
    <Label value="pothole" background="#E24B4A"/>
    <Label value="crack" background="#EF9F27"/>
    <Label value="manhole" background="#378ADD"/>
    <Label value="patch" background="#1D9E75"/>
  </RectangleLabels>
</View>
"""

RULES = """LABELLING RULES - follow for EVERY frame (consistency matters more than speed)

Classes
  pothole  - bowl-shaped hole or broken surface where material is missing.
  crack    - visible line cracks or a crack network. Box the cracked area.
  manhole  - round or square drain / utility cover (even when flush with the road).
  patch    - smooth repaired area with a different shade or texture from the road around it.

How to label
  1. Label what is clearly visible on the road in the LOWER half of the image (nearest road).
     Ignore tiny or far-away objects in the upper half.
  2. Draw a tight box around each object.
  3. NOT damage - do not label: shadows (tree/building), lane paint, speed breakers, stains, road edges.
  4. Pothole vs patch: smooth and flat = patch. Rough with missing material = pothole.
  5. A frame with NO damage: just press Submit with NO boxes. These "empty" frames are important.
  6. Unsure about an object? Skip it and move on - do not guess. Note the file name if you want to discuss it.
  7. Same rules for all frames and all labellers.
"""


def pick_frames(frames: pd.DataFrame, n: int, min_speed_kmph: float) -> pd.DataFrame:
    moving = frames[frames["speed_kmph"] >= min_speed_kmph]
    sids = sorted(moving["stretch_id"].unique())
    base, extra = divmod(n, len(sids))
    picked = []
    for i, sid in enumerate(sids):
        g = moving[moving.stretch_id == sid].sort_values("cum_dist_m")
        k = min(base + (1 if i < extra else 0), len(g))
        if k == 0:
            continue
        d = g["cum_dist_m"].to_numpy()
        targets = np.linspace(d.min(), d.max(), k)
        idx = np.unique(np.abs(d[:, None] - targets[None, :]).argmin(axis=0))  # nearest frame to each target
        picked.append(g.iloc[idx])
    return pd.concat(picked).reset_index(drop=True)


def drop_near(frames: pd.DataFrame, exclude: pd.DataFrame, gap_m: float) -> pd.DataFrame:
    """remove frames within gap_m (along the drive) of an already-labelled frame, so a second label pack adds NEW
    places, not near-duplicates of the first 198 frames"""
    keep = np.ones(len(frames), dtype=bool)
    ex = exclude.merge(frames[["drive", "image_idx", "cum_dist_m"]], on=["drive", "image_idx"], how="inner")
    for drive, g in ex.groupby("drive"):
        m = (frames["drive"] == drive).to_numpy()
        d = frames.loc[m, "cum_dist_m"].to_numpy()
        near = (np.abs(d[:, None] - g["cum_dist_m"].to_numpy()[None, :]) <= gap_m).any(axis=1)
        keep[np.flatnonzero(m)[near]] = False
    return frames[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True, help="frames.csv from src.data.idd_loader")
    ap.add_argument("--idd-root", required=True)
    ap.add_argument("--out", default="label_pack")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--min-speed", type=float, default=3.0, help="skip frames slower than this (km/h)")
    ap.add_argument("--exclude-index", nargs="*", default=[],
                    help="index.csv of earlier label packs: their frames (and frames within --exclude-gap-m) are skipped")
    ap.add_argument("--exclude-gap-m", type=float, default=10.0)
    args = ap.parse_args()

    frames = pd.read_csv(args.frames, dtype={"image_idx": str})
    frames["image_idx"] = frames["image_idx"].str.zfill(7)
    if args.exclude_index:
        ex = pd.concat([pd.read_csv(p, dtype={"image_idx": str}) for p in args.exclude_index])
        ex["image_idx"] = ex["image_idx"].str.zfill(7)
        before = len(frames)
        frames = drop_near(frames, ex[["drive", "image_idx"]], args.exclude_gap_m)
        print(f"excluded {before - len(frames)} frames at or within {args.exclude_gap_m:g} m of {len(ex)} labelled frames")
    pick = pick_frames(frames, args.n, args.min_speed)

    primary = Path(args.idd_root) / "primary"
    if not primary.exists():
        hits = sorted(p for p in Path(args.idd_root).rglob("primary") if p.is_dir())
        if not hits:
            raise SystemExit(f"No 'primary' folder under {args.idd_root}")
        primary = hits[0]

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for _, r in pick.iterrows():
        src = find_image(primary, r["drive"], r["image_idx"])
        if not src.exists():
            raise SystemExit(f"Missing image {src}")
        name = f"{r['drive']}_{r['image_idx']}.jpg"
        shutil.copy2(src, out / "images" / name)
        rows.append({"file": name, "drive": r["drive"], "image_idx": r["image_idx"],
                     "stretch_id": r["stretch_id"], "lat": r["latitude"], "lon": r["longitude"]})
    pd.DataFrame(rows).to_csv(out / "index.csv", index=False)
    (out / "label_config.xml").write_text(LABEL_CONFIG)
    (out / "LABELING_RULES.txt").write_text(RULES)
    zip_path = shutil.make_archive(str(out), "zip", str(out))

    idx = pd.DataFrame(rows)
    print(f"Picked {len(idx)} frames from {idx['stretch_id'].nunique()} stretches")
    print(idx.groupby("drive").size().to_string())
    print(f"Per stretch: min {idx.groupby('stretch_id').size().min()}, max {idx.groupby('stretch_id').size().max()}")
    print(f"Saved {zip_path}")


if __name__ == "__main__":
    main()
