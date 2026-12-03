"""
Cross-dataset test of the pothole detectors: every model is scored on every labelled Indian test set with the SAME
metric code, so "trained on A, tested on B" numbers are directly comparable.

Test sets (all already labelled, nothing new to annotate):
  * RDD2022 India test split   (the converter's fixed split; YOLO folder with data.yaml)
  * BharatPotHole test split   (Roboflow export; data.yaml)
  * IDD: the 198 hand-labelled frames (Label Studio exports)
Metrics, pothole class only:
  AP@0.5 (comparable to mAP50), AP@0.3, frame-level AUROC (does the image contain a pothole?), and counts.
Within-dataset cells (model tested on its own dataset's test split) are marked, the rest are cross-dataset.

Usage (Colab, T4 recommended):
    python -m src.cv.cross_eval \
      --model run3=/path/yolo11n_multi/weights/best.pt:640:rdd --model bharat=/path/yolo11n_bharat/weights/best.pt:640:bharat \
      --set rdd=/content/rdd_india/data.yaml:test --set bharat=/content/bharat/data_bharat.yaml:test \
      --idd-labels DRIVE/outputs/labels --idd-imgsz 1280 --out cross_eval.csv
  --model  name=weights:imgsz:home_set   (home_set = the test set from the model's own training data, for marking)
"""
import argparse
import math
import random
from pathlib import Path

import pandas as pd
import yaml

from src.cv.idd_crossval import clean_label_text
from src.pipeline.eval_labels import (average_precision, canon, frame_level, load_export_zips, load_exports,
                                      predict_all)

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def load_yolo_split(data_yaml, split="test", limit=0):
    """-> {stem: (image_path, [(canonical class, (x1,y1,x2,y2) normalised)])}"""
    y = yaml.safe_load(Path(data_yaml).read_text())
    root = Path(y.get("path") or Path(data_yaml).parent)
    if not root.is_absolute():
        root = (Path(data_yaml).parent / root).resolve()
    rel = y.get(split)
    if rel is None:
        raise SystemExit(f"{data_yaml} has no '{split}' split")
    img_dir = (root / rel) if not Path(rel).is_absolute() else Path(rel)
    parts = list(img_dir.parts)
    i = len(parts) - 1 - parts[::-1].index("images")            # .../images/... -> .../labels/...
    lab_dir = Path(*parts[:i], "labels", *parts[i + 1:])
    names = y["names"]
    names = {int(k): v for k, v in names.items()} if isinstance(names, dict) else dict(enumerate(names))
    frames = {}
    for img in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT):
        lab = lab_dir / f"{img.stem}.txt"
        boxes = []
        if lab.exists():
            for ln in clean_label_text(lab.read_text()).splitlines():
                p = ln.split()
                c, x, yc, w, h = int(p[0]), *map(float, p[1:])
                boxes.append((canon(names.get(c, str(c))), (x - w / 2, yc - h / 2, x + w / 2, yc + h / 2)))
        frames[img.stem] = (img, boxes)
        if limit and len(frames) >= limit:
            break
    return frames


def score(preds, frames):
    n_pot = sum(c == "pothole" for _, b in frames.values() for c, _ in b)
    ap5, _ = average_precision(preds, frames, "pothole", 0.5)
    ap3, _ = average_precision(preds, frames, "pothole", 0.3)
    _, auc, _, _ = frame_level(preds, frames, "pothole")
    return {"images": len(frames), "potholes": n_pot, "AP@0.5": ap5, "AP@0.3": ap3, "frame_AUROC": auc}


def frame_groups(keys, block=0):
    """Group near-duplicate video frames into fixed blocks along each drive: names like d2_0001128 with the same drive
    and the same frame_number // block form one group (the same pothole seen from nearby positions). Blocks avoid
    the chaining of a "within gap of the previous frame" rule. block=0 -> every image is its own group. Names without
    a <drive>_<number> pattern are always their own group."""
    import re
    if block <= 0:
        return [[k] for k in keys]
    groups = {}
    for k in keys:
        m = re.match(r"(.+)_(\d+)$", k)
        key = (m.group(1), int(m.group(2)) // block) if m else ("", k)
        groups.setdefault(key, []).append(k)
    return list(groups.values())


def bootstrap_ci(preds, frames, n=1000, seed=0, iou_thr=0.5, block=0):
    """95% percentile intervals for pothole AP@iou_thr and frame AUROC, resampling IMAGES (or groups of
    near-duplicate frames, see frame_groups) with replacement. With few potholes the intervals are wide - report them."""
    rnd = random.Random(seed)
    groups = frame_groups(list(frames), block)
    aps, aucs = [], []
    for _ in range(n):
        s = [k for _ in groups for k in rnd.choice(groups)]
        sub = {f"{i}": frames[k] for i, k in enumerate(s)}
        sp = {f"{i}": preds.get(k, []) for i, k in enumerate(s)}
        a, _ = average_precision(sp, sub, "pothole", iou_thr)
        _, u, _, _ = frame_level(sp, sub, "pothole")
        if not math.isnan(a):
            aps.append(a)
        if not math.isnan(u):
            aucs.append(u)

    def pct(v):
        v = sorted(v)
        return (v[int(0.025 * len(v))], v[max(int(0.975 * len(v)) - 1, 0)]) if v else (float("nan"),) * 2
    (a_lo, a_hi), (u_lo, u_hi) = pct(aps), pct(aucs)
    return {"AP@0.5_lo": a_lo, "AP@0.5_hi": a_hi, "AUROC_lo": u_lo, "AUROC_hi": u_hi}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, help="name=weights:imgsz:home_set")
    ap.add_argument("--set", action="append", default=[], help="name=data.yaml:split")
    ap.add_argument("--idd-labels", default=None, help="folder with the Label Studio project-*.zip exports")
    ap.add_argument("--idd-imgsz", type=int, default=1280, help="image size for the 1920x1080 IDD frames")
    ap.add_argument("--limit", type=int, default=0, help="max images per test set (0 = all)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--bootstrap", type=int, default=0,
                    help="N bootstrap resamples of the images -> 95%% intervals for AP@0.5 and frame AUROC (e.g. 1000)")
    ap.add_argument("--block-frames", type=int, default=0,
                    help="IDD only: frames of the same drive in the same block of this many frame numbers are resampled "
                         "together in the bootstrap (near-duplicates of one pothole). IDD: about 0.4 m per frame number, "
                         "so 80 ~ 30 m. 0 = off")
    ap.add_argument("--out", default="cross_eval.csv")
    a = ap.parse_args()

    sets = {}
    for s in a.set:
        name, rest = s.split("=", 1)
        yml, split = rest.rsplit(":", 1)
        sets[name] = load_yolo_split(yml, split, a.limit)
        print(f"test set {name}: {len(sets[name])} images, "
              f"{sum(c == 'pothole' for _, b in sets[name].values() for c, _ in b)} potholes")
    if a.idd_labels:
        sets["idd"] = load_exports(load_export_zips(a.idd_labels))
        print(f"test set idd: {len(sets['idd'])} frames, "
              f"{sum(c == 'pothole' for _, b in sets['idd'].values() for c, _ in b)} potholes (hand-labelled)")

    rows = []
    for m in a.model:
        name, rest = m.split("=", 1)
        w, sz, home = rest.rsplit(":", 2)
        for sname, frames in sets.items():
            size = a.idd_imgsz if sname == "idd" else int(sz)
            preds, _ = predict_all(w, frames, a.device, size)
            r = {"model": name, "test_set": sname, "imgsz": size,
                 "kind": "within-dataset" if sname == home else "cross-dataset", **score(preds, frames)}
            if a.bootstrap:
                blk = a.block_frames if sname == "idd" else 0
                r.update(bootstrap_ci(preds, frames, a.bootstrap, block=blk))
                r["bootstrap_groups"] = len(frame_groups(list(frames), blk))
            rows.append(r)
            print(f"  {name:10s} on {sname:7s}: AP@0.5 {r['AP@0.5']:.3f} | AP@0.3 {r['AP@0.3']:.3f} | "
                  f"frame AUROC {r['frame_AUROC']:.3f}  ({r['kind']})"
                  + (f"  95% AP [{r['AP@0.5_lo']:.3f}, {r['AP@0.5_hi']:.3f}] AUROC [{r['AUROC_lo']:.3f}, {r['AUROC_hi']:.3f}]"
                     if a.bootstrap else ""))
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print("\n=== Pothole AP@0.5 (rows: model, columns: test set; * = the model's own dataset) ===")
    t = df.assign(v=[f"{x:.3f}{'*' if k == 'within-dataset' else ''}" for x, k in zip(df["AP@0.5"], df["kind"])])
    print(t.pivot(index="model", columns="test_set", values="v").to_string())
    print("\n=== Frame-level AUROC (0.5 = chance) ===")
    print(df.pivot(index="model", columns="test_set", values="frame_AUROC").round(3).to_string())
    print(f"\nSaved {a.out}")


if __name__ == "__main__":
    main()
