"""
In-domain fine-tuning of the pothole detector on IDD footage, evaluated by SPATIAL cross-validation.

Why this exists (diagnosis, Nov 2026):
  * Every model trained only on other datasets (RDD2022 run 3, BharatPotHole, PotholeNet) scores ~0.05-0.11 pothole AP on
    the 198 hand-labelled IDD frames, although they score 0.41-0.53 on their own test sets. Input size, TTA, tiles,
    road-only crops and squashing to Bharat's square format did not close the gap. So the gap is the DATA, not the method.
  * The model has never seen this camera / these roads. In particular it has never been told that the dark repaired
    patches and stains that cover these roads (190 'patch' boxes in 198 frames) are NOT potholes - and those are where its
    false potholes land.
  * The fix tried here: fine-tune the BharatPotHole model with IDD frames added to training (pothole boxes as positives;
    everything else in the frame, incl. patches, becomes background = hard negatives), at a resolution where the small,
    flat IDD potholes stay visible.

The catch: the only IDD labels are the 198 evaluation frames. Training on them and testing on them would be cheating, and
frames 3 m apart show the same pothole. So:
  * frames are grouped into geographic blocks (GPS grid, default 200 m), blocks are split into 2 folds;
  * model A trains on fold-1 frames and is tested on fold-2 frames, model B the other way round;
  * training frames within --buffer-m of ANY test frame (any drive - two drives share roads) are dropped;
  * the two sets of test predictions are pooled, so every labelled frame is scored exactly once by a model that never
    saw that place. Baselines are scored on the same 198 frames.
  Selection of best.pt uses Bharat's validation split, never the IDD test frames.

Steps (Colab; GPU for `train`):
  python -m src.cv.idd_crossval split --export-zips LABELS_DIR --frames frames.csv --out /content/idd_cv
  python -m src.cv.idd_crossval build --cv /content/idd_cv --bharat-yaml /content/bharat/data_bharat.yaml
  python -m src.cv.idd_crossval train --cv /content/idd_cv --fold 0 --base bharat_best.pt --project DRIVE/runs/cv
  python -m src.cv.idd_crossval train --cv /content/idd_cv --fold 1 --base bharat_best.pt --project DRIVE/runs/cv
  python -m src.cv.idd_crossval eval  --cv /content/idd_cv --project DRIVE/runs/cv --baseline run3.pt:1280 --baseline bharat.pt:960:stretch
"""
import argparse
import collections
import json
import math
import random
import shutil
from pathlib import Path

from src.pipeline.eval_labels import (average_precision, evaluate, frame_level, load_export_zips, load_exports,
                                      predict_all, touch_count)

R_EARTH = 6371000.0


# ---------------------------------------------------------------- split
def _frame_key(drive, idx):
    return f"{drive}_{str(idx).zfill(7)}"


def load_gps(frames_csv):
    import pandas as pd
    df = pd.read_csv(frames_csv, dtype={"image_idx": str})
    lat = "latitude" if "latitude" in df else "lat"
    lon = "longitude" if "longitude" in df else "lon"
    return {_frame_key(d, i): (float(a), float(b)) for d, i, a, b in zip(df.drive, df.image_idx, df[lat], df[lon])}


def to_xy(lat, lon, lat0, lon0):
    """metres east / north of (lat0, lon0); fine for a few km"""
    return (math.radians(lon - lon0) * R_EARTH * math.cos(math.radians(lat0)), math.radians(lat - lat0) * R_EARTH)


def gps_for(names, gps):
    """GPS of labelled frames; a frame without GPS gets its nearest GPS-tagged neighbour in the same drive."""
    by_drive = collections.defaultdict(list)
    for k in gps:
        d, i = k.split("_")
        by_drive[d].append((int(i), k))
    for v in by_drive.values():
        v.sort()
    out, missing = {}, []
    for n in names:
        if n in gps:
            out[n] = gps[n]
            continue
        d, i = n.split("_")
        cand = by_drive.get(d)
        if not cand:
            missing.append(n)
            continue
        out[n] = gps[min(cand, key=lambda t: abs(t[0] - int(i)))[1]]
    return out, missing


def assign_folds(xy, pothole_count, block_m, n_folds=2, seed=0):
    """Group frames into block_m x block_m grid cells; give whole cells to folds, balancing potholes, then frames."""
    cells = collections.defaultdict(list)
    for n, (x, y) in xy.items():
        cells[(math.floor(x / block_m), math.floor(y / block_m))].append(n)
    rnd = random.Random(seed)
    order = list(cells)
    rnd.shuffle(order)
    order.sort(key=lambda c: -sum(pothole_count[n] for n in cells[c]))   # stable: ties keep the shuffled order
    load = [[0, 0] for _ in range(n_folds)]
    fold = {}
    for c in order:
        f = min(range(n_folds), key=lambda k: (load[k][0], load[k][1]))
        for n in cells[c]:
            fold[n] = f
        load[f][0] += sum(pothole_count[n] for n in cells[c])
        load[f][1] += len(cells[c])
    return fold, len(cells)


def cmd_split(a):
    frames = load_exports(load_export_zips(a.export_zips))
    gps, missing = gps_for(list(frames), load_gps(a.frames))
    if missing:
        print(f"WARNING: no GPS for {len(missing)} frames (dropped): {missing[:5]}")
    lat0 = sum(v[0] for v in gps.values()) / len(gps)
    lon0 = sum(v[1] for v in gps.values()) / len(gps)
    xy = {n: to_xy(*gps[n], lat0, lon0) for n in gps}
    pot = {n: sum(c == "pothole" for c, _ in frames[n][1]) for n in gps}
    fold, n_cells = assign_folds(xy, pot, a.block_m, seed=a.seed)

    # training frames of fold k = frames of the other folds, minus those near any fold-k frame
    train_sets = {}
    for k in (0, 1):
        test = [xy[n] for n in xy if fold[n] == k]
        keep = [n for n in xy if fold[n] != k and min(math.dist(xy[n], t) for t in test) >= a.buffer_m]
        train_sets[k] = keep
        assert not any(fold[n] == k for n in keep), "leak: a test frame is in its own training set"
    train_sets["all"] = list(xy)        # FINAL model for the inventory: all labelled frames (nothing left to test on)
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    for n in gps:            # the unzipped exports live in temp folders: keep our own copy of each labelled frame
        dst = out / "images" / f"{n}{frames[n][0].suffix}"
        if not dst.exists():
            shutil.copy(frames[n][0], dst)
    meta = {"block_m": a.block_m, "buffer_m": a.buffer_m, "cells": n_cells, "seed": a.seed,
            "fold": fold, "train": train_sets,
            "frames": {n: str((out / "images" / f"{n}{frames[n][0].suffix}").resolve()) for n in gps},
            "labels": {n: frames[n][1] for n in gps}}
    (out / "folds.json").write_text(json.dumps(meta))
    print(f"{len(gps)} labelled frames with GPS in {n_cells} blocks of {a.block_m:.0f} m")
    for k in (0, 1):
        test = [n for n in fold if fold[n] == k]
        print(f"fold {k}: TEST {len(test)} frames / {sum(pot[n] for n in test)} potholes | "
              f"its model TRAINS on {len(train_sets[k])} frames / {sum(pot[n] for n in train_sets[k])} potholes "
              f"(dropped {sum(1 for n in fold if fold[n] != k) - len(train_sets[k])} frames within {a.buffer_m:.0f} m of a test frame)")
    print(f"Saved {out / 'folds.json'}")


# ---------------------------------------------------------------- build
def _yolo_box(b):
    x1, y1, x2, y2 = (min(max(v, 0.0), 1.0) for v in b)
    return f"0 {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"


def clean_label_text(text):
    """Bharat labels mix box rows and polygon rows (Ultralytics then drops the whole image). Turn polygons into boxes."""
    out = []
    for ln in text.splitlines():
        p = ln.split()
        if len(p) == 5:
            out.append(ln.strip())
        elif len(p) >= 7 and len(p) % 2 == 1:
            xs, ys = list(map(float, p[1::2])), list(map(float, p[2::2]))
            out.append(_yolo_box((min(xs), min(ys), max(xs), max(ys))).replace("0 ", p[0] + " ", 1))
    return "\n".join(out) + ("\n" if out else "")


def _bharat_dirs(yaml_path):
    import yaml
    y = yaml.safe_load(Path(yaml_path).read_text())
    root = Path(y["path"])
    return root / y["train"], root / y["val"]


def _link_split(img_dir, n, rnd, dst_img, dst_lab, prefix):
    imgs = sorted(p for p in Path(img_dir).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if n and n < len(imgs):
        imgs = rnd.sample(imgs, n)
    lab_dir = Path(img_dir).parent / "labels"
    for p in imgs:
        name = f"{prefix}{p.stem}"
        (dst_img / f"{name}{p.suffix}").symlink_to(p.resolve())
        lab = lab_dir / f"{p.stem}.txt"
        (dst_lab / f"{name}.txt").write_text(clean_label_text(lab.read_text()) if lab.exists() else "")
    return len(imgs)


def cmd_build(a):
    cv = Path(a.cv)
    meta = json.loads((cv / "folds.json").read_text())
    rnd = random.Random(a.seed)
    btrain, bval = _bharat_dirs(a.bharat_yaml)
    for k in ("0", "1", "all"):
        ds = cv / f"fold{k}"
        if ds.exists():
            shutil.rmtree(ds)
        dirs = {s: (ds / "images" / s, ds / "labels" / s) for s in ("train", "val")}
        for i, l in dirs.values():
            i.mkdir(parents=True)
            l.mkdir(parents=True)
        nb = _link_split(btrain, a.bharat_n, rnd, *dirs["train"], "bh_")
        nv = _link_split(bval, a.val_n, rnd, *dirs["val"], "bhv_")
        n_idd = n_pot = 0
        for n in meta["train"][k]:
            src = Path(meta["frames"][n])
            lines = [_yolo_box(b) for c, b in meta["labels"][n] if c == "pothole"]
            n_pot += len(lines)
            for r in range(a.repeat):            # oversample: ~100 IDD frames would vanish among thousands of Bharat images
                (dirs["train"][0] / f"idd_{n}_r{r}{src.suffix}").symlink_to(src.resolve())
                (dirs["train"][1] / f"idd_{n}_r{r}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            n_idd += 1
        (ds / "data.yaml").write_text(f"path: {ds.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: pothole\n")
        print(f"fold {k}: train = {nb} Bharat + {n_idd} IDD frames x{a.repeat} ({n_pot} IDD potholes, the rest of each IDD "
              f"frame is background) | val = {nv} Bharat images | {ds / 'data.yaml'}")


# ---------------------------------------------------------------- train
def cmd_train(a):
    from ultralytics import YOLO
    from src.cv.train import checkpoint_state
    name = f"{a.name}_fold{a.fold}"
    out_dir = Path(a.project) / name
    last = out_dir / "weights" / "last.pt"
    state = checkpoint_state(last)
    if state == "finished":
        print(f"{name} already finished - nothing to do ({out_dir / 'weights' / 'best.pt'})")
        return
    if state == "resumable":
        print(f"Resuming {last}")
        YOLO(str(last)).train(resume=True)
        return
    data = Path(a.cv) / f"fold{a.fold}" / "data.yaml"
    YOLO(a.base).train(data=str(data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, project=str(Path(a.project).resolve()),
                       name=name, exist_ok=True, seed=a.seed, patience=a.patience, optimizer="AdamW", lr0=a.lr0,
                       warmup_epochs=1, close_mosaic=max(1, a.epochs // 5), plots=True)


# ---------------------------------------------------------------- eval
def frame_auc(preds, frames, cls="pothole"):
    return frame_level(preds, frames, cls)[1]


def boot_auc_diff(pa, pb, frames, n=1000, seed=0):
    """paired bootstrap over frames: 95% range of AUROC(a) - AUROC(b)"""
    rnd = random.Random(seed)
    keys = list(frames)
    diffs = []
    for _ in range(n):
        s = [rnd.choice(keys) for _ in keys]
        sub = {f"{i}": frames[k] for i, k in enumerate(s)}
        ra = {f"{i}": pa.get(k, []) for i, k in enumerate(s)}
        rb = {f"{i}": pb.get(k, []) for i, k in enumerate(s)}
        x, y = frame_auc(ra, sub), frame_auc(rb, sub)
        if not (math.isnan(x) or math.isnan(y)):
            diffs.append(x - y)
    diffs.sort()
    return (diffs[int(0.025 * len(diffs))], diffs[int(0.975 * len(diffs)) - 1]) if diffs else (float("nan"),) * 2


def summarize(preds, frames):
    ap = [average_precision(preds, frames, "pothole", t)[0] for t in (0.1, 0.3)]
    _, touched = touch_count(preds, frames, "pothole", 0.25)
    n_gt = sum(c == "pothole" for _, b in frames.values() for c, _ in b)
    r = evaluate(preds, frames, ["pothole"], 0.25, 0.1)["pothole"]
    P, auc, fap, base = frame_level(preds, frames, "pothole")
    return {"AP@0.1": ap[0], "AP@0.3": ap[1], "found@0.25": f"{touched}/{n_gt}",
            "falseP/100fr": 100 * r["fp"] / len(frames),
            "frameAUROC": auc, "frameAP": fap, "chanceAP": base}


def cmd_eval(a):
    meta = json.loads(Path(a.cv, "folds.json").read_text())
    frames = {n: (Path(p), [(c, tuple(b)) for c, b in meta["labels"][n]]) for n, p in meta["frames"].items()}
    results, all_preds = {}, {}
    pooled = {}
    for k in (0, 1):
        w = Path(a.project) / f"{a.name}_fold{k}" / "weights" / "best.pt"
        if not w.exists():
            raise SystemExit(f"missing {w} - train fold {k} first")
        test = {n: frames[n] for n in frames if meta["fold"][n] == k}
        p, _ = predict_all(str(w), test, a.device, a.imgsz)
        pooled.update(p)
    label = f"IDD fine-tuned (cross-val, {a.imgsz})"
    results[label], all_preds[label] = summarize(pooled, frames), pooled
    for spec in a.baseline:
        parts = spec.split(":")
        w, sz, st = parts[0], int(parts[1]) if len(parts) > 1 else 640, len(parts) > 2 and parts[2] == "stretch"
        p, _ = predict_all(w, frames, a.device, sz, stretch=st)
        lab = f"{Path(w).parent.parent.name} ({sz}{', stretched' if st else ''})"
        results[lab], all_preds[lab] = summarize(p, frames), p

    n_pot = sum(c == "pothole" for _, b in frames.values() for c, _ in b)
    print(f"\n=== Pothole results on the same {len(frames)} hand-labelled IDD frames ({n_pot} potholes) ===")
    keys = list(next(iter(results.values())))
    print(f"{'model':40s} " + " ".join(f"{k:>12s}" for k in keys))
    for m, r in results.items():
        print(f"{m:40s} " + " ".join(f"{v:>12.3f}" if isinstance(v, float) else f"{v:>12s}" for v in r.values()))
    print("found@0.25 = potholes with a box on them at confidence >= 0.25 | falseP/100fr = false potholes per 100 frames")
    if len(all_preds) > 1:
        print("\nFrame AUROC difference vs each baseline (paired bootstrap over frames, 95% range):")
        for m in list(all_preds)[1:]:
            lo, hi = boot_auc_diff(all_preds[label], all_preds[m], frames)
            verdict = "better" if lo > 0 else "worse" if hi < 0 else "NOT clearly different (range includes 0)"
            print(f"  fine-tuned - {m}: {lo:+.3f} .. {hi:+.3f}  -> {verdict}")
    print("\nFalse potholes per 100 frames is the most reliable column: it uses all ~190 pothole-free frames,"
          " whereas recall rests on very few potholes.")
    out = Path(a.cv) / "crossval_results.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"Saved {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split")
    s.add_argument("--export-zips", required=True, help="folder with your Label Studio project-*.zip exports")
    s.add_argument("--frames", required=True, help="outputs/idd_stretches/frames.csv (GPS per frame)")
    s.add_argument("--block-m", type=float, default=200.0)
    s.add_argument("--buffer-m", type=float, default=30.0)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="/content/idd_cv")
    b = sub.add_parser("build")
    b.add_argument("--cv", default="/content/idd_cv")
    b.add_argument("--bharat-yaml", required=True)
    b.add_argument("--bharat-n", type=int, default=2500, help="Bharat training images to mix in (0 = all)")
    b.add_argument("--val-n", type=int, default=600)
    b.add_argument("--repeat", type=int, default=8, help="copies of each IDD training frame")
    b.add_argument("--seed", type=int, default=0)
    t = sub.add_parser("train")
    t.add_argument("--cv", default="/content/idd_cv")
    t.add_argument("--fold", required=True, choices=["0", "1", "all"],
                   help="0 / 1 = cross-validation models (to MEASURE); all = final model for the inventory (train it only if 0/1 win)")
    t.add_argument("--base", required=True, help="start weights, e.g. yolo11n_bharat/weights/best.pt")
    t.add_argument("--project", required=True)
    t.add_argument("--name", default="yolo11n_iddft")
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--imgsz", type=int, default=960)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--lr0", type=float, default=0.0005)
    t.add_argument("--patience", type=int, default=8)
    t.add_argument("--seed", type=int, default=42)
    e = sub.add_parser("eval")
    e.add_argument("--cv", default="/content/idd_cv")
    e.add_argument("--project", required=True)
    e.add_argument("--name", default="yolo11n_iddft")
    e.add_argument("--imgsz", type=int, default=960)
    e.add_argument("--baseline", action="append", default=[], help="weights[:imgsz[:stretch]] scored on all frames")
    e.add_argument("--device", default=None)
    a = ap.parse_args()
    {"split": cmd_split, "build": cmd_build, "train": cmd_train, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
