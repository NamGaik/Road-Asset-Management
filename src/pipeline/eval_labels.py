"""
Score a trained detector against HAND-LABELLED frames (Label Studio YOLO export folders).

Why: RDD2022 test scores do not tell you how the model behaves on YOUR footage. This does.

Classes in the labels: crack, manhole, patch, pothole.
The detector's three crack types are merged into 'crack'. Classes the model does not have
(manhole, patch for the current model) are reported as ground-truth counts only; the script also
shows which labelled objects the model's FALSE pothole/crack detections land on.

Usage (CPU is fine, ~200 images):
    python -m src.pipeline.eval_labels --export dirA --export dirB --weights best.pt --save-fp fp_examples
    (several --export folders are merged; a LATER --export overrides an earlier one for the same frame)
"""
import argparse
import collections
import csv
import math
import re
from pathlib import Path

GROUP = {"longitudinal_crack": "crack", "transverse_crack": "crack", "alligator_crack": "crack"}
UUID = re.compile(r"^[0-9a-fA-F]{8}-")
CANON = {"pothole": "pothole", "potholes": "pothole", "pot_hole": "pothole",
         "road_damage": "crack", "damage": "crack", "crack": "crack", "cracks": "crack",
         "longitudinal_crack": "crack", "transverse_crack": "crack", "alligator_crack": "crack",
         "manhole": "manhole", "man_hole": "manhole", "maintenance_hole": "manhole", "drain": "manhole",
         "sewer_cover": "manhole", "patch": "patch", "repair": "patch", "repair_patch": "patch"}


def canon(name):
    """map any model's class name onto our four label names (unknown names are kept as they are)"""
    k = re.sub(r"[\s\-]+", "_", str(name).strip().lower())
    return CANON.get(k, k)



def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def cover(p, g):
    """share of the PREDICTION's area that lies inside GT box g"""
    ix = max(0.0, min(p[2], g[2]) - max(p[0], g[0]))
    iy = max(0.0, min(p[3], g[3]) - max(p[1], g[1]))
    pa = (p[2] - p[0]) * (p[3] - p[1])
    return ix * iy / pa if pa > 0 else 0.0


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def load_export_zips(folder):
    """Unzip every project-*-at-<timestamp>-*.zip in `folder` (oldest -> newest) into temp dirs; return the dirs."""
    import tempfile
    import zipfile
    zips = sorted(Path(folder).glob("project-*.zip"), key=lambda p: p.name.split("-at-")[-1])
    if not zips:
        raise SystemExit(f"No project-*.zip label exports in {folder}")
    dirs = []
    for z in zips:
        d = Path(tempfile.mkdtemp(prefix="ls_export_"))
        with zipfile.ZipFile(z) as zf:
            zf.extractall(d)
        dirs.append(str(d))
    print("label exports (oldest -> newest):", [z.name for z in zips])
    return dirs


def load_exports(dirs):
    """-> {frame: (image_path, [(cls, (x1,y1,x2,y2)) ...])}  later dirs override earlier ones."""
    frames = {}
    for d in dirs:
        d = Path(d)
        names = [n for n in (d / "classes.txt").read_text().split() if n]
        for img in sorted((d / "images").iterdir()):
            lab = d / "labels" / (img.stem + ".txt")
            if not lab.exists():
                continue
            boxes = []
            for ln in lab.read_text().splitlines():
                p = ln.split()
                if len(p) != 5:
                    continue
                c, x, y, w, h = int(p[0]), *map(float, p[1:])
                boxes.append((names[c], (x - w / 2, y - h / 2, x + w / 2, y + h / 2)))
            frames[UUID.sub("", img.stem)] = (img, boxes)
    return frames


def _starts(length, size, overlap):
    if length <= size:
        return [0]
    step = max(1, int(size * (1 - overlap)))
    st = list(range(0, length - size + 1, step))
    if st[-1] != length - size:
        st.append(length - size)
    return st


def _crops(im, tile, overlap, roi_top):
    """[(crop, x_off, y_off)] in the pixel space of `im`. roi_top = fraction of the frame height skipped at the top."""
    w, h = im.size
    y0 = int(h * roi_top)
    if not tile:
        return [(im.crop((0, y0, w, h)) if y0 else im, 0, y0)]
    xs = _starts(w, tile, overlap)
    ys = [y0 + y for y in _starts(h - y0, tile, overlap)]
    return [(im.crop((x, y, min(x + tile, w), min(y + tile, h))), x, y) for y in ys for x in xs]


def _merge_nms(dets, iou_thr=0.5):
    """class-wise NMS over detections (name, conf, box) coming from overlapping tiles; keeps the highest score."""
    if len(dets) < 2:
        return dets
    try:
        import torch
        import torchvision
        names = sorted({d[0] for d in dets})
        keep = torchvision.ops.batched_nms(torch.tensor([d[2] for d in dets], dtype=torch.float32),
                                           torch.tensor([d[1] for d in dets]),
                                           torch.tensor([names.index(d[0]) for d in dets]), iou_thr)
        return [dets[i] for i in keep.tolist()]
    except ImportError:                                   # slow pure-python fallback
        out, by = [], collections.defaultdict(list)
        for d in dets:
            by[d[0]].append(d)
        for ds in by.values():
            kept = []
            for d in sorted(ds, key=lambda d: -d[1]):
                if all(iou(d[2], k[2]) < iou_thr for k in kept):
                    kept.append(d)
            out += kept
        return out


def predict_all(weights, frames, device, imgsz=640, batch=16, stretch=False,
                tile=0, overlap=0.2, scale=1.0, roi_top=0.0, tta=False):
    from ultralytics import YOLO
    model = YOLO(weights)
    names = {k: canon(v) for k, v in model.names.items()}
    print('Model classes:', dict(model.names), '-> compared as', names)
    stems = list(frames)
    preds = {}
    use_crops = bool(tile) or roi_top > 0 or scale != 1.0
    if stretch and use_crops:
        raise SystemExit("--stretch cannot be combined with --tile / --roi-top / --tile-scale")
    kw = dict(conf=0.001, device=device, verbose=False, augment=tta)
    if not use_crops:
        for s0 in range(0, len(stems), batch):
            chunk = stems[s0:s0 + batch]
            if stretch:   # squash to a square like BharatPotHole's training images; normalised boxes stay valid
                from PIL import Image
                src = [Image.open(frames[k][0]).convert("RGB").resize((imgsz, imgsz)) for k in chunk]
            else:
                src = [str(frames[k][0]) for k in chunk]
            res = model.predict(src, imgsz=imgsz, **kw)
            for k, r in zip(chunk, res):
                preds[k] = [(names[int(c)], float(sc), tuple(b))
                            for c, sc, b in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxyn.tolist())]
    else:
        from PIL import Image
        for n, k in enumerate(stems, 1):
            im = Image.open(frames[k][0]).convert("RGB")
            if scale != 1.0:
                im = im.resize((int(im.width * scale), int(im.height * scale)))
            w, h = im.size
            crops = _crops(im, tile, overlap, roi_top)
            res = model.predict([c for c, _, _ in crops], imgsz=(tile or imgsz), **kw)
            dets = []
            for (_, xo, yo), r in zip(crops, res):
                for cl, sc, (x0, y0, x1, y1) in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist()):
                    dets.append((names[int(cl)], float(sc), ((x0 + xo) / w, (y0 + yo) / h, (x1 + xo) / w, (y1 + yo) / h)))
            preds[k] = _merge_nms(dets) if len(crops) > 1 else dets
            if n % 50 == 0:
                print(f"  {n}/{len(stems)} frames")
    return preds, set(names.values())


def evaluate(preds, frames, classes, conf_thr, iou_thr):
    res = {c: {"gt": 0, "tp": 0, "fp": 0, "fn": 0, "fp_on": collections.Counter(), "fp_frames": collections.Counter()}
           for c in classes}
    for f, (_, gt) in frames.items():
        P = [p for p in preds.get(f, []) if p[1] >= conf_thr]
        for c in classes:
            G = [g[1] for g in gt if g[0] == c]
            used = set()
            res[c]["gt"] += len(G)
            for p in sorted((p for p in P if p[0] == c), key=lambda p: -p[1]):
                best = None
                for j, g in enumerate(G):
                    if j not in used:
                        v = iou(p[2], g)
                        if v >= iou_thr and (best is None or v > best[0]):
                            best = (v, j)
                if best:
                    used.add(best[1])
                    res[c]["tp"] += 1
                else:
                    res[c]["fp"] += 1
                    res[c]["fp_frames"][f] += 1
                    cov = [(cover(p[2], g[1]), g[0]) for g in gt if g[0] != c]
                    top = max(cov) if cov else (0, None)
                    res[c]["fp_on"][top[1] if top[0] >= 0.5 else "nothing labelled"] += 1
            res[c]["fn"] += len(G) - len(used)
    return res


def average_precision(preds, frames, cls, iou_thr):
    """Threshold-free AP for one class (all-point interpolation), like the mAP used on RDD2022."""
    gts, scored, n_gt = {}, [], 0
    for f, (_, gt) in frames.items():
        gts[f] = [b for c, b in gt if c == cls]
        n_gt += len(gts[f])
        scored += [(p[1], f, p[2]) for p in preds.get(f, []) if p[0] == cls]
    if n_gt == 0:
        return float("nan"), 0
    scored.sort(key=lambda t: -t[0])
    used = {f: set() for f in gts}
    prec, rec, tp = [], [], 0
    for i, (_, f, b) in enumerate(scored, 1):
        best = None
        for j, g in enumerate(gts[f]):
            if j not in used[f]:
                v = iou(b, g)
                if v >= iou_thr and (best is None or v > best[0]):
                    best = (v, j)
        if best:
            used[f].add(best[1])
            tp += 1
        prec.append(tp / i)
        rec.append(tp / n_gt)
    mrec, mpre = [0.0] + rec + [1.0], [0.0] + prec + [0.0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    return sum((mrec[i + 1] - mrec[i]) * mpre[i + 1] for i in range(len(mrec) - 1)), len(scored)


def frame_level(preds, frames, cls):
    """Does the FRAME contain the object? score = highest confidence of that class in the frame.
    Closer to how the stretch table is used than box-level IoU matching. Returns (positives, AUROC, AP, baseline AP)."""
    y, sc = [], []
    for f, (_, gt) in frames.items():
        y.append(any(c == cls for c, _ in gt))
        sc.append(max([p[1] for p in preds.get(f, []) if p[0] == cls], default=0.0))
    P = sum(y)
    N = len(y) - P
    if P == 0 or N == 0:
        return P, float("nan"), float("nan"), float("nan")
    pos = [s_ for s_, t in zip(sc, y) if t]
    neg = [s_ for s_, t in zip(sc, y) if not t]
    auc = sum((1.0 if a > b else 0.5 if a == b else 0.0) for a in pos for b in neg) / (P * N)
    order = sorted(range(len(sc)), key=lambda i: -sc[i])
    tp, prec, rec = 0, [], []
    for r_, i in enumerate(order, 1):
        tp += y[i]
        prec.append(tp / r_)
        rec.append(tp / P)
    mrec, mpre = [0.0] + rec + [1.0], [0.0] + prec + [0.0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    ap = sum((mrec[i + 1] - mrec[i]) * mpre[i + 1] for i in range(len(mrec) - 1))
    return P, auc, ap, P / len(y)


def touch_count(preds, frames, cls, conf_thr, iou_thr=0.1):
    """How many labelled objects have ANY predicted box (any class) on them? (IoU>=0.1 or a centre inside the other box)
    Separates 'the model saw something there' from 'box/class naming differs from my label'."""
    n = hit = 0
    for f, (_, gt) in frames.items():
        P = [p[2] for p in preds.get(f, []) if p[1] >= conf_thr]
        for c, g in gt:
            if c != cls:
                continue
            n += 1
            gx, gy = (g[0] + g[2]) / 2, (g[1] + g[3]) / 2
            for b in P:
                bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                if iou(b, g) >= iou_thr or (g[0] <= bx <= g[2] and g[1] <= by <= g[3]) \
                        or (b[0] <= gx <= b[2] and b[1] <= gy <= b[3]):
                    hit += 1
                    break
    return n, hit


def draw_fp(frames, preds, res, out_dir, conf_thr, n):
    from PIL import Image, ImageDraw
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    score = collections.Counter()
    for c in res:
        score.update(res[c]["fp_frames"])
    for k, (f, _) in enumerate(score.most_common(n)):
        img_path, gt = frames[f]
        im = Image.open(img_path).convert("RGB")
        W, H = im.size
        d = ImageDraw.Draw(im)
        sc = lambda b: (b[0] * W, b[1] * H, b[2] * W, b[3] * H)
        for cls, b in gt:
            d.rectangle(sc(b), outline=(0, 200, 0), width=4)
            d.text((b[0] * W + 4, b[1] * H + 4), cls, fill=(0, 200, 0))
        for cls, conf, b in preds.get(f, []):
            if conf >= conf_thr:
                d.rectangle(sc(b), outline=(255, 0, 0), width=4)
                d.text((b[0] * W + 4, max(b[1] * H - 12, 0)), f"PRED {cls} {conf:.2f}", fill=(255, 0, 0))
        im.resize((960, int(960 * H / W))).save(out_dir / f"fp_{k:02d}_{f}.jpg")
    print(f"Saved up to {n} frames with false positives (green = your label, red = model) to {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="append", default=[], help="Label Studio YOLO export folder (repeatable)")
    ap.add_argument("--export-zips", default=None, help="folder holding project-*.zip exports (alternative to --export)")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--iou", type=float, default=0.3)
    ap.add_argument("--imgsz", type=int, default=640, help="inference size; try 1280 for small objects")
    ap.add_argument("--stretch", action="store_true", help="squash images to imgsz x imgsz (use for models trained on BharatPotHole)")
    ap.add_argument("--tile", type=int, default=0, help="slice frames into tile x tile crops (e.g. 640) and merge; 0 = off")
    ap.add_argument("--tile-overlap", type=float, default=0.2)
    ap.add_argument("--tile-scale", type=float, default=1.0, help="resize the frame by this factor BEFORE tiling/cropping (1.5 = bigger objects)")
    ap.add_argument("--roi-top", type=float, default=0.0, help="skip this fraction of the frame height at the top (e.g. 0.35 = keep the road)")
    ap.add_argument("--tta", action="store_true", help="test-time augmentation (flips/scales)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--save-fp", default=None, help="folder for images showing false positives")
    ap.add_argument("--fp-conf", type=float, default=0.25, help="confidence cut-off used for the false-positive images")
    ap.add_argument("--fp-n", type=int, default=12, help="how many false-positive images to save")
    ap.add_argument("--out", default="eval_summary.csv")
    args = ap.parse_args()

    dirs = list(args.export) + (load_export_zips(args.export_zips) if args.export_zips else [])
    if not dirs:
        raise SystemExit('give --export DIR (repeatable) or --export-zips FOLDER')
    frames = load_exports(dirs)
    gt_counts = collections.Counter(c for _, b in frames.values() for c, _ in b)
    print(f"{len(frames)} labelled frames | ground-truth boxes: {dict(gt_counts)} | inference size {args.imgsz}{' (stretched to square)' if args.stretch else ''}"
          f"{f' | tiles {args.tile}px' if args.tile else ''}{f' | scale x{args.tile_scale}' if args.tile_scale != 1 else ''}{f' | skip top {args.roi_top:.0%}' if args.roi_top else ''}{' | TTA' if args.tta else ''}")
    preds, model_classes = predict_all(args.weights, frames, args.device, args.imgsz, stretch=args.stretch, tile=args.tile,
                                      overlap=args.tile_overlap, scale=args.tile_scale, roi_top=args.roi_top, tta=args.tta)
    classes = [c for c in ("pothole", "crack", "manhole", "patch") if c in model_classes]
    missing = [c for c in ("manhole", "patch") if c not in model_classes]
    if missing:
        print(f"Model has no class for: {missing}  (ground truth has {[gt_counts[c] for c in missing]} boxes)")

    rows = []
    for thr in (0.15, 0.25, 0.35, 0.5):
        res = evaluate(preds, frames, classes, thr, args.iou)
        print(f"\n=== confidence >= {thr}, IoU >= {args.iou} ===")
        print(f"{'class':8s} {'GT':>4s} {'TP':>4s} {'FP':>4s} {'FN':>4s}  precision   recall (95% range)")
        for c in classes:
            r = res[c]
            pr = r["tp"] / (r["tp"] + r["fp"]) if r["tp"] + r["fp"] else float("nan")
            rc = r["tp"] / r["gt"] if r["gt"] else float("nan")
            lo, hi = wilson(r["tp"], r["gt"])
            print(f"{c:8s} {r['gt']:4d} {r['tp']:4d} {r['fp']:4d} {r['fn']:4d}  {pr:9.2f}   {rc:6.2f} ({lo:.2f}-{hi:.2f})")
            rows.append({"conf": thr, "class": c, "gt": r["gt"], "tp": r["tp"], "fp": r["fp"], "fn": r["fn"],
                         "precision": round(pr, 3), "recall": round(rc, 3), "recall_lo": round(lo, 3), "recall_hi": round(hi, 3)})
            if thr == 0.25 and r["fp"]:
                print(f"         false {c} detections sit on: {dict(r['fp_on'])}")

    print("\n=== Threshold-free AP on your labels (compare with RDD2022 test mAP50 = 0.38-0.41) ===")
    print(f"{'class':8s} {'GT':>4s} {'preds':>6s}   AP@IoU0.1  AP@0.3  AP@0.5")
    for c in classes:
        aps = [average_precision(preds, frames, c, t) for t in (0.1, 0.3, 0.5)]
        print(f"{c:8s} {gt_counts[c]:4d} {aps[0][1]:6d}   {aps[0][0]:9.3f} {aps[1][0]:7.3f} {aps[2][0]:7.3f}")
    print("\n=== Does the model put ANY box on your labelled objects? (any class; IoU>=0.1 or centre inside) ===")
    print(f"{'label':8s} {'GT':>4s}   touched at conf>=0.10    touched at conf>=0.25")
    for c in ("pothole", "crack", "manhole"):
        n, h1 = touch_count(preds, frames, c, 0.10)
        _, h2 = touch_count(preds, frames, c, 0.25)
        print(f"{c:8s} {n:4d}   {h1:4d} ({(h1 / n if n else 0):4.0%}){'':11s} {h2:4d} ({(h2 / n if n else 0):4.0%})")
    print("\n=== Frame level: does the frame contain the object? (the way the stretch table uses it) ===")
    print(f"{'class':8s} {'frames with it':>15s}   AUROC (0.5 = chance)   AP (chance = share of such frames)")
    for c in classes:
        P, auc, apf, base = frame_level(preds, frames, c)
        print(f"{c:8s} {P:15d}   {auc:19.3f}   {apf:8.3f} (chance {base:.3f})")
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {args.out}")
    if args.save_fp:
        draw_fp(frames, preds, evaluate(preds, frames, classes, args.fp_conf, args.iou), args.save_fp, args.fp_conf, args.fp_n)


if __name__ == "__main__":
    main()
