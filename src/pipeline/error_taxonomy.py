"""
Why does the detector fail on IDD? Sorts every pothole error on the hand-labelled frames into buckets.

False alarms (pothole boxes at conf >= --conf that match no labelled pothole):
  sorted AUTOMATICALLY where your labels already say what is there:
    on a labelled repair patch | on a labelled manhole | on a labelled crack
  the rest are marked 'CHECK' with a suggested bucket from position:
    above the road (box centre above --horizon)  -> likely off-road object (wall, sign, chalk drawing on a pavement...)
    on the road, nothing labelled there          -> shadow / stain / wet patch / other: decide by looking
Missed potholes (labelled potholes with no pothole box >= --conf touching them): split by size (small = < --small-area
  of the image) - small/distant vs. clearly visible.

Outputs in --out:
  errors.csv            one row per error with the auto bucket and an empty 'your_bucket' column to fill in
  false_alarms.jpg      numbered crops of the false alarms (with context), auto bucket written on each
  missed.jpg            numbered crops of the missed potholes
  figure_2x2.jpg        4 panels for the report: detected pothole, missed visible pothole, false alarm, missed small one
Usage:
    python -m src.pipeline.error_taxonomy --export-zips LABELS_DIR --weights run3_best.pt --imgsz 1280 --out taxonomy
"""
import argparse
import collections
from pathlib import Path

import pandas as pd

from src.pipeline.eval_labels import cover, iou, load_export_zips, load_exports, predict_all


def touches(b, g, thr=0.1):
    gx, gy = (g[0] + g[2]) / 2, (g[1] + g[3]) / 2
    bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return iou(b, g) >= thr or (g[0] <= bx <= g[2] and g[1] <= by <= g[3]) or (b[0] <= gx <= b[2] and b[1] <= gy <= b[3])


def classify(preds, frames, conf=0.25, horizon=0.45, small_area=0.002):
    """-> (false_alarms, missed, hits): lists of dicts"""
    fa, missed, hits = [], [], []
    for f, (_, gt) in frames.items():
        P = [(c, s, b) for c, s, b in preds.get(f, []) if c == "pothole" and s >= conf]
        pots = [b for c, b in gt if c == "pothole"]
        for _, s, b in P:
            if any(touches(b, g) for g in pots):
                hits.append({"frame": f, "conf": s, "box": b})
                continue
            bucket = None
            for lab in ("patch", "manhole", "crack"):
                if any(cover(b, g) >= 0.3 or iou(b, g) >= 0.1 for c, g in gt if c == lab):
                    bucket = f"on labelled {lab}"
                    break
            if bucket is None:
                bucket = ("CHECK: above the road (off-road object?)" if (b[1] + b[3]) / 2 < horizon
                          else "CHECK: on road, nothing labelled (shadow / stain / wet / other?)")
            fa.append({"frame": f, "conf": round(s, 3), "auto_bucket": bucket, "box": b})
        for g in pots:
            if not any(touches(b, g) for _, _, b in P):
                area = (g[2] - g[0]) * (g[3] - g[1])
                missed.append({"frame": f, "auto_bucket": "small / distant" if area < small_area else "clearly visible",
                               "area_share": round(area, 5), "box": g})
    return fa, missed, hits


def _font(size):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)       # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


def crop(img_path, b, pad=0.6, size=320):
    from PIL import Image, ImageDraw
    im = Image.open(img_path).convert("RGB")
    W, H = im.size
    x1, y1, x2, y2 = b[0] * W, b[1] * H, b[2] * W, b[3] * H
    w, h = max(x2 - x1, 24), max(y2 - y1, 24)
    cx, cy, half = (x1 + x2) / 2, (y1 + y2) / 2, max(w, h) * (0.5 + pad)
    box = (max(0, cx - half), max(0, cy - half), min(W, cx + half), min(H, cy + half))
    c = im.crop(box)
    d = ImageDraw.Draw(c)
    d.rectangle((x1 - box[0], y1 - box[1], x2 - box[0], y2 - box[1]), outline=(255, 0, 0), width=3)
    return c.resize((size, size))


def sheet(items, frames, path, title_fn, cols=5, size=320):
    from PIL import Image, ImageDraw
    if not items:
        return
    rows = (len(items) + cols - 1) // cols
    out = Image.new("RGB", (cols * size, rows * (size + 34)), "white")
    d = ImageDraw.Draw(out)
    for i, it in enumerate(items):
        x, y = (i % cols) * size, (i // cols) * (size + 34)
        out.paste(crop(frames[it["frame"]][0], it["box"], size=size), (x, y))
        d.text((x + 4, y + size + 2), title_fn(i, it)[:44], fill=(0, 0, 0), font=_font(13))
        d.text((x + 4, y + size + 17), title_fn(i, it)[44:90], fill=(0, 0, 0), font=_font(13))
    out.save(path, quality=90)


def figure_2x2(hits, fa, missed, frames, path, size=480, pick=None):
    """4 panels showing the errors that actually occurred: detected / missed (visible) / false alarm / missed (small).
    pick: optional {'b': 'M3', 'c': 'FA2', 'd': 'M7'} to choose panels by the ids on the image sheets."""
    from PIL import Image, ImageDraw
    pick = pick or {}
    byid = {f"FA{i + 1}": x for i, x in enumerate(fa)} | {f"M{i + 1}": x for i, x in enumerate(missed)}
    vis = [m for m in missed if m["auto_bucket"] == "clearly visible"]
    small = [m for m in missed if m["auto_bucket"] != "clearly visible"]
    panels = [("(a) detected pothole", max(hits, key=lambda h: h["conf"]) if hits else None),
              ("(b) missed pothole, clearly visible", byid.get(pick.get("b")) or (max(vis, key=lambda m: m["area_share"]) if vis else None)),
              ("(c) false alarm", byid.get(pick.get("c")) or (max(fa, key=lambda x: x["conf"]) if fa else None)),
              ("(d) missed pothole, small / distant", byid.get(pick.get("d")) or (max(small, key=lambda m: m["area_share"]) if small else None))]
    out = Image.new("RGB", (2 * size, 2 * (size + 56)), "white")
    d = ImageDraw.Draw(out)
    for i, (label, it) in enumerate(panels):
        x, y = (i % 2) * size, (i // 2) * (size + 56)
        if it is not None:
            out.paste(crop(frames[it["frame"]][0], it["box"], size=size), (x, y))
            info = f"[{it['frame']}" + (f", conf {it['conf']:.2f}" if "conf" in it else "") + \
                   (f", {it['auto_bucket']}" if label.startswith("(c)") else "") + "]"
        else:
            info = "(no example)"
        d.text((x + 8, y + size + 6), label, fill=(0, 0, 0), font=_font(20))
        d.text((x + 8, y + size + 31), info, fill=(90, 90, 90), font=_font(15))
    out.save(path, quality=92)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export-zips", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25, help="same threshold as the stretch inventory")
    ap.add_argument("--horizon", type=float, default=0.45, help="boxes centred above this image height = above the road")
    ap.add_argument("--small-area", type=float, default=0.002, help="missed potholes smaller than this image share = small")
    ap.add_argument("--pick", nargs="*", default=[], help="choose figure panels by sheet id, e.g. b=M3 c=FA2 d=M7")
    ap.add_argument("--sheet-n", type=int, default=40, help="max crops on each image sheet (errors.csv lists all)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="taxonomy")
    a = ap.parse_args()

    frames = load_exports(load_export_zips(a.export_zips))
    preds, _ = predict_all(a.weights, frames, a.device, a.imgsz)
    fa, missed, hits = classify(preds, frames, a.conf, a.horizon, a.small_area)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fa.sort(key=lambda x: -x["conf"])
    rows = [{"id": f"FA{i + 1}", "type": "false alarm", "frame": x["frame"], "conf": x["conf"],
             "auto_bucket": x["auto_bucket"], "your_bucket": ""} for i, x in enumerate(fa)]
    rows += [{"id": f"M{i + 1}", "type": "missed pothole", "frame": x["frame"], "conf": "",
              "auto_bucket": x["auto_bucket"], "your_bucket": ""} for i, x in enumerate(missed)]
    pd.DataFrame(rows).to_csv(out / "errors.csv", index=False)
    sheet(fa[:a.sheet_n], frames, out / "false_alarms.jpg", lambda i, x: f"FA{i + 1} conf {x['conf']:.2f} | {x['auto_bucket']}")
    sheet(missed[:a.sheet_n], frames, out / "missed.jpg", lambda i, x: f"M{i + 1} {x['frame']} | {x['auto_bucket']}")
    figure_2x2(hits, fa, missed, frames, out / "figure_2x2.jpg", pick=dict(p.split("=", 1) for p in a.pick))

    n_pot = sum(c == "pothole" for _, b in frames.values() for c, _ in b)
    print(f"{len(frames)} frames, {n_pot} labelled potholes | at conf >= {a.conf}: {len(hits)} correct pothole boxes, "
          f"{len(fa)} false alarms, {len(missed)} missed potholes\n")
    print("FALSE ALARMS by automatic bucket:")
    for k, v in collections.Counter(x["auto_bucket"] for x in fa).most_common():
        print(f"  {v:3d}  {k}")
    print("MISSED POTHOLES:")
    for k, v in collections.Counter(x["auto_bucket"] for x in missed).most_common():
        print(f"  {v:3d}  {k}")
    print(f"\nSaved {out}/errors.csv, false_alarms.jpg, missed.jpg, figure_2x2.jpg"
          "\nOpen false_alarms.jpg: for the 'CHECK' ones, write shadow / stain / wet / off-road / other in errors.csv "
          "(column your_bucket).")


if __name__ == "__main__":
    main()
