"""
Convert RDD2022 (Pascal VOC XML) to YOLO format for the 4 target classes.

Expected input layout (as distributed per country, e.g. after unzipping India.zip):
    <rdd_root>/<Country>/train/images/*.jpg
    <rdd_root>/<Country>/train/annotations/xmls/*.xml

Only the official *train* split has labels, so we carve our own
train / val / test split from it (seeded, reproducible).

Usage:
    python -m src.cv.convert_rdd2022 --rdd-root /content/RDD2022 \
        --countries India --out data/rdd_india
"""
import argparse
import json
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

# RDD2022 code -> (YOLO id, readable name). Other codes (D43, D44, D50, Repair...) are dropped.
CLASS_MAP = {
    "D00": (0, "longitudinal_crack"),
    "D10": (1, "transverse_crack"),
    "D20": (2, "alligator_crack"),
    "D40": (3, "pothole"),
}
NAMES = [v[1] for v in sorted(CLASS_MAP.values())]

# "idd4": same four classes you labelled on IDD. All crack types merged; D50 (drain/manhole covers) and
# Repair (repair patches) are kept instead of dropped. Alphabetical order = Label Studio's export order.
CLASS_MAP_IDD4 = {"D00": (0, "crack"), "D10": (0, "crack"), "D20": (0, "crack"),
                  "D50": (1, "manhole"), "Repair": (2, "patch"), "D40": (3, "pothole")}
NAMES_IDD4 = ["crack", "manhole", "patch", "pothole"]


def parse_voc(xml_path, class_map=None):
    class_map = class_map or CLASS_MAP
    """Return (width, height, [(cls_id, xc, yc, w, h), ...], Counter of dropped codes)."""
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    W, H = float(size.find("width").text), float(size.find("height").text)
    boxes, dropped = [], Counter()
    for obj in root.findall("object"):
        code = obj.find("name").text.strip()
        if code not in class_map:
            dropped[code] += 1
            continue
        bb = obj.find("bndbox")
        x1, y1, x2, y2 = (float(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        # clip to image and skip degenerate boxes
        x1, x2 = max(0.0, min(x1, x2)), min(W, max(x1, x2))
        y1, y2 = max(0.0, min(y1, y2)), min(H, max(y1, y2))
        if x2 - x1 < 1 or y2 - y1 < 1:
            dropped["degenerate"] += 1
            continue
        boxes.append((class_map[code][0], (x1 + x2) / 2 / W, (y1 + y2) / 2 / H,
                      (x2 - x1) / W, (y2 - y1) / H))
    return W, H, boxes, dropped


def collect(rdd_root, countries):
    items = []
    for c in countries:
        xml_dir = Path(rdd_root) / c / "train" / "annotations" / "xmls"
        if not xml_dir.exists():
            # zips sometimes add extra parent folders: search for <...>/<Country>/train/annotations/xmls
            hits = sorted(Path(rdd_root).rglob(f"{c}/train/annotations/xmls"))
            if not hits:
                raise FileNotFoundError(f"Could not find {c}/train/annotations/xmls under {rdd_root}")
            xml_dir = hits[0]
            print(f"Using {xml_dir}")
        img_dir = xml_dir.parent.parent / "images"
        for xml in sorted(xml_dir.glob("*.xml")):
            img = img_dir / (xml.stem + ".jpg")
            if img.exists():
                items.append((c, img, xml))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rdd-root", required=True)
    ap.add_argument("--countries", nargs="+", default=["India"])
    ap.add_argument("--out", default="data/rdd_india")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--scheme", choices=["rdd4", "idd4"], default="rdd4",
                    help="rdd4 = D00/D10/D20/D40 as 4 classes (runs 1-3); idd4 = crack/manhole/patch/pothole like your IDD labels")
    ap.add_argument("--drop-background", action="store_true",
                    help="drop images with no target-class boxes (default: keep as negatives)")
    ap.add_argument("--extra-train-countries", nargs="*", default=[],
                    help="countries added to TRAIN ONLY (e.g. Japan Czech). val/test stay from --countries, "
                         "so the test set is identical to the --countries-only run")
    ap.add_argument("--extra-max-per-country", type=int, default=0,
                    help="randomly sample at most N images per extra country (0 = all)")
    ap.add_argument("--extra-keep-background", action="store_true",
                    help="keep extra-country images with no target boxes (default: drop them)")
    args = ap.parse_args()

    out = Path(args.out)
    class_map = CLASS_MAP_IDD4 if args.scheme == "idd4" else CLASS_MAP
    names = NAMES_IDD4 if args.scheme == "idd4" else NAMES
    items = collect(args.rdd_root, args.countries)
    print(f"Found {len(items)} labelled images in {args.countries}")

    parsed, dropped_all = [], Counter()
    for c, img, xml in items:
        _, _, boxes, dropped = parse_voc(xml, class_map)
        dropped_all.update(dropped)
        if args.drop_background and not boxes:
            continue
        parsed.append((c, img, boxes))

    random.Random(args.seed).shuffle(parsed)
    n = len(parsed)
    n_test, n_val = int(n * args.test), int(n * args.val)
    splits = {"test": parsed[:n_test], "val": parsed[n_test:n_test + n_val],
              "train": parsed[n_test + n_val:]}

    # Extra countries go to TRAIN only. The split above is computed exactly as in the
    # single-country run (same items, same seed), so val/test are unchanged.
    extra_stats = {}
    for c in args.extra_train_countries:
        rows = []
        for _, img, xml in collect(args.rdd_root, [c]):
            _, _, boxes, dropped = parse_voc(xml, class_map)
            dropped_all.update(dropped)
            if boxes or args.extra_keep_background:
                rows.append((c, img, boxes))
        random.Random(args.seed).shuffle(rows)
        if args.extra_max_per_country:
            rows = rows[:args.extra_max_per_country]
        splits["train"] = splits["train"] + rows
        extra_stats[c] = len(rows)
        print(f"Added {len(rows)} {c} images to train only")

    stats = {}
    for split, rows in splits.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        cnt, bg = Counter(), 0
        for c, img, boxes in rows:
            stem = img.stem if img.stem.startswith(c) else f"{c}_{img.stem}"
            shutil.copy2(img, out / "images" / split / f"{stem}.jpg")
            with open(out / "labels" / split / f"{stem}.txt", "w") as f:
                for b in boxes:
                    f.write(f"{b[0]} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}\n")
                    cnt[names[b[0]]] += 1
            bg += not boxes
        stats[split] = {"images": len(rows), "background_images": bg, "boxes": dict(cnt)}

    yaml = out / "data.yaml"
    yaml.write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n" + "".join(f"  {i}: {nm}\n" for i, nm in enumerate(names)))
    stats["dropped_annotations"] = dict(dropped_all)
    stats["extra_train_images"] = extra_stats
    stats["test_set_from"] = args.countries
    (out / "split_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    print(f"Wrote {yaml}")


if __name__ == "__main__":
    main()
