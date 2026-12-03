"""
Convert a Label Studio JSON (or JSON-MIN) export into YOLO label files.
Standard library only - runs with any Python, no installs.

Why use this instead of Label Studio's own "YOLO" export:
  * it works from the raw annotations, so nothing is silently dropped;
  * it tells you which frames were NEVER submitted (unlabelled) instead of writing empty files
    that look like "no damage".

Usage:
    python ls_json_to_yolo.py export.json --out labels_yolo

Output (in --out):
    labels/<frame>.txt   YOLO lines:  class x_center y_center width height   (all 0-1)
                         - empty file  = you SUBMITTED the frame with no boxes (clean road)
                         - frames never submitted/skipped get NO file
    classes.txt          class order used (0=crack 1=manhole 2=patch 3=pothole)
    unlabelled.txt       frames with no submitted annotation (still to do)
"""
import argparse
import collections
import json
import re
from pathlib import Path

CLASSES = ["crack", "manhole", "patch", "pothole"]     # same alphabetical order Label Studio used
UUID_PREFIX = re.compile(r"^[0-9a-fA-F]{8}-")


def frame_name(path: str) -> str:
    stem = Path(path.split("?")[0]).stem          # '/data/upload/1/044dbc02-d0_0000070.jpg' -> '044dbc02-d0_0000070'
    return UUID_PREFIX.sub("", stem)               # -> 'd0_0000070'


def rects_to_yolo(rects):
    """rects: list of dicts with x,y,width,height in PERCENT and 'rectanglelabels'."""
    lines = []
    for r in rects:
        labels = r.get("rectanglelabels") or []
        if not labels or labels[0] not in CLASSES:
            continue
        x, y, w, h = r["x"], r["y"], r["width"], r["height"]
        x, y = max(0.0, x), max(0.0, y)
        w, h = min(w, 100 - x), min(h, 100 - y)
        lines.append(f"{CLASSES.index(labels[0])} {(x + w / 2) / 100:.6f} {(y + h / 2) / 100:.6f} "
                     f"{w / 100:.6f} {h / 100:.6f}")
    return lines


def parse_full(tasks):
    """Standard 'JSON' export -> {frame: (n_boxes_lines or None, status)}"""
    out = {}
    for t in tasks:
        name = frame_name(t["data"].get("image", t["data"].get("img", "")))
        anns = [a for a in t.get("annotations", []) if not a.get("was_cancelled")]
        if not anns:
            cancelled = any(a.get("was_cancelled") for a in t.get("annotations", []))
            out.setdefault(name, (None, "skipped" if cancelled else "unlabelled"))
            continue
        a = max(anns, key=lambda a: a.get("id", 0))          # latest submitted annotation
        rects = [r["value"] for r in a.get("result", []) if r.get("type") == "rectanglelabels"]
        out[name] = (rects_to_yolo(rects), "labelled") if name not in out or out[name][1] != "labelled" \
            else max(out[name], (rects_to_yolo(rects), "labelled"), key=lambda v: len(v[0]))
    return out


def parse_min(rows):
    """'JSON-MIN' export: one row per annotation, boxes under the from_name key."""
    best = {}
    for row in rows:
        name = frame_name(row.get("image", ""))
        rects = []
        for v in row.values():
            if isinstance(v, list) and v and isinstance(v[0], dict) and "rectanglelabels" in v[0]:
                rects += v
        aid = row.get("annotation_id", 0)
        if name not in best or aid >= best[name][0]:
            best[name] = (aid, rects_to_yolo(rects))
    return {k: (v[1], "labelled") for k, v in best.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export_json")
    ap.add_argument("--out", default="labels_yolo")
    args = ap.parse_args()

    data = json.loads(Path(args.export_json).read_text(encoding="utf-8"))
    is_full = bool(data) and "data" in data[0] and "annotations" in data[0]
    result = parse_full(data) if is_full else parse_min(data)
    print(f"Format detected: {'JSON (full)' if is_full else 'JSON-MIN'} | {len(data)} entries | "
          f"{len(result)} unique frames")

    out = Path(args.out)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    counts, status = collections.Counter(), collections.Counter()
    unlabelled = []
    for name, (lines, st) in sorted(result.items()):
        status[st] += 1
        if st != "labelled":
            unlabelled.append(f"{name}  ({st})")
            continue
        (out / "labels" / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        for ln in lines:
            counts[CLASSES[int(ln.split()[0])]] += 1
        status["with boxes" if lines else "submitted EMPTY (no damage)"] += 1
    (out / "classes.txt").write_text("\n".join(CLASSES) + "\n")
    (out / "unlabelled.txt").write_text("\n".join(unlabelled) + ("\n" if unlabelled else ""))

    print("Frames:", {k: v for k, v in status.items()})
    print("Boxes per class:", dict(counts) or "NONE")
    if status["unlabelled"] or status["skipped"]:
        print(f"-> {status['unlabelled'] + status['skipped']} frames have no submitted annotation: see unlabelled.txt")
    print(f"Saved to {out}/")


if __name__ == "__main__":
    main()
