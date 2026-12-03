"""
Health check of your Label Studio YOLO exports: counts, box sizes, and suspicious boxes.

Usage:
    python -m src.pipeline.label_check --export-zips /content/drive/MyDrive/GenAI_Capstone_Project/outputs/labels
"""
import argparse
import collections
import statistics as st

from src.pipeline.eval_labels import iou, load_export_zips, load_exports


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="append", default=[])
    ap.add_argument("--export-zips", default=None)
    args = ap.parse_args()
    dirs = list(args.export) + (load_export_zips(args.export_zips) if args.export_zips else [])
    if not dirs:
        raise SystemExit("give --export DIR or --export-zips FOLDER")
    fr = load_exports(dirs)

    counts, frames_with, areas = collections.Counter(), collections.Counter(), collections.defaultdict(list)
    sus_top, sus_tiny, sus_big, dup = [], [], [], []
    for f, (_, gt) in sorted(fr.items()):
        seen = set()
        for c, b in gt:
            a = (b[2] - b[0]) * (b[3] - b[1])
            counts[c] += 1
            areas[c].append(a)
            seen.add(c)
            if (b[1] + b[3]) / 2 < 0.45:
                sus_top.append((f, c))
            if a < 0.0003:
                sus_tiny.append((f, c, round(a, 5)))
            if a > 0.25:
                sus_big.append((f, c, round(a, 3)))
        for c in seen:
            frames_with[c] += 1
        for i, (c1, b1) in enumerate(gt):
            for c2, b2 in gt[i + 1:]:
                if c1 != c2 and iou(b1, b2) > 0.3:
                    dup.append((f, c1, c2))
    n_empty = sum(1 for _, g in fr.values() if not g)
    print(f"{len(fr)} frames | frames with no boxes (clean road): {n_empty}")
    print(f"{'class':8s} {'boxes':>6s} {'frames':>7s}  median area (share of image)")
    for c in ("pothole", "crack", "manhole", "patch"):
        print(f"{c:8s} {counts[c]:6d} {frames_with[c]:7d}  {st.median(areas[c]) if areas[c] else 0:.4f}")
    print("\nSUSPICIOUS BOXES (open these frames in Label Studio and check):")
    print(" centre in the upper 45% of the frame (above the road):", sus_top or "none")
    print(" tiny (area < 0.03% of the image):", sus_tiny or "none")
    print(" huge (area > 25% of the image):", sus_big or "none")
    print(" two DIFFERENT classes on the same spot (IoU > 0.3):", dup or "none")


if __name__ == "__main__":
    main()
