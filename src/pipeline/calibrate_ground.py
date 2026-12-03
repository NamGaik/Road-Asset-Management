"""
Fit the camera height for the ground-plane size estimate from objects of KNOWN size in your own labelled frames
(manhole covers by default), instead of guessing it.

    python -m src.pipeline.calibrate_ground --export-zips <outputs/labels> --known-width-m 0.6 [--horizon-frac 0.45]

!! 0.6 m is an ASSUMPTION about typical round covers. Measure 3-5 covers on your own route with a tape and pass the real
!! number. Square grates / wide drains are not round covers: if your 'manhole' label includes them the spread will be wide.
The printed spread (25th-75th percentile of the per-object heights) tells you how far to trust the result; if it is wide,
treat pothole widths as rough classes only. Output: the value to pass as detect_stretches --cam-height-m.
"""
import argparse

from PIL import Image

from src.pipeline.eval_labels import load_export_zips, load_exports
from src.pipeline.ground_plane import calibrate_height


def collect(frames, cls):
    out = []
    for _, (img_path, gt) in frames.items():
        boxes = [b for c, b in gt if c == cls]
        if not boxes:
            continue
        W, H = Image.open(img_path).size
        out += [((b[2] - b[0]) * W, b[3] * H, H) for b in boxes]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="append", default=[])
    ap.add_argument("--export-zips", default=None)
    ap.add_argument("--cls", default="manhole")
    ap.add_argument("--known-width-m", type=float, default=0.6)
    ap.add_argument("--horizon-frac", type=float, default=0.45)
    ap.add_argument("--min-row-frac", type=float, default=0.6,
                    help="ignore objects whose bottom edge is above this share of the image height (far = noisy)")
    args = ap.parse_args()
    dirs = list(args.export) + (load_export_zips(args.export_zips) if args.export_zips else [])
    if not dirs:
        raise SystemExit("give --export DIR or --export-zips FOLDER")
    samples = [s for s in collect(load_exports(dirs), args.cls) if s[1] >= args.min_row_frac * s[2]]
    print(f"{len(samples)} '{args.cls}' boxes in the lower {1 - args.min_row_frac:.0%} of the frame")
    if len(samples) < 5:
        raise SystemExit("too few labelled objects to calibrate (need at least ~15 for a trustworthy value)")
    h, (q25, q75) = calibrate_height(samples, args.known_width_m, args.horizon_frac)
    print(f"camera height ~ {h:.2f} m  (middle half of objects: {q25:.2f} - {q75:.2f} m) assuming {args.cls} width "
          f"{args.known_width_m} m and horizon at {args.horizon_frac:.0%} of the image height")
    if len(samples) < 15 or (q75 - q25) / h > 0.3:
        print("⚠ weak calibration (few objects or wide spread): use pothole widths as rough classes only")
    print(f"--> use:  --cam-height-m {h:.2f} --horizon-frac {args.horizon_frac}")


if __name__ == "__main__":
    main()
