"""
One contact-sheet picture of EVERY labelled object of one class, cropped with some context,
so you can judge your own labels at a glance (and send ONE image instead of many).

Usage:
    python -m src.pipeline.gt_sheet --export-zips /content/drive/MyDrive/GenAI_Capstone_Project/outputs/labels --cls pothole --out /content/sheet_pothole.jpg
    (or --export DIR repeated; a later export overrides an earlier one for the same frame)
"""
import argparse
import math

from PIL import Image, ImageDraw

from src.pipeline.eval_labels import load_export_zips, load_exports


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="append", default=[])
    ap.add_argument("--export-zips", default=None)
    ap.add_argument("--cls", default="pothole", help="pothole | crack | manhole | patch")
    ap.add_argument("--out", default="sheet.jpg")
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--cell", type=int, default=300)
    ap.add_argument("--context", type=float, default=3.0, help="crop side = context x the larger box side")
    ap.add_argument("--max", type=int, default=24)
    args = ap.parse_args()

    dirs = list(args.export) + (load_export_zips(args.export_zips) if args.export_zips else [])
    if not dirs:
        raise SystemExit("give --export DIR (repeatable) or --export-zips FOLDER")
    frames = load_exports(dirs)
    items = [(f, img, b) for f, (img, gt) in sorted(frames.items()) for c, b in gt if c == args.cls][:args.max]
    if not items:
        raise SystemExit(f"no '{args.cls}' labels found")
    tiles = []
    for f, img_path, b in items:
        im = Image.open(img_path).convert("RGB")
        W, H = im.size
        x0, y0, x1, y1 = b[0] * W, b[1] * H, b[2] * W, b[3] * H
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        side = max(max(x1 - x0, y1 - y0) * args.context, 160)
        ox, oy = cx - side / 2, cy - side / 2
        crop = im.crop((int(ox), int(oy), int(ox + side), int(oy + side))).resize((args.cell, args.cell))
        k = args.cell / side
        d = ImageDraw.Draw(crop)
        d.rectangle([(x0 - ox) * k, (y0 - oy) * k, (x1 - ox) * k, (y1 - oy) * k], outline=(0, 255, 0), width=2)
        d.rectangle([0, 0, args.cell, 14], fill=(0, 0, 0))
        d.text((3, 1), f"{f}  {int(x1 - x0)}x{int(y1 - y0)}px", fill=(255, 255, 255))
        tiles.append(crop)
    rows = math.ceil(len(tiles) / args.cols)
    sheet = Image.new("RGB", (args.cols * args.cell, rows * args.cell), (30, 30, 30))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % args.cols) * args.cell, (i // args.cols) * args.cell))
    sheet.save(args.out, quality=90)
    print(f"Saved {args.out}: {len(tiles)} labelled '{args.cls}' objects (green box = your label)")


if __name__ == "__main__":
    main()
