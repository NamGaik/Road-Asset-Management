"""
Prepare the BharatPotHole dataset (Kaggle / Roboflow export, YOLOv8 format, ONE class: pothole) for training,
and print statistics so you can compare it with your own IDD labels BEFORE spending GPU time.

Facts from its own data.yaml / README: 7,074 images, 1 class, README says CC BY 4.0 but the Kaggle page lists CC BY-SA 4.0 - we follow CC BY-SA 4.0 (credit the authors),
every image RESIZED TO 640x640 BY STRETCHING (16:9 frames are squashed into a square).

Usage:
    python -m src.data.prepare_bharat --zip /content/drive/MyDrive/.../bharatpothole.zip --out /content/bharat
    python -m src.data.prepare_bharat --dir /path/already/unzipped --out /content/bharat
Writes <out>/data_bharat.yaml  (absolute paths, names: pothole) for src.cv.train.
"""
import argparse
import re
import statistics as st
import zipfile
from pathlib import Path

IDD_MEDIAN_POTHOLE_AREA = 0.0036      # from your own 198 labelled IDD frames (share of the image)


def find_root(base: Path) -> Path:
    hits = sorted(base.rglob("data.yaml"), key=lambda p: len(p.parts))
    if not hits:
        raise SystemExit(f"No data.yaml found under {base}")
    return hits[0].parent


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--zip")
    g.add_argument("--dir")
    ap.add_argument("--out", default="/content/bharat")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.zip:
        print(f"Unzipping {args.zip} ...")
        with zipfile.ZipFile(args.zip) as z:
            z.extractall(out / "raw")
        base = out / "raw"
    else:
        base = Path(args.dir)
    root = find_root(base)
    print("Dataset root:", root)

    yaml_text = (root / "data.yaml").read_text()
    lic = re.search(r"license:\s*(.+)", yaml_text)
    print("License line in data.yaml:", lic.group(1).strip() if lic else "NOT FOUND - check the Kaggle page")
    print("Credit the authors (iWatchRoad / BharatPotHole) in your report.")

    splits = {}
    for key, folder in (("train", "train"), ("val", "valid"), ("test", "test")):
        if not (root / folder / "images").exists():
            raise SystemExit(f"Missing {root / folder / 'images'}")
        splits[key] = folder
    (out / "data_bharat.yaml").write_text(
        f"path: {root.resolve()}\ntrain: train/images\nval: valid/images\ntest: test/images\n"
        "names:\n  0: pothole\n")

    areas, per_img, n_img, n_bg, classes = [], [], 0, 0, set()
    for key, folder in splits.items():
        imgs = [p for p in (root / folder / "images").iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
        nb = 0
        for im in imgs:
            lab = root / folder / "labels" / (im.stem + ".txt")
            rows = [l.split() for l in lab.read_text().splitlines() if l.strip()] if lab.exists() else []
            per_img.append(len(rows))
            n_bg += not rows
            for r in rows:
                classes.add(r[0])
                areas.append(float(r[3]) * float(r[4]))
            nb += len(rows)
        n_img += len(imgs)
        print(f"  {key:5s}: {len(imgs):5d} images, {nb:6d} boxes")
    qs = st.quantiles(areas, n=20)
    print(f"\nTotal {n_img} images | background (no pothole) images: {n_bg} ({n_bg / n_img:.0%}) | class ids seen: {sorted(classes)}")
    print(f"Boxes per image: mean {st.mean(per_img):.2f}")
    print(f"Pothole box area, share of the image: 5th pct {qs[0]:.4f} | MEDIAN {st.median(areas):.4f} | 95th pct {qs[-1]:.4f}")
    ratio = st.median(areas) / IDD_MEDIAN_POTHOLE_AREA
    print(f"Your IDD potholes: median {IDD_MEDIAN_POTHOLE_AREA:.4f}  ->  BharatPotHole's median pothole is {ratio:.2f}x the size of yours (below 1 = smaller)")
    print(f"\nSaved {out / 'data_bharat.yaml'}")


if __name__ == "__main__":
    main()
