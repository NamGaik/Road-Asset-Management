import random
import subprocess
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CODES = ["D00", "D10", "D20", "D40", "D44", "D50", "Repair", "D43"]


def make_rdd(root, country, n, seed):
    rng = random.Random(seed)
    img_dir = root / country / "train" / "images"
    xml_dir = root / country / "train" / "annotations" / "xmls"
    img_dir.mkdir(parents=True), xml_dir.mkdir(parents=True)
    for i in range(n):
        stem = f"{country}_{i:06d}"
        Image.new("RGB", (64, 48)).save(img_dir / f"{stem}.jpg")
        objs = "".join(
            f"<object><name>{rng.choice(CODES)}</name><bndbox><xmin>5</xmin><ymin>5</ymin><xmax>30</xmax><ymax>30</ymax></bndbox></object>"
            for _ in range(rng.choice([0, 0, 1, 2])))
        (xml_dir / f"{stem}.xml").write_text(
            f"<annotation><size><width>64</width><height>48</height></size>{objs}</annotation>")


def run(module_dir, *args):
    r = subprocess.run([sys.executable, "-m", "src.cv.convert_rdd2022", *args], capture_output=True, text=True, cwd=module_dir)
    assert r.returncode == 0, r.stderr
    return r


def names(out, split):
    return sorted(p.name for p in (Path(out) / "images" / split).iterdir())


def test_val_and_test_images_identical_across_schemes_and_to_the_original_converter(tmp_path):
    make_rdd(tmp_path / "rdd", "India", 120, 1)
    make_rdd(tmp_path / "rdd", "Japan", 40, 2)
    common = ["--rdd-root", str(tmp_path / "rdd"), "--countries", "India",
              "--extra-train-countries", "Japan", "--extra-max-per-country", "30"]
    run(ROOT, *common, "--out", str(tmp_path / "rdd4"))
    run(ROOT, *common, "--scheme", "idd4", "--out", str(tmp_path / "idd4"))
    # the converter as it was in the zip you started from (before this review): must give the same split
    orig = tmp_path / "orig"
    (orig / "src" / "cv").mkdir(parents=True)
    (orig / "src" / "__init__.py").write_text("")
    (orig / "src" / "cv" / "__init__.py").write_text("")
    src = (ROOT.parent.parent / "new" / "road-asset-mgmt" / "src" / "cv" / "convert_rdd2022.py")
    if src.exists():
        (orig / "src" / "cv" / "convert_rdd2022.py").write_text(src.read_text())
        run(orig, *common, "--out", str(tmp_path / "origout"))
        for split in ("train", "val", "test"):
            assert names(tmp_path / "rdd4", split) == names(tmp_path / "origout", split)
    for split in ("val", "test"):
        assert names(tmp_path / "rdd4", split) == names(tmp_path / "idd4", split)      # same IMAGES in both schemes
    # ...but the LABELS differ (3 crack types merged, manhole/patch kept), so mAP of run 4 is not comparable to run 3
    y4 = (tmp_path / "idd4" / "data.yaml").read_text()
    assert "0: crack" in y4 and "1: manhole" in y4 and "2: patch" in y4 and "3: pothole" in y4
