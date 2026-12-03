from PIL import Image

from src.cv.cross_eval import load_yolo_split, score


def _set(tmp, layout):
    img = tmp / ("images/test" if layout == "rdd" else "test/images")
    lab = tmp / ("labels/test" if layout == "rdd" else "test/labels")
    img.mkdir(parents=True)
    lab.mkdir(parents=True)
    names = "['longitudinal_crack','transverse_crack','alligator_crack','pothole']" if layout == "rdd" else "['pothole']"
    pot = 3 if layout == "rdd" else 0
    for i in range(4):
        Image.new("RGB", (64, 64)).save(img / f"im{i}.jpg")
        rows = [f"{pot} 0.5 0.5 0.2 0.2"] if i % 2 else []
        if layout == "rdd" and i == 2:
            rows.append("0 0.2 0.2 0.1 0.3")                       # a crack, must not count as a pothole
        if layout == "bharat" and i == 3:
            rows.append("0 0.1 0.1 0.3 0.1 0.3 0.3 0.1 0.3")       # polygon row -> box
        (lab / f"im{i}.txt").write_text("\n".join(rows) + "\n")
    rel = "images/test" if layout == "rdd" else "test/images"
    (tmp / "data.yaml").write_text(f"path: {tmp}\ntest: {rel}\nnames: {names}\n")
    return tmp / "data.yaml"


def test_rdd_layout_maps_class_3_to_pothole_and_perfect_predictions_score_1(tmp_path):
    fr = load_yolo_split(_set(tmp_path, "rdd"), "test")
    assert len(fr) == 4 and sum(c == "pothole" for _, b in fr.values() for c, _ in b) == 2
    assert any(c == "crack" for _, b in fr.values() for c, _ in b)
    preds = {k: [(c, 0.9, b) for c, b in boxes if c == "pothole"] for k, (_, boxes) in fr.items()}
    s = score(preds, fr)
    assert s["AP@0.5"] == 1.0 and s["frame_AUROC"] == 1.0 and s["potholes"] == 2


def test_bharat_layout_and_polygon_rows(tmp_path):
    fr = load_yolo_split(_set(tmp_path, "bharat"), "test")
    assert sum(c == "pothole" for _, b in fr.values() for c, _ in b) == 3     # 2 boxes + 1 polygon
    s = score({}, fr)
    assert s["AP@0.5"] == 0.0 and s["frame_AUROC"] == 0.5                       # no predictions = chance


def test_bootstrap_interval_of_perfect_predictions_is_a_point(tmp_path):
    from src.cv.cross_eval import bootstrap_ci
    fr = load_yolo_split(_set(tmp_path, "rdd"), "test")
    preds = {k: [(c, 0.9, b) for c, b in boxes if c == "pothole"] for k, (_, boxes) in fr.items()}
    ci = bootstrap_ci(preds, fr, n=50)
    assert ci["AP@0.5_lo"] == ci["AP@0.5_hi"] == 1.0 and ci["AUROC_lo"] == 1.0
