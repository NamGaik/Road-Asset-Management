import math
import random

from src.cv.idd_crossval import assign_folds, clean_label_text, to_xy


def test_polygon_rows_become_boxes_and_boxes_are_kept():
    out = clean_label_text("0 0.5 0.5 0.2 0.1\n0 0.1 0.8 0.3 0.8 0.3 0.9 0.1 0.9\n").splitlines()
    assert out[0] == "0 0.5 0.5 0.2 0.1"
    c, x, y, w, h = out[1].split()
    assert c == "0" and math.isclose(float(x), 0.2) and math.isclose(float(y), 0.85)
    assert math.isclose(float(w), 0.2) and math.isclose(float(h), 0.1)


def test_whole_blocks_go_to_one_fold_and_potholes_are_balanced():
    rnd = random.Random(1)
    xy = {f"f{i}": (rnd.uniform(0, 2000), rnd.uniform(0, 600)) for i in range(300)}
    pot = {n: int(rnd.random() < 0.06) for n in xy}
    fold, n_cells = assign_folds(xy, pot, 200)
    cell = {n: (math.floor(x / 200), math.floor(y / 200)) for n, (x, y) in xy.items()}
    by_cell = {}
    for n, c in cell.items():
        by_cell.setdefault(c, set()).add(fold[n])
    assert all(len(v) == 1 for v in by_cell.values())         # a block is never split across folds
    p = [sum(pot[n] for n in fold if fold[n] == k) for k in (0, 1)]
    assert abs(p[0] - p[1]) <= max(pot.values()) * 3 and n_cells == len(by_cell)


def test_to_xy_metres():
    x, y = to_xy(18.501, 73.8, 18.5, 73.8)
    assert abs(y - 111.2) < 1 and abs(x) < 1e-6
