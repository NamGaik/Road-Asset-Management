"""
Mean +- standard deviation over repeated training runs (different --seed, same data and settings).

    python -m src.cv.seed_summary runs/cv/yolo11n_multi_s*_test_metrics.json --out results/seeds_rdd.csv
    python -m src.cv.seed_summary --cross-eval results/cross_eval_seeds.csv --out results/seeds_cross.csv
The second form groups cross_eval rows whose model name is <name>_s<seed> (e.g. run3_s0, run3_s1, run3_s2).
"""
import argparse
import json
import re

import pandas as pd


def from_jsons(paths):
    rows = []
    for p in paths:
        d = json.load(open(p))
        r = {"file": p, "seed": d.get("seed"), "mAP50": d.get("mAP50"), "mAP50_95": d.get("mAP50_95")}
        r.update({f"AP50_{k}": v for k, v in (d.get("per_class_mAP50") or {}).items()})
        rows.append(r)
    df = pd.DataFrame(rows)
    num = df.drop(columns=["file", "seed"])
    return df, pd.DataFrame({"mean": num.mean(), "sd": num.std(ddof=1), "n_runs": num.count()})


def from_cross_eval(path):
    df = pd.read_csv(path)
    df["base"] = df["model"].map(lambda m: re.sub(r"_s\d+$", "", m))
    g = df.groupby(["base", "test_set"])[["AP@0.5", "AP@0.3", "frame_AUROC"]]
    out = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_sd")).join(g.size().rename("n_runs"))
    return df, out.reset_index()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jsons", nargs="*")
    ap.add_argument("--cross-eval")
    ap.add_argument("--out", default="seed_summary.csv")
    a = ap.parse_args(argv)
    if a.cross_eval:
        _, s = from_cross_eval(a.cross_eval)
        s.to_csv(a.out, index=False)
    else:
        _, s = from_jsons(a.jsons)
        s.to_csv(a.out)
    print(s.round(4).to_string())
    print(f"Saved {a.out}")


if __name__ == "__main__":
    main()
