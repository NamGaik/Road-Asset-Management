"""Collect <project>/*_test_metrics.json into one comparison table (CSV + printed).

Columns: run (the --name used), model, test mAP50 / mAP50-95, params, epochs actually trained
(read from <project>/<run>/results.csv when present) and per-class mAP50.
Training time is deliberately NOT reported: eval-only reruns overwrite it, so it is unreliable.
"""
import argparse
import csv
import json
from pathlib import Path


def epochs_trained(project: Path, run: str):
    f = project / run / "results.csv"
    if not f.exists():
        return None
    with open(f) as fh:
        return max(sum(1 for _ in fh) - 1, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="runs/cv")
    args = ap.parse_args()
    project = Path(args.project)
    rows = []
    for f in sorted(project.glob("*_test_metrics.json")):
        r = json.loads(f.read_text())
        run = f.name[:-len("_test_metrics.json")]
        pc = r.get("per_class_mAP50") or r.get("per_class_AP") or {}
        rows.append({"run": run, "model": r["model"], "framework": r["framework"],
                     "mAP50": round(r["mAP50"], 4), "mAP50_95": round(r["mAP50_95"], 4),
                     "params_M": round(r["params_M"], 2), "epochs_trained": epochs_trained(project, run),
                     **{f"cls_{k}": round(v, 4) for k, v in pc.items()}})
    if not rows:
        print("No *_test_metrics.json found")
        return
    first = ["run", "model", "framework", "mAP50", "mAP50_95", "params_M", "epochs_trained"]
    keys = first + sorted({k for r in rows for k in r if k not in first})
    out = project / "model_comparison.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
