"""
Train and evaluate road-damage detectors on the SAME converted RDD2022 split,
so YOLO and RF-DETR results are directly comparable.

Both libraries read the YOLO-format folder written by convert_rdd2022.py
(data.yaml + images/{train,val,test} + labels/{train,val,test}).

Usage (Colab, T4 GPU):
    # YOLO baseline (Ultralytics)
    python -m src.cv.train --data data/rdd_india/data.yaml --model yolo11n.pt
    python -m src.cv.train --data data/rdd_india/data.yaml --model yolo26n.pt

    # RF-DETR (transformer)
    python -m src.cv.train --data data/rdd_india/data.yaml --model rfdetr-small --batch 4 --grad-accum 4

Each run writes  runs/cv/<name>_test_metrics.json  with the same keys,
which compare_models.py turns into one table.
"""
import argparse
import json
import time
from pathlib import Path

RFDETR_VARIANTS = {"rfdetr-nano": "RFDETRNano", "rfdetr-small": "RFDETRSmall",
                   "rfdetr-medium": "RFDETRMedium", "rfdetr-base": "RFDETRBase"}


def checkpoint_state(path: Path) -> str:
    """'missing' | 'resumable' | 'finished' for an Ultralytics last.pt.
    Ultralytics strips optimizer/epoch state when a run ends, so a stripped last.pt means 'finished'."""
    if not path.exists():
        return "missing"
    import torch
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    resumable = ckpt.get("optimizer") is not None and ckpt.get("epoch", -1) not in (None, -1)
    return "resumable" if resumable else "finished"


def check_class_names(model_names, data_yaml):
    """Abort if the model's classes don't match the dataset (e.g. a silent fallback to coco8)."""
    import yaml
    names = yaml.safe_load(open(data_yaml))["names"]
    want = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
    got = [model_names[k] for k in sorted(model_names)]
    if got != want:
        raise SystemExit(f"❌ Model classes {got} do not match dataset classes {want}. "
                         f"Not saving metrics. Something went wrong with training/resume.")


def train_ultralytics(args, name, out_dir):
    from ultralytics import YOLO

    # absolute project path: newer Ultralytics nests relative paths under runs/detect/
    project = str(out_dir.parent.resolve())
    last = out_dir / "weights" / "last.pt"
    state = checkpoint_state(last)
    if args.eval_only or (args.resume and state == "finished"):
        # training already completed earlier: never retrain over it, just (re)evaluate best.pt
        print(f"Training for '{name}' already finished (or --eval-only) - evaluating saved best.pt only")
        save_dir = out_dir
    elif args.resume and state == "resumable":
        print(f"Resuming from {last}")
        model = YOLO(str(last))
        model.train(resume=True)
        save_dir = Path(model.trainer.save_dir)
    else:
        if state != "missing":
            raise SystemExit(f"❌ {out_dir} already has a run. Use --resume, or choose a new --name.")
        print(f"No checkpoint at {last} - starting a fresh run")
        model = YOLO(args.model)
        model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                    project=project, name=name, seed=args.seed, patience=args.patience,
                    optimizer=args.optimizer, deterministic=True,
                    exist_ok=True, plots=True)
        save_dir = Path(model.trainer.save_dir)      # ask Ultralytics where it actually saved
    if save_dir.resolve() != out_dir.resolve():
        raise SystemExit(f"❌ Ultralytics saved to {save_dir}, expected {out_dir}. Not saving metrics.")
    best = save_dir / "weights" / "best.pt"
    if not best.exists():
        raise FileNotFoundError(f"best.pt not found in {save_dir}/weights")
    print(f"Best weights: {best}")
    best_model = YOLO(str(best))
    check_class_names(best_model.names, args.data)
    m = best_model.val(data=args.data, split="test", imgsz=args.imgsz,
                       project=project, name=f"{name}_test", exist_ok=True)
    names = m.names
    return {
        "mAP50": float(m.box.map50),
        "mAP50_95": float(m.box.map),
        "per_class_mAP50": {names[int(c)]: float(v) for c, v in zip(m.box.ap_class_index, m.box.ap50)},
        "params_M": sum(p.numel() for p in best_model.model.parameters()) / 1e6,
        "inference_ms_per_img": float(m.speed.get("inference", float("nan"))),
        "weights": str(best),
    }


def train_rfdetr(args, name, out_dir):
    import rfdetr

    cls = getattr(rfdetr, RFDETR_VARIANTS[args.model])
    dataset_dir = str(Path(args.data).parent)   # folder containing data.yaml
    model = cls()
    common = dict(dataset_dir=dataset_dir, output_dir=str(out_dir), batch_size=args.batch,
                  log_per_class_metrics=True)
    model.train(**common, epochs=args.epochs, grad_accum_steps=args.grad_accum,
                early_stopping=True, seed=args.seed)
    # Evaluate the best checkpoint (not just the last epoch's in-memory weights)
    best = out_dir / "checkpoint_best_total.pth"
    if best.exists():
        model = rfdetr.RFDETR.from_checkpoint(str(best), trust_checkpoint=True)  # our own file
    t0 = time.time()
    res = model.evaluate(split="test", **common)
    eval_s = time.time() - t0
    per_class = {k.split("/")[-1]: float(v) for k, v in res.items() if "/AP/" in k}
    return {
        "mAP50": float(res.get("test/mAP_50", float("nan"))),
        "mAP50_95": float(res.get("test/mAP_50_95", float("nan"))),
        "per_class_AP": per_class,   # RF-DETR reports per-class AP (COCO-style), see note in README
        "params_M": sum(p.numel() for p in model.model.model.parameters()) / 1e6,
        "test_eval_seconds_total": eval_s,
        "weights": str(best),
        "raw_metrics": {k: float(v) for k, v in res.items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="path to data.yaml from convert_rdd2022.py")
    ap.add_argument("--model", default="yolo11n.pt",
                    help="yolo11n.pt / yolo26n.pt / yolov8n.pt ... or " + " / ".join(RFDETR_VARIANTS))
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640, help="YOLO only; RF-DETR uses its own default")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=4, help="RF-DETR only")
    ap.add_argument("--patience", type=int, default=20, help="YOLO early stopping")
    ap.add_argument("--project", default="runs/cv")
    ap.add_argument("--name", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--optimizer", default="auto",
                    help="YOLO optimizer (auto / SGD / AdamW ...). Fix it (e.g. AdamW) for seed repeats: 'auto' picked "
                         "different optimizers for runs 1 and 3")
    ap.add_argument("--eval-only", action="store_true",
                    help="YOLO: skip training, evaluate <project>/<name>/weights/best.pt on the test split")
    ap.add_argument("--resume", action="store_true",
                    help="YOLO: continue from <project>/<name>/weights/last.pt after a disconnect")
    args = ap.parse_args()

    is_rfdetr = args.model in RFDETR_VARIANTS
    name = args.name or Path(args.model).stem
    out_dir = Path(args.project) / name
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    result = train_rfdetr(args, name, out_dir) if is_rfdetr else train_ultralytics(args, name, out_dir)
    result.update({"model": args.model, "framework": "rfdetr" if is_rfdetr else "ultralytics",
                   "epochs_requested": args.epochs, "seed": args.seed,
                   "optimizer": None if is_rfdetr else args.optimizer,
                   "train_plus_eval_minutes": round((time.time() - t0) / 60, 1)})

    out = Path(args.project) / f"{name}_test_metrics.json"
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
