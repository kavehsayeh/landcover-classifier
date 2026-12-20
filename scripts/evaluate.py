"""Score a trained checkpoint on a split (default: test, the held-out Mount Rainier chips).

  python scripts/evaluate.py runs/clay_full/checkpoints/best.ckpt
  python scripts/evaluate.py runs/unet_baseline/checkpoints/best.ckpt --split val

Writes <run>/eval_<split>.json (overall accuracy, mIoU, macro F1, per-class scores, confusion
matrix with rows = true class) next to the checkpoint's run folder, and prints a summary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightning as L
import torch
import yaml

from landcover.training.runner import make_dataset, make_loader
from landcover.training.task import SegmentationTask

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--config", type=Path, help="Default: the run's run.yaml")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--precision", help="Default: the run's training precision")
    parser.add_argument("--limit", type=int, help="Score only this many chips (quick check)")
    args = parser.parse_args()

    run_dir = args.checkpoint.resolve().parent.parent
    if args.config:
        cfg = yaml.safe_load(args.config.read_text())
    else:
        cfg = yaml.safe_load((run_dir / "run.yaml").read_text())["config"]
    if args.batch_size:
        cfg["train"]["batch_size"] = args.batch_size
    if args.workers is not None:
        cfg["train"]["num_workers"] = args.workers

    # All weights are in the checkpoint, so skip loading the Clay file and the earlier run.
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    options = dict(ckpt["hyper_parameters"].get("model_options") or {})
    options.pop("checkpoint", None)
    if "encoder_weights" in options:
        options["encoder_weights"] = None  # UNet: no need to fetch ImageNet weights again
    task = SegmentationTask(**{**ckpt["hyper_parameters"], "model_options": options,
                               "init_from": None})
    task.load_state_dict(ckpt["state_dict"])
    del ckpt
    ds = make_dataset(cfg, ROOT, args.split, limit=args.limit)
    print(f"Scoring {args.checkpoint} on {len(ds)} {args.split} chips")
    trainer = L.Trainer(precision=args.precision or cfg["train"].get("precision", "bf16-mixed"),
                        logger=False)
    trainer.test(task, make_loader(ds, cfg, shuffle=False))

    scores = task.last_scores
    out = run_dir / f"eval_{args.split}.json"
    out.write_text(json.dumps({"checkpoint": str(args.checkpoint), "split": args.split,
                               "chips": len(ds), **scores}, indent=2))
    print(f"\nOverall accuracy {scores['overall_accuracy']:.3f}  mIoU {scores['miou']:.3f}  "
          f"macro F1 {scores['macro_f1']:.3f}")
    print(f"{'class':<16}{'IoU':>7}{'prec':>7}{'recall':>8}{'pixels':>14}")
    for name, s in scores["per_class"].items():
        print(f"{name:<16}{s['iou']:7.3f}{s['precision']:7.3f}{s['recall']:8.3f}"
              f"{s['pixels']:14,d}")
    print(f"Saved {out}")



if __name__ == "__main__":
    main()
