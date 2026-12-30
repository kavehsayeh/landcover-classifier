"""Score a trained checkpoint on a split (default: test, the held-out Mount Rainier chips).

  python scripts/evaluate.py runs/clay_full/checkpoints/best.ckpt
  python scripts/evaluate.py runs/unet_baseline/checkpoints/best.ckpt --split val
  python scripts/evaluate.py runs/unet_baseline/checkpoints/best.ckpt --beta 0.8

--beta undoes part of the class weighting by predicting argmax_c [z_c - beta log w_c]; choose the
value on validation chips with scripts/sweep_class_weights.py, not on the test park.

Writes <run>/eval_<split>.json, or eval_<split>_beta<beta>.json with --beta (overall accuracy, mIoU, macro F1, per-class scores, confusion
matrix with rows = true class) next to the checkpoint's run folder, and prints a summary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightning as L
import yaml

from landcover.training.logit_adjustment import LogitAdjustmentSweep
from landcover.training.metrics import scores_from_confusion
from landcover.training.runner import load_task, make_dataset, make_loader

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
    parser.add_argument("--beta", type=float, default=0.0,
                        help="Share of the class weighting to undo (default 0: score as trained)")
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

    task = load_task(args.checkpoint)
    ds = make_dataset(cfg, ROOT, args.split, limit=args.limit)
    print(f"Scoring {args.checkpoint} on {len(ds)} {args.split} chips")
    trainer = L.Trainer(precision=args.precision or cfg["train"].get("precision", "bf16-mixed"),
                        logger=False)
    loader = make_loader(ds, cfg, shuffle=False)
    if args.beta:
        adjusted = LogitAdjustmentSweep(task, [args.beta])
        trainer.test(adjusted, loader, verbose=False)
        cm = adjusted.confusion[0].cpu()
        scores = {**scores_from_confusion(cm), "confusion": cm.tolist()}
        out = run_dir / f"eval_{args.split}_beta{args.beta:g}.json"
    else:
        trainer.test(task, loader)
        scores = task.last_scores
        out = run_dir / f"eval_{args.split}.json"
    out.write_text(json.dumps({"checkpoint": str(args.checkpoint), "split": args.split,
                               "chips": len(ds), "beta": args.beta, **scores}, indent=2))
    print(f"\nOverall accuracy {scores['overall_accuracy']:.3f}  mIoU {scores['miou']:.3f}  "
          f"macro F1 {scores['macro_f1']:.3f}")
    print(f"{'class':<16}{'IoU':>7}{'prec':>7}{'recall':>8}{'pixels':>14}")
    for name, s in scores["per_class"].items():
        print(f"{name:<16}{s['iou']:7.3f}{s['precision']:7.3f}{s['recall']:8.3f}"
              f"{s['pixels']:14,d}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
