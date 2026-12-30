"""Find how strong the class weighting should have been, without retraining.

  python scripts/sweep_class_weights.py runs/unet_baseline/checkpoints/best.ckpt
  python scripts/sweep_class_weights.py runs/unet_baseline/checkpoints/best.ckpt \
      --limit 500 --precision 32-true      # quick look on a CPU

Predicts argmax_c [z_c - beta log w_c] for a range of beta, where z are the run's logits and w its
loss weights (w_c proportional to frequency^-alpha). In the ideal case this equals training with
the power alpha (1 - beta): beta = 0 is the run as trained, beta = 1 is no weighting, and beta < 0 is
stronger weighting. All values are scored in one pass over the validation chips.

The held-out test park is deliberately not offered: choosing beta on it would spoil it as a test.

Writes <run>/class_weight_sweep_<split>.json and prints a summary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightning as L
import numpy as np
import yaml

from landcover.training.logit_adjustment import LogitAdjustmentSweep
from landcover.training.metrics import scores_from_confusion
from landcover.training.runner import load_task, make_dataset, make_loader

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--split", default="val", choices=["train", "val"])
    parser.add_argument("--beta-min", type=float, default=-0.5)
    parser.add_argument("--beta-max", type=float, default=1.5)
    parser.add_argument("--beta-step", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--precision", help="Default: the run's training precision")
    parser.add_argument("--limit", type=int, help="Score only this many chips (quick check)")
    args = parser.parse_args()
    if args.beta_step <= 0 or args.beta_max < args.beta_min:
        parser.error("need --beta-step > 0 and --beta-max >= --beta-min")

    run_dir = args.checkpoint.resolve().parent.parent
    cfg = yaml.safe_load((run_dir / "run.yaml").read_text())["config"]
    if args.batch_size:
        cfg["train"]["batch_size"] = args.batch_size
    if args.workers is not None:
        cfg["train"]["num_workers"] = args.workers
    alpha = float(cfg["train"].get("class_weight_power", 0.0))

    steps = int(np.floor((args.beta_max - args.beta_min) / args.beta_step + 1e-9)) + 1
    betas = {round(args.beta_min + k * args.beta_step, 6) + 0.0 for k in range(steps)}
    betas = sorted(betas | {0.0})  # always include the run as trained
    sweep = LogitAdjustmentSweep(load_task(args.checkpoint), betas)
    ds = make_dataset(cfg, ROOT, args.split, limit=args.limit)
    if not len(ds):
        raise SystemExit(f"No {args.split} chips in {ROOT / cfg['paths']['chips']}/index.csv")
    print(f"Scoring {args.checkpoint} on {len(ds)} {args.split} chips at {len(betas)} values of beta")
    trainer = L.Trainer(precision=args.precision or cfg["train"].get("precision", "bf16-mixed"),
                        logger=False)
    trainer.test(sweep, make_loader(ds, cfg, shuffle=False), verbose=False)

    results = [{"beta": b, "effective_power": alpha * (1 - b), **scores_from_confusion(cm),
                "confusion": cm.tolist()}
               for b, cm in zip(betas, sweep.confusion.cpu())]
    trained = results[betas.index(0.0)]
    best = max(results, key=lambda r: r["miou"])
    out = run_dir / f"class_weight_sweep_{args.split}.json"
    out.write_text(json.dumps({
        "checkpoint": str(args.checkpoint), "split": args.split, "chips": len(ds),
        "class_weight_power": alpha, "class_weights": sweep.task.class_weights.tolist(),
        "best_beta": best["beta"], "results": results}, indent=2))

    print(f"\n{'beta':>6}{'power':>8}{'mIoU':>9}{'macro F1':>10}{'accuracy':>10}")
    for r in results:
        note = "  <- best mIoU" if r is best else "  <- as trained" if r is trained else ""
        print(f"{r['beta']:6.2f}{r['effective_power']:8.3f}{r['miou']:9.4f}{r['macro_f1']:10.4f}"
              f"{r['overall_accuracy']:10.4f}{note}")
    print(f"\nBest beta {best['beta']:g}: mIoU {best['miou'] - trained['miou']:+.4f} against the run "
          f"as trained, effective power {best['effective_power']:.3f} instead of {alpha:g}")
    if len(betas) > 1 and best["beta"] in (betas[0], betas[-1]):
        print("The best value is at the edge of the range; widen --beta-min/--beta-max.")

    print(f"\n{'':<16}{'as trained':^24}{'best beta':^24}")
    print(f"{'class':<16}" + f"{'IoU':>8}{'prec':>8}{'recall':>8}" * 2)
    for name, a in trained["per_class"].items():
        b = best["per_class"][name]
        print(f"{name:<16}" + "".join(f"{s[k]:8.3f}" for s in (a, b)
                                      for k in ("iou", "precision", "recall")))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
