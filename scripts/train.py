"""Train a land cover segmentation model on the prepared chips.

The Clay plan runs in two stages, then the UNet baseline once:
  python scripts/train.py --model clay --stage head
  python scripts/train.py --model clay --stage full --init-from runs/clay_head/checkpoints/best.ckpt
  python scripts/train.py --model unet --stage baseline

Head comparison, all on the frozen encoder (same chips, loss and epochs as the head stage):
  python scripts/train.py --model clay_example --stage head     # Clay's own example head
  python scripts/train.py --model clay --stage head --terrain --name clay_head_no_terrain

More training for a finished head run, up to about 3 h, stopping early once it no longer pays off:
  python scripts/train.py --model clay --stage head_long \
      --init-from runs/clay_head/checkpoints/best.ckpt
  python scripts/train.py --model clay_example --stage head_long \
      --init-from runs/clay_example_head/checkpoints/best.ckpt

Stage settings (epochs, learning rate, what is frozen) live under train.stages in the config.
Each run writes to runs/<name>/: the resolved config, CSV metrics, and the best checkpoint
(highest val mIoU; weights only). Score the held-out park afterwards with scripts/evaluate.py.

Quick check that everything runs, on a handful of chips (CPU is fine for the UNet):
  python scripts/train.py --model unet --stage baseline --limit 64 --max-steps 5 \
      --precision 32-true --workers 0
"""

from __future__ import annotations

import argparse
from pathlib import Path

import lightning as L
import yaml
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from landcover.models import MODELS
from landcover.training.runner import make_dataset, make_loader, make_task, stage_settings
from landcover.training.stopping import CycleStopping

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--model", choices=MODELS, help="Default: model.name in the config")
    parser.add_argument("--stage", required=True, help="A key of train.stages (head, full, baseline, ...)")
    parser.add_argument("--init-from", help="Checkpoint of an earlier run to start from")
    parser.add_argument("--name", help="Run name (default: <model>_<stage>)")
    parser.add_argument("--terrain", nargs="*", choices=["elevation", "slope"],
                        help="Override model.terrain; give no values for imagery only")
    parser.add_argument("--epochs", type=int, help="Override the stage's epoch count")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--precision", help="e.g. bf16-mixed, 16-mixed, 32-true")
    parser.add_argument("--limit", type=int, help="Use only this many train (and val) chips")
    parser.add_argument("--max-steps", type=int, default=-1, help="Stop after this many steps")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    model_name = args.model or cfg["model"]["name"]
    settings = stage_settings(cfg, args.stage)
    if args.epochs:
        cfg["train"]["stages"][args.stage]["epochs"] = settings["epochs"] = args.epochs
    if args.batch_size:
        cfg["train"]["batch_size"] = args.batch_size
    if args.workers is not None:
        cfg["train"]["num_workers"] = args.workers
    if args.precision:
        cfg["train"]["precision"] = args.precision
    if args.terrain is not None:
        cfg["model"]["terrain"] = list(args.terrain)
    if model_name == "clay_example" and cfg["model"].get("terrain"):
        print("clay_example takes no terrain input; ignoring model.terrain")
        cfg["model"]["terrain"] = []
    name = args.name or f"{model_name}_{args.stage}"
    run_dir = ROOT / cfg["train"].get("runs_dir", "runs") / name
    run_dir.mkdir(parents=True, exist_ok=True)

    L.seed_everything(settings.get("seed", cfg["train"].get("seed", 0)), workers=True)
    train_ds = make_dataset(cfg, ROOT, "train", augment=True, limit=args.limit)
    val_ds = make_dataset(cfg, ROOT, "val", limit=args.limit)
    if not len(train_ds) or not len(val_ds):
        raise SystemExit(f"No train or val chips in {ROOT / cfg['paths']['chips']}/index.csv. "
                         "Run scripts/prepare_data.py for NOCA first.")
    print(f"{name}: {len(train_ds)} train chips, {len(val_ds)} val chips")
    task = make_task(cfg, ROOT, model_name, args.stage, train_ds, init_from=args.init_from)
    trainable = sum(p.numel() for p in task.parameters() if p.requires_grad)
    print(f"Trainable parameters: {trainable / 1e6:.1f} M")

    record = {"model_name": model_name, "stage": args.stage, "init_from": args.init_from,
              "config": cfg}
    (run_dir / "run.yaml").write_text(yaml.safe_dump(record, sort_keys=False))

    callbacks = [
        ModelCheckpoint(dirpath=run_dir / "checkpoints", filename="best", monitor="val/miou",
                        mode="max", save_weights_only=True),
        LearningRateMonitor(logging_interval="step"),
    ]
    stopping = None
    if settings.get("cycle_epochs"):
        stopping = CycleStopping(settings["cycle_epochs"], float(settings.get("min_gain", 0.0)),
                                 settings.get("max_hours"))
        callbacks.append(stopping)
    trainer = L.Trainer(
        default_root_dir=run_dir,
        max_epochs=int(settings["epochs"]),
        max_steps=args.max_steps,
        precision=cfg["train"].get("precision", "bf16-mixed"),
        logger=CSVLogger(run_dir, name="logs"),
        callbacks=callbacks,
        log_every_n_steps=20,
    )
    train_loader = make_loader(train_ds, cfg, shuffle=True)
    val_loader = make_loader(val_ds, cfg, shuffle=False)
    start = None
    if stopping and args.init_from:  # the score the first cycle has to beat
        start = trainer.validate(task, val_loader, verbose=False)[0]["val/miou"]
        stopping.set_start(start)
        print(f"Starting from val mIoU {start:.4f}: {args.init_from}")
    trainer.fit(task, train_loader, val_loader)
    best = trainer.checkpoint_callback.best_model_score
    print(f"Best val mIoU {best}: {trainer.checkpoint_callback.best_model_path}")
    if start is not None and best is not None:
        print(f"Change from the starting checkpoint: {best - start:+.4f}")


if __name__ == "__main__":
    main()
