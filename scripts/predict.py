"""Save a model's predicted map for every chip of a split, and score them.

  python scripts/predict.py runs/clay_full/checkpoints/best.ckpt --beta 0.6

Writes <run>/predictions_<split>_beta<beta>/<chip_id>.png (pixel value = class id), for
scripts/pick_points.py. Once every chip is done it also writes <run>/eval_<split>_beta<beta>.json,
the same scores evaluate.py gives, so a slow model needs only one pass.

It can be stopped with Ctrl-C at any time; running the same command again continues where it
stopped. Chips are predicted in a fixed random order that is the same for every model, so a
part-finished folder is a random sample of the park and can already be used to pick points.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

from landcover.classes import CLASSES
from landcover.training.logit_adjustment import LogitAdjustmentSweep
from landcover.training.metrics import scores_from_confusion, update_confusion
from landcover.training.runner import load_task, make_dataset, make_loader

ROOT = Path(__file__).resolve().parents[1]
REPORT_S = 60


def predict(task, beta: float, loader, chip_ids: list[str], out: Path) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    task = task.to(device).eval()
    log_w = LogitAdjustmentSweep(task, [beta]).log_w[None, :, None, None] if beta else 0.0
    started = reported = time.monotonic()
    done = 0
    with torch.inference_mode():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
                logits = task(batch)
            preds = (logits.float() - beta * log_w).argmax(1).to(torch.uint8).cpu().numpy()
            for pred in preds:
                # Renamed into place, so stopping halfway never leaves a broken file behind.
                part = out / f"{chip_ids[done]}.part"
                Image.fromarray(pred).save(part, format="PNG")
                os.replace(part, out / f"{chip_ids[done]}.png")
                done += 1
            now = time.monotonic()
            if now - reported >= REPORT_S:
                left = (now - started) / done * (len(chip_ids) - done) / 3600
                print(f"  {done:,} of {len(chip_ids):,} chips, about {left:.1f} h left", flush=True)
                reported = now


def confusion(rows: list[dict], chip_dir: Path, out: Path) -> torch.Tensor:
    cm = torch.zeros(len(CLASSES), len(CLASSES), dtype=torch.long)
    for row in rows:
        with np.load(chip_dir / row["path"]) as z:
            label = torch.from_numpy(z["label"])
        with Image.open(out / f"{row['chip_id']}.png") as im:
            update_confusion(cm, torch.from_numpy(np.array(im)), label)
    return cm


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--beta", type=float, default=0.0,
                        help="Share of the class weighting to undo (default 0: as trained)")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--limit", type=int, help="Stop after this many random chips")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()

    run_dir = args.checkpoint.resolve().parent.parent
    cfg = yaml.safe_load((run_dir / "run.yaml").read_text())["config"]
    if args.batch_size:
        cfg["train"]["batch_size"] = args.batch_size
    if args.workers is not None:
        cfg["train"]["num_workers"] = args.workers

    ds = make_dataset(cfg, ROOT, args.split)
    # The same order for every model, whatever seed it was trained with.
    order = np.random.default_rng(0).permutation(len(ds.rows))
    everything = [ds.rows[i] for i in order]
    wanted = everything[:args.limit]

    name = f"{args.split}_beta{args.beta:g}"
    out = run_dir / f"predictions_{name}"
    made_from = {"checkpoint": args.checkpoint.name, "bytes": args.checkpoint.stat().st_size,
                 "split": args.split, "beta": args.beta}
    record = out / "predictions.json"
    if record.exists() and json.loads(record.read_text()) != made_from:
        raise SystemExit(f"{out} was made from another checkpoint. Move or delete it first.")
    out.mkdir(exist_ok=True)
    record.write_text(json.dumps(made_from, indent=2))

    ds.rows = [r for r in wanted if not (out / f"{r['chip_id']}.png").exists()]
    print(f"{len(wanted) - len(ds.rows):,} of {len(wanted):,} chips are already done")
    if ds.rows:
        try:
            predict(load_task(args.checkpoint), args.beta, make_loader(ds, cfg, shuffle=False),
                    [r["chip_id"] for r in ds.rows], out)
        except KeyboardInterrupt:
            raise SystemExit("\nStopped. Run the same command again to continue.") from None
    print(f"Saved predictions in {out}")
    if len(wanted) < len(everything):
        return

    print("Scoring them against the NPS map")
    cm = confusion(everything, ds.chip_dir, out)
    scores = scores_from_confusion(cm)
    result = run_dir / f"eval_{name}.json"
    result.write_text(json.dumps({"checkpoint": str(args.checkpoint), "split": args.split,
                                  "chips": len(everything), "beta": args.beta, **scores,
                                  "confusion": cm.tolist()}, indent=2))
    print(f"Overall accuracy {scores['overall_accuracy']:.3f}  mIoU {scores['miou']:.3f}  "
          f"macro F1 {scores['macro_f1']:.3f}\nSaved {result}")


if __name__ == "__main__":
    main()
