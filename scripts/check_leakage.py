"""Test whether validation scores are inflated by training chips nearby.

  python scripts/check_leakage.py runs/unet_baseline/checkpoints/best.ckpt

Predicts every validation chip and measures how the error rate changes with the distance to the
nearest training chip, comparing pixels of the same block, class and position in their chip (see
src/landcover/training/leakage.py for the model). Errors that rise with distance point to leakage.
Writes leakage_val.json and leakage_val.png to the run's folder and prints the table.

Use it only on runs trained on every training chip: distances come from data/chips/index.csv, which
does not know about train.py --limit. Quick trial: add --limit 300.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml

from landcover.data.dataset import read_index
from landcover.training import leakage
from landcover.training.runner import load_task, make_dataset, make_loader

ROOT = Path(__file__).resolve().parents[1]
MIN_BLOCKS = 10  # bins seen in fewer blocks are left off the chart: their intervals mean little


def count_errors(task, loader, tally: leakage.LeakageTally) -> None:
    """Predict every chip and add its pixels to the tally."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    task = task.to(device).eval()
    chip, total = 0, len(loader.dataset)
    with torch.inference_mode(), torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
        for batch in loader:
            preds = task({k: v.to(device) for k, v in batch.items()}).argmax(1).cpu().numpy()
            for label, pred in zip(batch["label"].numpy(), preds):
                tally.add(chip, label, pred)
                chip += 1
                if chip % 500 == 0 or chip == total:
                    print(f"  {chip}/{total} chips", flush=True)


def draw_chart(result: leakage.LeakageResult, title: str, path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("No chart: matplotlib is not installed (pip install matplotlib)")
        return False
    show = np.flatnonzero((result.blocks >= MIN_BLOCKS) & ~np.isnan(result.low))
    at, names = np.arange(len(show)), [leakage.bin_names()[k] for k in show]
    diff, low, high = (100 * v[show] for v in (result.difference, result.low, result.high))
    ink, soft, blue = "#191919", "#666666", "#257de0"
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=200, layout="constrained")
    ax.axhline(0, color=soft, linewidth=1)
    ax.vlines(at, low, high, color=blue, linewidth=2)
    ax.plot(at, diff, "o", color=blue, markersize=8, markeredgecolor="white", markeredgewidth=1.5)
    ax.set_xticks(at, names)
    ax.set_xlabel("Distance to the nearest training chip (m)", color=soft)
    ax.set_ylabel("Error rate difference (percentage points)", color=soft)
    ax.set_title(f"{title}: validation error against {leakage.bin_names()[leakage.REF_BIN]} m\n"
                 "Same block, class and position in chip. Bars are 95% intervals.",
                 loc="left", color=ink, fontsize=11)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=soft, length=0)
    ax.spines[:].set_visible(False)
    fig.savefig(path)
    plt.close(fig)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--limit", type=int, help="Use only this many validation chips (quick trial)")
    parser.add_argument("--boot", type=int, default=1000, help="Bootstrap resamples of the blocks")
    args = parser.parse_args()

    run_dir = args.checkpoint.resolve().parent.parent
    cfg = yaml.safe_load((run_dir / "run.yaml").read_text())["config"]
    if args.batch_size:
        cfg["train"]["batch_size"] = args.batch_size
    if args.workers is not None:
        cfg["train"]["num_workers"] = args.workers

    ds = make_dataset(cfg, ROOT, "val", limit=args.limit)
    train_rows = read_index(ROOT / cfg["paths"]["chips"] / "index.csv", split="train")
    print(f"Measuring distances from {len(ds)} validation to {len(train_rows)} training chips")
    tally = leakage.LeakageTally(ds.rows, train_rows, int(cfg["chips"]["size_px"]),
                                 float(cfg["model"].get("pixel_size_m", 1.0)),
                                 float(cfg["split"]["block_m"]))
    print(f"Predicting with {args.checkpoint}")
    count_errors(load_task(args.checkpoint), make_loader(ds, cfg, shuffle=False), tally)
    result = leakage.fit(tally.pixels, tally.errors, n_boot=args.boot)

    names = leakage.bin_names()
    print(f"\nOverall accuracy {result.accuracy:.4f} on {len(ds)} chips in {len(tally.pixels)} blocks")
    print("Difference: error rate minus that at "
          f"{names[leakage.REF_BIN]} m, in percentage points, same block, class and position")
    print(f"{'distance m':>11}{'pixels':>8}{'blocks':>8}{'raw error':>11}{'difference':>12}"
          f"{'95% interval':>18}")
    for k, name in enumerate(names):
        line = f"{name:>11}{result.pixels[k] / result.pixels.sum():8.1%}{result.blocks[k]:8d}"
        if result.pixels[k]:
            line += f"{result.raw_error[k]:11.1%}"
        if k == leakage.REF_BIN:
            line += f"{'reference':>12}"
        elif not np.isnan(result.low[k]):
            line += (f"{100 * result.difference[k]:+12.2f}"
                     f"{f'{100 * result.low[k]:+.2f} to {100 * result.high[k]:+.2f}':>18}")
        print(line)
    print(f"\nEstimated inflation of overall accuracy: {100 * result.inflation:+.2f} points "
          f"(95% interval {100 * result.inflation_low:+.2f} to {100 * result.inflation_high:+.2f})")
    print("This is the accuracy lost if every pixel were as hard as those at the reference distance.\n"
          "Leakage that reaches further than that distance would not show up here.")

    out = run_dir / "leakage_val.json"
    record = {k: [None if np.isnan(x) else x for x in v.tolist()] if isinstance(v, np.ndarray) else v
              for k, v in asdict(result).items()}
    out.write_text(json.dumps({"checkpoint": str(args.checkpoint), "chips": len(ds),
                               "distance_m": names, "reference": names[leakage.REF_BIN], **record},
                              indent=2))
    print(f"Saved {out}")
    chart = out.with_suffix(".png")
    if draw_chart(result, run_dir.name, chart):
        print(f"Saved {chart}")


if __name__ == "__main__":
    main()
