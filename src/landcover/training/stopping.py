"""Early stopping for stages whose learning rate runs in cycles (train.stages.head_long)."""

from __future__ import annotations

import math
import time

import lightning as L


class CycleStopping(L.Callback):
    """Decide at the end of each learning rate cycle whether another one is worth its cost.

    Let b_0 be the starting checkpoint's val mIoU and b_k the best val mIoU up to the end of cycle k.
    Training stops after cycle k if
      b_k - b_(k-1) < min_gain, or
      another cycle at the pace of cycle k would end more than max_hours after training began.

    Why not patience counted in epochs: val mIoU depends on the learning rate as well as on
    progress. It sags when the rate restarts and climbs as the rate falls to zero, so only the ends
    of cycles are comparable with each other and with the starting checkpoint.
    """

    def __init__(self, cycle_epochs: int, min_gain: float, max_hours: float | None = None):
        self.cycle_epochs = cycle_epochs
        self.min_gain = min_gain
        self.max_hours = math.inf if max_hours is None else max_hours
        self.set_start(-math.inf)  # no starting checkpoint: the first cycle always counts as a gain

    def set_start(self, miou: float) -> None:
        self.best = self.previous = miou  # b_k so far, and b_(k-1)

    def on_train_start(self, trainer, module):
        self.started = self.cycle_started = time.monotonic()

    def on_train_epoch_end(self, trainer, module):
        if "val/miou" not in trainer.callback_metrics:
            return  # cut short by --max-steps before the first validation
        self.best = max(self.best, float(trainer.callback_metrics["val/miou"]))
        epoch = trainer.current_epoch + 1
        if epoch % self.cycle_epochs:
            return
        now = time.monotonic()
        hours, cycle_hours = (now - self.started) / 3600, (now - self.cycle_started) / 3600
        gain = self.best - self.previous
        if epoch >= trainer.max_epochs:
            verdict = "That was the last cycle."
        elif gain < self.min_gain:
            verdict = f"Stopping: the gain is below {self.min_gain}."
            trainer.should_stop = True
        elif hours + cycle_hours > self.max_hours:
            verdict = f"Stopping: another cycle would pass {self.max_hours} h."
            trainer.should_stop = True
        else:
            verdict = "Continuing."
        print(f"Cycle {epoch // self.cycle_epochs} of {trainer.max_epochs // self.cycle_epochs}: "
              f"best val mIoU {self.best:.4f}, gain {gain:+.4f}, {hours:.2f} h so far. {verdict}")
        self.previous, self.cycle_started = self.best, now
