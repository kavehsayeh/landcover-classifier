"""Undo part of the loss's class weighting after training, by shifting the logits.

With cross-entropy weights w_c the ideal model outputs q(c|x) proportional to w_c p(c|x), so its
logits hold log p(c|x) + log w_c up to a constant. Predicting argmax_c [z_c - beta log w_c] then
amounts to weights w_c^(1 - beta): beta = 0 keeps the training weights, beta = 1 removes them. With
w_c proportional to f_c^-alpha (f_c = class frequency), the effective power is alpha (1 - beta).
"""

from __future__ import annotations

import lightning as L
import torch

from landcover.training.metrics import update_confusion
from landcover.training.task import SegmentationTask


class LogitAdjustmentSweep(L.LightningModule):
    """Score a trained task at many values of beta in one pass over the data (Trainer.test).

    Afterwards `confusion[k]` is the confusion matrix (rows = true class) for `betas[k]`.
    """

    def __init__(self, task: SegmentationTask, betas: list[float]):
        super().__init__()
        if task.class_weights is None:
            raise ValueError("This run was trained without class weights, so there is nothing to undo")
        self.task = task
        self.betas = list(betas)
        w = task.class_weights
        # A weight of 0 marks a class with no training pixels; leave its logit alone
        self.register_buffer("log_w", torch.where(w > 0, w, torch.ones_like(w)).log())
        n = len(w)
        self.register_buffer("confusion", torch.zeros(len(self.betas), n, n, dtype=torch.long))

    def test_step(self, batch, batch_idx):
        logits = self.task(batch).float()
        for beta, cm in zip(self.betas, self.confusion):
            shifted = logits - beta * self.log_w[None, :, None, None]
            update_confusion(cm, shifted.argmax(1), batch["label"])  # adds to `confusion` in place
