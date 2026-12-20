"""Confusion-matrix based segmentation scores."""

from __future__ import annotations

import torch

from landcover.classes import CLASSES, IGNORE_INDEX


def update_confusion(cm: torch.Tensor, preds: torch.Tensor, target: torch.Tensor,
                     ignore_index: int = IGNORE_INDEX) -> torch.Tensor:
    """Add a batch to `cm` (rows = true class, columns = predicted). Ignored pixels are skipped."""
    n = cm.shape[0]
    keep = target != ignore_index
    idx = target[keep].long() * n + preds[keep].long()
    cm += torch.bincount(idx, minlength=n * n).reshape(n, n).to(cm)
    return cm


def scores_from_confusion(cm: torch.Tensor, class_names: tuple[str, ...] = CLASSES) -> dict:
    """Overall accuracy, per-class IoU / precision / recall / F1, and their means.

    Means are taken over classes that occur in the ground truth, so a class absent from a split
    (for example water in a small val set) does not drag the mean to zero.
    """
    cm = cm.double()
    tp = cm.diag()
    gt = cm.sum(1)
    pred = cm.sum(0)
    present = gt > 0

    def div(a, b):
        return torch.where(b > 0, a / b.clamp(min=1e-12), torch.zeros_like(a))

    iou = div(tp, gt + pred - tp)
    precision = div(tp, pred)
    recall = div(tp, gt)
    f1 = div(2 * precision * recall, precision + recall)
    out = {
        "overall_accuracy": float(div(tp.sum(), cm.sum())),
        "miou": float(iou[present].mean()) if present.any() else 0.0,
        "macro_f1": float(f1[present].mean()) if present.any() else 0.0,
        "per_class": {},
    }
    for i, name in enumerate(class_names):
        out["per_class"][name] = {
            "iou": float(iou[i]), "precision": float(precision[i]), "recall": float(recall[i]),
            "f1": float(f1[i]), "pixels": int(gt[i]),
        }
    return out
