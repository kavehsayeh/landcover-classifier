import lightning as L
import numpy as np
import pytest
import torch

from landcover.classes import CLASSES
from landcover.data.dataset import ChipDataset, class_weights
from landcover.training.logit_adjustment import LogitAdjustmentSweep
from landcover.training.metrics import update_confusion
from landcover.training.task import SegmentationTask
from tests.test_training import WAVES, _make_chips

N = len(CLASSES)
UNET = {"encoder": "resnet18", "encoder_weights": None}


def _task(weights):
    return SegmentationTask("unet", N, WAVES, 2, UNET, class_weights=weights)


def test_beta_gives_the_predictions_of_a_weaker_weighting():
    """For ideal logits log(w p), beta must act like weights with the power alpha (1 - beta)."""
    rng = np.random.default_rng(0)
    freq = rng.dirichlet(np.ones(N))
    p = torch.tensor(rng.dirichlet(np.ones(N), (2, 16, 16))).permute(0, 3, 1, 2)
    label = torch.tensor(rng.integers(0, N, (2, 16, 16)))
    w = {a: torch.tensor(class_weights(freq, a, max_weight=np.inf)) for a in (0.0, 0.25, 0.5, 0.75)}
    sweep = LogitAdjustmentSweep(_task(w[0.5].tolist()), [-0.5, 0.0, 0.5, 1.0])
    offset = torch.randn(2, 1, 16, 16)  # softmax ignores a per-pixel constant
    sweep.task.forward = lambda batch: (w[0.5][:, None, None] * p).log() + offset
    sweep.test_step({"label": label}, 0)
    expected = [update_confusion(torch.zeros(N, N, dtype=torch.long),
                                 (w[a][:, None, None] * p).argmax(1), label)
                for a in (0.75, 0.5, 0.25, 0.0)]
    assert torch.equal(sweep.confusion, torch.stack(expected))
    assert not torch.equal(expected[1], expected[3])


def test_beta_zero_matches_the_normal_evaluation(tmp_path):
    _make_chips(tmp_path)
    loader = torch.utils.data.DataLoader(ChipDataset(tmp_path, "val"), batch_size=2)
    task = _task(np.linspace(0.5, 3, N).tolist())
    options = {"accelerator": "cpu", "logger": False, "enable_progress_bar": False}
    L.Trainer(**options).test(task, loader, verbose=False)
    sweep = LogitAdjustmentSweep(task, [0.0, 1.0])
    L.Trainer(**options).test(sweep, loader, verbose=False)
    assert sweep.confusion[0].tolist() == task.last_scores["confusion"]
    assert sweep.confusion[1].sum() == sweep.confusion[0].sum()


def test_classes_without_training_pixels_and_unweighted_runs():
    sweep = LogitAdjustmentSweep(_task([0.0] + [2.0] * (N - 1)), [1.0])
    assert sweep.log_w[0] == 0 and torch.isfinite(sweep.log_w).all()
    with pytest.raises(ValueError, match="without class weights"):
        LogitAdjustmentSweep(_task(None), [0.0])
