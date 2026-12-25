"""Linear segmentation on frozen descriptors: the layer, its training and its predictions.

One linear layer maps the feature of each voxel to class scores, with background as a class. It
is a 1x1x1 convolution over the whole feature volume, with no hidden layer, no neighborhood and
no mask. One layer is trained per method, cohort, fold and training modality.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from src.segmentation.evaluation import class_counts, foreground_dice

# Voxels predicted at once.
CHUNK = 1 << 20


# ── Settings and layer ──────────────────────────────────────────

@dataclass(frozen=True)
class Training:
    """Training settings. The defaults are those of the paper.

    Args:
        steps: number of training steps, one whole volume each.
        validate_every: steps between two validations.
        learning_rate: initial learning rate of AdamW.
        weight_decay: weight decay of AdamW.
        dice_smooth: smoothing constant of the soft Dice term.
    """

    steps: int = 40_000
    validate_every: int = 1_000
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    dice_smooth: float = 1e-5


@dataclass(frozen=True)
class LinearLayer:
    """A trained layer with the feature standardization of its training volumes.

    Args:
        weight: (C, K) weights for C channels and K classes.
        bias: (K,) biases.
        mean: (C,) channel means of the training volumes.
        std: (C,) channel standard deviations of the training volumes.
        step: training step of the selected iterate.
    """

    weight: torch.Tensor
    bias: torch.Tensor
    mean: torch.Tensor
    std: torch.Tensor
    step: int

    def save(self, path: str) -> None:
        """Write the layer to a file."""
        torch.save(vars(self), path)

    @classmethod
    def load(cls, path: str) -> "LinearLayer":
        """Read a layer written by :meth:`save`."""
        return cls(**torch.load(path, weights_only=True))

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the class scores.

        Args:
            x: (N, C) features, not standardized.

        Returns:
            (N, K) class scores.
        """
        w, b, mean, std = (
            t.to(x.device) for t in (self.weight, self.bias, self.mean, self.std)
        )
        return ((x - mean) / std) @ w + b


# ── Features and loss ───────────────────────────────────────────

# Features (N, C) float32 and reference classes (N,) int64.
Volume = Tuple[torch.Tensor, torch.Tensor]


def as_voxels(features: np.ndarray, labels: np.ndarray) -> Volume:
    """Flatten a feature volume and its label volume to lists of voxels.

    Args:
        features: (C, X, Y, Z) features.
        labels: (X, Y, Z) reference classes.

    Returns:
        The features (N, C) float32 and the classes (N,) int64.
    """
    if features.shape[1:] != labels.shape:
        raise ValueError(
            f"features {features.shape} and labels {labels.shape} are not on the same grid"
        )

    x = torch.from_numpy(np.ascontiguousarray(features, np.float32)).flatten(1).T.contiguous()
    return x, torch.from_numpy(labels.astype(np.int64)).flatten()


def standardization(volumes: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute the mean and standard deviation of each channel over all voxels.

    Args:
        volumes: (N, C) features of each training volume.

    Returns:
        The means (C,) and the standard deviations (C,). A constant channel gets 1.
    """
    n = sum(x.shape[0] for x in volumes)
    total = sum(x.double().sum(0) for x in volumes)
    squares = sum(x.double().square().sum(0) for x in volumes)

    mean = total / n
    std = (squares / n - mean * mean).clamp(min=0).sqrt()
    return mean.float(), torch.where(std > 0, std, torch.ones_like(std)).float()


def segmentation_loss(
    scores: torch.Tensor,
    y: torch.Tensor,
    smooth: float = 1e-5,
) -> torch.Tensor:
    """Cross-entropy plus a soft Dice term over the foreground classes, with equal weights.

    Both terms use all voxels of the step, and no class is weighted.

    Args:
        scores: (N, K) class scores.
        y: (N,) reference classes.
        smooth: smoothing constant of the soft Dice term.

    Returns:
        The scalar loss.
    """
    p = scores.softmax(1)
    target = F.one_hot(y, scores.shape[1]).to(p.dtype)

    tp = (p * target).sum(0)
    fp = (p * (1 - target)).sum(0)
    fn = ((1 - p) * target).sum(0)
    dice = (2 * tp + smooth) / (2 * tp + fp + fn + smooth)

    return F.cross_entropy(scores, y) - dice[1:].mean()


# ── Training ────────────────────────────────────────────────────

@torch.no_grad()
def _validate(
    layer: LinearLayer,
    volumes: Sequence[Volume],
    device: torch.device,
    smooth: float,
) -> Tuple[float, float]:
    """Score a layer on the validation volumes.

    Args:
        layer: the layer to score.
        volumes: features (N, C) and reference classes (N,) of each validation volume.
        device: device of the computation.
        smooth: smoothing constant of the soft Dice term.

    Returns:
        The mean over the volumes of the foreground macro-Dice, and of the loss.
    """
    dice = []
    loss = []
    for x, y in volumes:
        y = y.to(device)
        scores = torch.cat([layer(part.to(device)) for part in x.split(CHUNK)])
        dice.append(foreground_dice(class_counts(y, scores.argmax(1), scores.shape[1])))
        loss.append(float(segmentation_loss(scores, y, smooth)))

    dice = [d for d in dice if not math.isnan(d)]
    return (float(np.mean(dice)) if dice else math.nan), float(np.mean(loss))


def train_layer(
    train: Sequence[Volume],
    val: Sequence[Volume],
    n_classes: int,
    training: Training = Training(),
    seed: int = 0,
    device: str = "cuda",
) -> LinearLayer:
    """Train one layer on the volumes of one modality.

    Each step is one whole volume. The volumes are visited in a random order that is renewed
    after every pass. The optimizer is AdamW with cosine decay of the learning rate to zero and
    no warm-up.

    Args:
        train: features (N, C) and reference classes (N,) of each training volume.
        val: the same for the validation volumes, of the same modality.
        n_classes: number of classes, background included.
        training: training settings.
        seed: seed of the initialization and of the order of the volumes.
        device: device of the computation.

    Returns:
        The iterate with the best validation Dice. Ties go to the lower validation loss, then
        to the earlier iterate.
    """
    # Standardize the training features in place, on the device.
    dev = torch.device(device)
    train = [(x.to(dev, copy=True), y.to(dev)) for x, y in train]
    mean, std = standardization([x for x, _ in train])
    for x, _ in train:
        x.sub_(mean).div_(std)

    # Initialize on the CPU, without changing the global random state.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        init = torch.nn.Linear(train[0][0].shape[1], n_classes)
    weight = init.weight.detach().T.contiguous().to(dev).requires_grad_(True)
    bias = init.bias.detach().clone().to(dev).requires_grad_(True)

    optimizer = torch.optim.AdamW(
        [weight, bias],
        lr=training.learning_rate,
        weight_decay=training.weight_decay,
    )
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: 0.5 * (1 + math.cos(math.pi * step / training.steps)),
    )

    rng = np.random.default_rng(seed)
    order: List[int] = []
    best: Optional[LinearLayer] = None
    # Validation Dice and the negative validation loss of the best iterate.
    best_key = (-math.inf, -math.inf)

    for step in range(1, training.steps + 1):
        if not order:
            order = rng.permutation(len(train)).tolist()
        x, y = train[order.pop(0)]

        loss = segmentation_loss(x @ weight + bias, y, training.dice_smooth)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()

        if step % training.validate_every == 0:
            layer = LinearLayer(
                *(t.detach().cpu().clone() for t in (weight, bias, mean, std)),
                step=step,
            )
            dice, val_loss = _validate(layer, val, dev, training.dice_smooth)
            if not math.isnan(dice) and (dice, -val_loss) > best_key:
                best = layer
                best_key = (dice, -val_loss)

    if best is None:
        raise ValueError("no validation volume has a foreground class")
    return best


# ── Prediction ──────────────────────────────────────────────────

@torch.no_grad()
def predict(layer: LinearLayer, features: np.ndarray, device: str = "cuda") -> np.ndarray:
    """Predict the class of every voxel.

    Args:
        layer: a trained layer.
        features: (C, X, Y, Z) features.
        device: device of the computation.

    Returns:
        (X, Y, Z) int64 predicted classes.
    """
    x = torch.from_numpy(np.ascontiguousarray(features, np.float32)).flatten(1).T
    parts = [layer(part.to(device)).argmax(1).cpu() for part in x.split(CHUNK)]
    return torch.cat(parts).reshape(features.shape[1:]).numpy()
