"""Class-imbalance helpers computed exclusively from training labels."""

from collections import Counter
import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler


def class_counts(labels):
    values, counts = np.unique(np.asarray(labels, dtype=np.int64), return_counts=True)
    return {int(label): int(count) for label, count in zip(values, counts)}


def make_weighted_sampler(
    labels,
    seed=42,
    power=1.0,
    replacement=True,
    num_samples=None,
):
    labels = np.asarray(labels, dtype=np.int64)
    counts = Counter(labels.tolist())

    if not counts:
        raise ValueError("Cannot create a sampler from an empty training set.")

    power = float(power)
    if power < 0:
        raise ValueError("Sampler power must be >= 0.")

    if num_samples is None:
        num_samples = len(labels)
    num_samples = int(num_samples)

    if num_samples <= 0:
        raise ValueError("num_samples must be positive.")
    if not replacement and num_samples > len(labels):
        raise ValueError("num_samples cannot exceed dataset size when replacement=False.")

    weights = np.asarray(
        [1.0 / (counts[int(label)] ** power) for label in labels],
        dtype=np.float64,
    )
    generator = torch.Generator().manual_seed(int(seed))

    return WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double),
        num_samples=num_samples,
        replacement=bool(replacement),
        generator=generator,
    )


def make_class_weights(labels, num_classes, device):
    labels = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(labels, minlength=int(num_classes)).astype(np.float64)
    if np.any(counts == 0):
        missing = np.where(counts == 0)[0].tolist()
        raise ValueError(f"Training split is missing classes {missing}; weighted loss cannot be calculated.")
    weights = len(labels) / (int(num_classes) * counts)
    weights /= weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device), counts.astype(int).tolist()
