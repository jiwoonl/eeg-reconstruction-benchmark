"""EEG trial batches and BCI channel names."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping

import numpy as np


BCI_IV_2A_EEG_CHANNELS: tuple[str, ...] = (
    "Fz",
    "FC3",
    "FC1",
    "FCz",
    "FC2",
    "FC4",
    "C5",
    "C3",
    "C1",
    "Cz",
    "C2",
    "C4",
    "C6",
    "CP3",
    "CP1",
    "CPz",
    "CP2",
    "CP4",
    "P1",
    "Pz",
    "P2",
    "POz",
)


@dataclass(frozen=True)
class TrialBatch:
    """Batch of EEG trials with shape `(trials, channels, samples)`."""

    signals: np.ndarray
    labels: np.ndarray
    sampling_rate: float
    channels: tuple[str, ...]
    metadata: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        if self.signals.ndim != 3:
            raise ValueError("signals must have shape (trials, channels, samples)")
        if self.labels.shape[0] != self.signals.shape[0]:
            raise ValueError("labels must have one entry per trial")
        if len(self.channels) != self.signals.shape[1]:
            raise ValueError("channels length must match signal channel dimension")

    @property
    def n_trials(self) -> int:
        return int(self.signals.shape[0])

    @property
    def n_channels(self) -> int:
        return int(self.signals.shape[1])

    @property
    def n_samples(self) -> int:
        return int(self.signals.shape[2])

    def subset(self, indices: np.ndarray | list[int]) -> "TrialBatch":
        idx = np.asarray(indices, dtype=int)
        return replace(self, signals=self.signals[idx], labels=self.labels[idx])
