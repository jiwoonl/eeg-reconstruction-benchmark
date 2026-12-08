"""Base protocol for restoration models."""

from __future__ import annotations

from typing import Protocol

import numpy as np


class RestorationModel(Protocol):
    name: str

    def fit(self, clean_train: np.ndarray) -> "RestorationModel":
        ...

    def fit_population_then_target(
        self,
        population_train: np.ndarray,
        target_train: np.ndarray,
    ) -> "RestorationModel":
        ...

    def restore(self, corrupted: np.ndarray, mask: np.ndarray) -> np.ndarray:
        ...
