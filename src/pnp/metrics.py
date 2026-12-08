"""Waveform errors and observed-sample consistency."""

from __future__ import annotations

import numpy as np


def missing_region_errors_by_trial(
    restored: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
) -> dict[str, np.ndarray]:
    missing = 1.0 - mask
    denom = np.sum(missing, axis=(1, 2))
    diff = missing * (restored - target)
    mae = np.divide(
        np.sum(np.abs(diff), axis=(1, 2)),
        denom,
        out=np.zeros(restored.shape[0], dtype=np.float64),
        where=denom > 0,
    )
    rmse = np.sqrt(
        np.divide(
            np.sum(diff * diff, axis=(1, 2)),
            denom,
            out=np.zeros(restored.shape[0], dtype=np.float64),
            where=denom > 0,
        )
    )
    return {"mae_miss": mae, "rmse_miss": rmse}


def data_consistency_error(restored: np.ndarray, corrupted: np.ndarray, mask: np.ndarray) -> np.ndarray:
    numerator = np.sum(np.abs(mask * (restored - corrupted)), axis=(1, 2))
    denominator = np.sum(np.abs(mask * corrupted), axis=(1, 2)) + 1e-12
    return numerator / denominator
