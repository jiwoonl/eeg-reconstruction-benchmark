"""EEG channel interpolation baselines."""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import mne
import numpy as np
from mne.channels.interpolation import _make_interpolation_matrix


BCI_IV_2A_STANDARD_1020: tuple[tuple[str, str], ...] = (
    ("EEG-Fz", "Fz"),
    ("EEG-0", "FC3"),
    ("EEG-1", "FC1"),
    ("EEG-2", "FCz"),
    ("EEG-3", "FC2"),
    ("EEG-4", "FC4"),
    ("EEG-5", "C5"),
    ("EEG-C3", "C3"),
    ("EEG-6", "C1"),
    ("EEG-Cz", "Cz"),
    ("EEG-7", "C2"),
    ("EEG-C4", "C4"),
    ("EEG-8", "C6"),
    ("EEG-9", "CP3"),
    ("EEG-10", "CP1"),
    ("EEG-11", "CPz"),
    ("EEG-12", "CP2"),
    ("EEG-13", "CP4"),
    ("EEG-14", "P1"),
    ("EEG-Pz", "Pz"),
    ("EEG-15", "P2"),
    ("EEG-16", "POz"),
)


@lru_cache(maxsize=8)
def standard_1020_positions(channels: tuple[str, ...]) -> np.ndarray:
    """Return standard montage positions in the stored channel order."""
    aliases = dict(BCI_IV_2A_STANDARD_1020)
    montage = mne.channels.make_standard_montage("standard_1005")
    montage_positions = montage.get_positions()["ch_pos"]
    casefold_positions = {
        name.casefold(): np.asarray(position, dtype=float)
        for name, position in montage_positions.items()
    }
    resolved: list[np.ndarray] = []
    missing: list[str] = []
    for channel in channels:
        candidate = aliases.get(channel, channel)
        position = casefold_positions.get(candidate.casefold())
        if position is None:
            missing.append(channel)
        else:
            resolved.append(position)
    if missing:
        raise ValueError(f"no standard montage alias for channels: {missing}")
    return np.stack(
        resolved
    )


def spherical_spline_channel_interpolate(
    corrupted: np.ndarray,
    observed_mask: np.ndarray,
    channels: Sequence[str],
    *,
    alpha: float = 1.0e-5,
) -> np.ndarray:
    """Fill complete-channel dropouts with MNE's Perrin spherical splines.

    Observed channels are copied exactly. Every channel must be either observed
    for the full trial or missing for the full trial.
    """
    signals = np.asarray(corrupted, dtype=np.float64)
    mask = np.asarray(observed_mask, dtype=bool)
    if signals.ndim != 3 or mask.shape != signals.shape:
        raise ValueError("corrupted and observed_mask must have matching (trial, channel, time) shapes")
    channel_names = tuple(str(channel) for channel in channels)
    if len(channel_names) != signals.shape[1]:
        raise ValueError("channel count does not match signal array")
    if alpha <= 0:
        raise ValueError("alpha must be positive")

    channel_all = mask.all(axis=-1)
    channel_any = mask.any(axis=-1)
    if not np.array_equal(channel_all, channel_any):
        raise ValueError("spherical-spline baseline accepts complete-channel masks only")

    positions = standard_1020_positions(channel_names)
    restored = signals.copy()
    matrix_cache: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for trial_index, good_mask in enumerate(channel_all):
        bad_indices = np.flatnonzero(~good_mask)
        if bad_indices.size == 0:
            continue
        good_indices = np.flatnonzero(good_mask)
        if good_indices.size < 4:
            raise ValueError("at least four observed channels are required for spherical splines")
        key = tuple(int(index) for index in bad_indices)
        cached = matrix_cache.get(key)
        if cached is None:
            interpolation = _make_interpolation_matrix(
                positions[good_indices], positions[bad_indices], alpha=alpha
            )
            cached = (good_indices, bad_indices, interpolation)
            matrix_cache[key] = cached
        cached_good, cached_bad, interpolation = cached
        restored[trial_index, cached_bad] = interpolation @ signals[trial_index, cached_good]
    return restored
