"""Portable NPZ trial format for early real-data integration."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..data import TrialBatch


def save_npz_trials(batch: TrialBatch, path: str | Path) -> None:
    metadata = batch.metadata or {}
    np.savez_compressed(
        path,
        signals=batch.signals,
        labels=batch.labels,
        sampling_rate=np.asarray(batch.sampling_rate),
        channels=np.asarray(batch.channels),
        metadata_keys=np.asarray(list(metadata.keys()), dtype=object),
        metadata_values=np.asarray([str(value) for value in metadata.values()], dtype=object),
    )


def load_npz_trials(path: str | Path) -> TrialBatch:
    with np.load(path, allow_pickle=True) as data:
        metadata = {
            str(key): str(value)
            for key, value in zip(data.get("metadata_keys", []), data.get("metadata_values", []))
        }
        return TrialBatch(
            signals=np.asarray(data["signals"], dtype=np.float64),
            labels=np.asarray(data["labels"], dtype=int),
            sampling_rate=float(np.asarray(data["sampling_rate"])),
            channels=tuple(str(channel) for channel in data["channels"]),
            metadata=metadata,
        )

