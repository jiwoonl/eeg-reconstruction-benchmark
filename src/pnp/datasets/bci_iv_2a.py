"""BCI Competition IV 2a download and preprocessing."""

from __future__ import annotations

from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.io import loadmat

from ..data import TrialBatch
from .download import download_file, extract_zip, write_manifest
from .npz import save_npz_trials


BCI_IV_2A_GDF_URL = "https://www.bbci.de/competition/download/competition_iv/BCICIV_2a_gdf.zip"
BCI_IV_2A_LABELS_URL = "https://www.bbci.de/competition/iv/results/ds2a/true_labels.zip"
BCI_IV_2A_LABELS = {
    1: "left_hand",
    2: "right_hand",
    3: "feet",
    4: "tongue",
}


def download_bci_iv_2a(raw_dir: str | Path = "data/raw/bci_iv_2a", force: bool = False) -> Path:
    raw = Path(raw_dir)
    raw.mkdir(parents=True, exist_ok=True)
    records = [
        download_file(BCI_IV_2A_GDF_URL, raw / "BCICIV_2a_gdf.zip", force=force),
        download_file(BCI_IV_2A_LABELS_URL, raw / "true_labels.zip", force=force),
    ]
    extract_zip(raw / "BCICIV_2a_gdf.zip", raw / "gdf")
    extract_zip(raw / "true_labels.zip", raw / "labels")
    write_manifest(records, raw / "download_manifest.json", extra={"dataset": "bci_iv_2a"})
    return raw


def _pick_bci_eeg(raw: mne.io.BaseRaw) -> list[str]:
    names = list(raw.ch_names)
    eeg = [name for name in names if "EOG" not in name.upper()]
    if len(names) >= 25 and len(eeg) == len(names):
        eeg = names[:22]
    return eeg


def _load_labels(labels_dir: Path, stem: str) -> np.ndarray:
    label_path = labels_dir / f"{stem}.mat"
    if not label_path.exists():
        raise FileNotFoundError(f"missing BCI IV 2a labels: {label_path}")
    labels = np.asarray(loadmat(label_path)["classlabel"]).ravel().astype(int)
    return labels - 1


def trial_events_and_artifact_flags(
    raw: mne.io.BaseRaw,
    expected: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return trial-start samples and expert artifact flags from BCI IV 2a GDF events."""

    events, event_id = mne.events_from_annotations(raw, verbose="ERROR")
    if "768" not in event_id:
        raise RuntimeError(f"no BCI IV 2a trial-start annotation 768 found: {event_id}")
    samples = events[events[:, 2] == event_id["768"], 0]
    if len(samples) != expected:
        raise RuntimeError(f"expected {expected} trial events, found {len(samples)}")
    artifact_samples = (
        events[events[:, 2] == event_id["1023"], 0]
        if "1023" in event_id
        else np.empty(0, dtype=int)
    )
    artifact_marked = np.isin(samples, artifact_samples)
    return samples, artifact_marked.astype(bool)


def _event_samples(raw: mne.io.BaseRaw, expected: int) -> np.ndarray:
    samples, _ = trial_events_and_artifact_flags(raw, expected)
    return samples


def preprocess_bci_iv_2a(
    raw_dir: str | Path = "data/raw/bci_iv_2a",
    output_dir: str | Path = "data/processed/bci_iv_2a",
    *,
    subjects: list[int] | None = None,
    sessions: tuple[str, ...] = ("T", "E"),
    l_freq: float = 1.0,
    h_freq: float = 40.0,
    trial_offset_seconds: float = 2.0,
    window_seconds: float = 4.0,
    resample_hz: float | None = None,
) -> tuple[TrialBatch, pd.DataFrame]:
    raw = Path(raw_dir)
    gdf_dir = raw / "gdf"
    labels_dir = raw / "labels"
    if not gdf_dir.exists() or not labels_dir.exists():
        raise FileNotFoundError("BCI IV 2a raw files are missing; run download first")

    subjects = subjects or list(range(1, 10))
    arrays: list[np.ndarray] = []
    labels_all: list[np.ndarray] = []
    rows: list[dict[str, object]] = []
    channels: tuple[str, ...] | None = None
    sampling_rate: float | None = None

    for subject in subjects:
        for session in sessions:
            stem = f"A{subject:02d}{session}"
            gdf_path = gdf_dir / f"{stem}.gdf"
            if not gdf_path.exists():
                raise FileNotFoundError(f"missing BCI IV 2a GDF file: {gdf_path}")
            labels = _load_labels(labels_dir, stem)
            raw_gdf = mne.io.read_raw_gdf(gdf_path, preload=True, verbose="ERROR")
            picks = _pick_bci_eeg(raw_gdf)
            raw_gdf.pick(picks)
            raw_gdf.filter(l_freq, h_freq, fir_design="firwin", verbose="ERROR")
            if resample_hz is not None:
                raw_gdf.resample(resample_hz, verbose="ERROR")
            samples, artifact_marked = trial_events_and_artifact_flags(
                raw_gdf,
                expected=len(labels),
            )
            sfreq = float(raw_gdf.info["sfreq"])
            offset = int(round(trial_offset_seconds * sfreq))
            length = int(round(window_seconds * sfreq))
            data = raw_gdf.get_data()
            windows: list[np.ndarray] = []
            keep_labels: list[int] = []
            for trial_idx, (sample, label) in enumerate(zip(samples, labels)):
                start = int(sample) + offset
                stop = start + length
                if stop > data.shape[1]:
                    continue
                windows.append(data[:, start:stop] * 1e6)
                keep_labels.append(int(label))
                rows.append(
                    {
                        "dataset": "bci_iv_2a",
                        "subject": subject,
                        "session": session,
                        "source_file": gdf_path.name,
                        "trial_in_file": trial_idx,
                        "label": int(label),
                        "label_name": BCI_IV_2A_LABELS[int(label) + 1],
                        "artifact_marked": bool(artifact_marked[trial_idx]),
                    }
                )
            if not windows:
                continue
            arrays.append(np.stack(windows, axis=0))
            labels_all.append(np.asarray(keep_labels, dtype=int))
            if channels is None:
                channels = tuple(raw_gdf.ch_names)
                sampling_rate = sfreq

    if not arrays or channels is None or sampling_rate is None:
        raise RuntimeError("no BCI IV 2a trials were extracted")
    signals = np.concatenate(arrays, axis=0)
    labels = np.concatenate(labels_all, axis=0)
    signals -= signals.mean(axis=-1, keepdims=True)
    signals = signals.astype(np.float32, copy=False)
    batch = TrialBatch(
        signals=signals,
        labels=labels,
        sampling_rate=sampling_rate,
        channels=channels,
        metadata={
            "dataset": "bci_iv_2a",
            "l_freq": l_freq,
            "h_freq": h_freq,
            "trial_offset_seconds": trial_offset_seconds,
            "window_seconds": window_seconds,
        },
    )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_npz_trials(batch, out / "trials.npz")
    metadata = pd.DataFrame(rows)
    metadata.to_csv(out / "trials.csv", index=False)
    return batch, metadata
