"""PhysioNet EEG Motor Movement/Imagery download and preprocessing."""

from __future__ import annotations

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import mne
from mne.datasets import eegbci
import numpy as np
import pandas as pd

from ..data import TrialBatch
from .download import download_file, write_manifest, DownloadRecord, sha256_file
from .npz import save_npz_trials


PHYSIONET_DEFAULT_SUBJECTS = list(range(1, 110))
PHYSIONET_LEFT_RIGHT_IMAGERY_RUNS = [4, 8, 12]
PHYSIONET_RESAMPLE_POLICY = "bandpass_then_downsample_to_min_native_rate"
PHYSIONET_LABELS = {
    0: "left_fist_imagery",
    1: "right_fist_imagery",
}
PHYSIONET_BASE_URL = "https://physionet.org/files/eegmmidb/1.0.0"


def _physionet_file(raw_dir: str | Path, subject: int, run: int) -> Path:
    root = Path(raw_dir) / "MNE-eegbci-data" / "files" / "eegmmidb" / "1.0.0"
    return root / f"S{subject:03d}" / f"S{subject:03d}R{run:02d}.edf"


def _physionet_url(subject: int, run: int) -> str:
    return f"{PHYSIONET_BASE_URL}/S{subject:03d}/S{subject:03d}R{run:02d}.edf"


def _physionet_paths(raw_dir: str | Path, subjects: list[int], runs: list[int]) -> list[Path]:
    return [_physionet_file(raw_dir, subject, run) for subject in subjects for run in runs]


def download_physionet_eegmmi(
    raw_dir: str | Path = "data/raw/physionet_eegmmi",
    *,
    subjects: list[int] | None = None,
    runs: list[int] | None = None,
    force: bool = False,
    workers: int = 8,
) -> list[Path]:
    raw = Path(raw_dir)
    raw.mkdir(parents=True, exist_ok=True)
    subjects = subjects or PHYSIONET_DEFAULT_SUBJECTS
    runs = runs or PHYSIONET_LEFT_RIGHT_IMAGERY_RUNS

    def fetch(item: tuple[int, int]) -> DownloadRecord:
        subject, run = item
        return download_file(
            _physionet_url(subject, run),
            _physionet_file(raw, subject, run),
            force=force,
        )

    items = [(subject, run) for subject in subjects for run in runs]
    records: list[DownloadRecord] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {executor.submit(fetch, item): item for item in items}
        for future in as_completed(futures):
            subject, run = futures[future]
            record = future.result()
            print(f"PhysioNet ready S{subject:03d}R{run:02d}: {record.bytes} bytes")
            records.append(record)
    records.sort(key=lambda record: record.path)
    write_manifest(
        records,
        raw / "download_manifest.json",
        extra={"dataset": "physionet_eegmmi", "subjects": subjects, "runs": runs},
    )
    return [Path(record.path) for record in records]


def _missing_physionet_files(raw_dir: str | Path, subjects: list[int], runs: list[int]) -> list[Path]:
    return [path for path in _physionet_paths(raw_dir, subjects, runs) if not path.exists()]


def _manifest_existing_physionet(
    raw_dir: str | Path, subjects: list[int], runs: list[int]
) -> list[DownloadRecord]:
    records = []
    for path in _physionet_paths(raw_dir, subjects, runs):
        records.append(
            DownloadRecord(
                name=path.name,
                url=_physionet_url(
                    int(path.parent.name.removeprefix("S")),
                    int(path.stem.split("R")[-1]),
                ),
                path=str(path),
                bytes=path.stat().st_size,
                sha256=sha256_file(path),
            )
        )
    return records


def _native_sampling_rates(paths: list[Path]) -> dict[Path, float]:
    rates: dict[Path, float] = {}
    for path in paths:
        raw = mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
        rates[path] = float(raw.info["sfreq"])
    return rates


def preprocess_physionet_eegmmi(
    raw_dir: str | Path = "data/raw/physionet_eegmmi",
    output_dir: str | Path = "data/processed/physionet_eegmmi",
    *,
    subjects: list[int] | None = None,
    runs: list[int] | None = None,
    l_freq: float = 1.0,
    h_freq: float = 40.0,
    window_seconds: float = 4.0,
    resample_hz: float | None = None,
) -> tuple[TrialBatch, pd.DataFrame]:
    raw_root = Path(raw_dir)
    subjects = subjects or PHYSIONET_DEFAULT_SUBJECTS
    runs = runs or PHYSIONET_LEFT_RIGHT_IMAGERY_RUNS
    missing = _missing_physionet_files(raw_root, subjects, runs)
    if missing:
        sample = ", ".join(str(path) for path in missing[:5])
        raise FileNotFoundError(f"missing PhysioNet EDF files; run download first: {sample}")
    paths = _physionet_paths(raw_root, subjects, runs)
    native_sfreqs = _native_sampling_rates(paths)
    min_native_sfreq = min(native_sfreqs.values())
    target_sfreq = float(resample_hz if resample_hz is not None else min_native_sfreq)
    if target_sfreq > min_native_sfreq + 1e-6:
        raise ValueError(
            "PhysioNet preprocessing does not upsample mixed-rate EDF files by default. "
            f"Requested {target_sfreq} Hz, but the minimum native rate is {min_native_sfreq} Hz."
        )
    effective_h_freq = min(float(h_freq), 0.5 * target_sfreq - 1e-3)
    write_manifest(
        _manifest_existing_physionet(raw_root, subjects, runs),
        raw_root / "preprocess_input_manifest.json",
        extra={"dataset": "physionet_eegmmi", "subjects": subjects, "runs": runs},
    )

    arrays: list[np.ndarray] = []
    labels_all: list[np.ndarray] = []
    rows: list[dict[str, object]] = []
    channels: tuple[str, ...] | None = None
    sampling_rate: float | None = None

    for path in paths:
        path = Path(path)
        subject = int(path.parent.name.removeprefix("S"))
        run = int(path.stem.split("R")[-1])
        raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
        native_sfreq = native_sfreqs[path]
        eegbci.standardize(raw)
        raw.pick("eeg")
        raw.filter(l_freq, effective_h_freq, fir_design="firwin", verbose="ERROR")
        if not np.isclose(float(raw.info["sfreq"]), target_sfreq):
            raw.resample(target_sfreq, verbose="ERROR")
        sfreq = float(raw.info["sfreq"])
        events, _ = mne.events_from_annotations(
            raw,
            event_id={"T1": 1, "T2": 2},
            verbose="ERROR",
        )
        if events.size == 0:
            continue
        tmax = window_seconds - 1.0 / sfreq
        epochs = mne.Epochs(
            raw,
            events,
            event_id={"left_fist_imagery": 1, "right_fist_imagery": 2},
            tmin=0.0,
            tmax=tmax,
            baseline=None,
            preload=True,
            verbose="ERROR",
        )
        if len(epochs) == 0:
            continue
        data = epochs.get_data(copy=True) * 1e6
        expected_samples = int(round(window_seconds * sfreq))
        if data.shape[-1] != expected_samples:
            raise RuntimeError(
                f"unexpected PhysioNet epoch length in {path.name}: "
                f"got {data.shape[-1]} samples, expected {expected_samples}"
            )
        labels = epochs.events[:, 2].astype(int) - 1
        arrays.append(data)
        labels_all.append(labels)
        for trial_idx, label in enumerate(labels):
            rows.append(
                {
                    "dataset": "physionet_eegmmi",
                    "subject": subject,
                    "run": run,
                    "source_file": path.name,
                    "trial_in_file": trial_idx,
                    "label": int(label),
                    "label_name": PHYSIONET_LABELS[int(label)],
                    "native_sampling_rate": native_sfreq,
                    "sampling_rate": sfreq,
                }
            )
        if channels is None:
            channels = tuple(epochs.ch_names)
            sampling_rate = sfreq
        elif tuple(epochs.ch_names) != channels:
            raise RuntimeError(f"channel mismatch in PhysioNet file: {path}")
        elif not np.isclose(sampling_rate, sfreq):
            raise RuntimeError(
                f"sampling rate mismatch after PhysioNet preprocessing: {path} has {sfreq}, "
                f"expected {sampling_rate}"
            )

    if not arrays or channels is None or sampling_rate is None:
        raise RuntimeError("no PhysioNet EEGMMI trials were extracted")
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
            "dataset": "physionet_eegmmi",
            "runs": ",".join(str(run) for run in runs),
            "l_freq": l_freq,
            "h_freq": h_freq,
            "effective_h_freq": effective_h_freq,
            "window_seconds": window_seconds,
            "target_sampling_rate": target_sfreq,
            "native_sampling_rates": ",".join(str(rate) for rate in sorted(set(native_sfreqs.values()))),
            "resample_policy": PHYSIONET_RESAMPLE_POLICY,
        },
    )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_npz_trials(batch, out / "trials.npz")
    metadata = pd.DataFrame(rows)
    metadata.to_csv(out / "trials.csv", index=False)
    return batch, metadata
