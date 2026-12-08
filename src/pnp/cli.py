"""Download and preprocess the EEG datasets used in the study."""

from __future__ import annotations

import argparse

from .datasets import (
    download_bci_iv_2a,
    download_physionet_eegmmi,
    preprocess_bci_iv_2a,
    preprocess_physionet_eegmmi,
)
from .datasets.download import parse_int_list


def _download_data(args: argparse.Namespace) -> int:
    datasets = args.dataset
    if "all" in datasets:
        datasets = ["bci_iv_2a", "physionet_eegmmi"]
    if "bci_iv_2a" in datasets:
        raw = download_bci_iv_2a(args.bci_raw_dir, force=args.force)
        print(f"BCI IV 2a raw data ready: {raw}")
    if "physionet_eegmmi" in datasets:
        subjects = parse_int_list(args.physionet_subjects, list(range(1, 110)))
        runs = parse_int_list(args.physionet_runs, [4, 8, 12])
        paths = download_physionet_eegmmi(
            args.physionet_raw_dir,
            subjects=subjects,
            runs=runs,
            force=args.force,
            workers=args.workers,
        )
        print(f"PhysioNet EEGMMI raw files ready: {len(paths)} files")
    return 0


def _preprocess_data(args: argparse.Namespace) -> int:
    datasets = args.dataset
    if "all" in datasets:
        datasets = ["bci_iv_2a", "physionet_eegmmi"]
    if "bci_iv_2a" in datasets:
        subjects = parse_int_list(args.bci_subjects, list(range(1, 10)))
        batch, metadata = preprocess_bci_iv_2a(
            args.bci_raw_dir,
            args.bci_output_dir,
            subjects=subjects,
            l_freq=args.l_freq,
            h_freq=args.h_freq,
            trial_offset_seconds=args.bci_trial_offset_seconds,
            window_seconds=args.window_seconds,
            resample_hz=args.resample_hz,
        )
        print(
            "BCI IV 2a processed: "
            f"{batch.n_trials} trials, {batch.n_channels} channels, "
            f"{batch.n_samples} samples, {len(metadata)} metadata rows"
        )
    if "physionet_eegmmi" in datasets:
        subjects = parse_int_list(args.physionet_subjects, list(range(1, 110)))
        runs = parse_int_list(args.physionet_runs, [4, 8, 12])
        batch, metadata = preprocess_physionet_eegmmi(
            args.physionet_raw_dir,
            args.physionet_output_dir,
            subjects=subjects,
            runs=runs,
            l_freq=args.l_freq,
            h_freq=args.h_freq,
            window_seconds=args.window_seconds,
            resample_hz=args.resample_hz,
        )
        print(
            "PhysioNet EEGMMI processed: "
            f"{batch.n_trials} trials, {batch.n_channels} channels, "
            f"{batch.n_samples} samples, {len(metadata)} metadata rows"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pnp")
    sub = parser.add_subparsers(dest="command", required=True)

    download = sub.add_parser("download-data", help="download raw public EEG datasets")
    download.add_argument(
        "--dataset",
        nargs="+",
        choices=["all", "bci_iv_2a", "physionet_eegmmi"],
        default=["all"],
    )
    download.add_argument("--bci-raw-dir", default="data/raw/bci_iv_2a")
    download.add_argument("--physionet-raw-dir", default="data/raw/physionet_eegmmi")
    download.add_argument("--physionet-subjects", default="1-109")
    download.add_argument("--physionet-runs", default="4,8,12")
    download.add_argument("--workers", type=int, default=8)
    download.add_argument("--force", action="store_true")
    download.set_defaults(func=_download_data)

    preprocess = sub.add_parser("preprocess-data", help="preprocess downloaded EEG datasets")
    preprocess.add_argument(
        "--dataset",
        nargs="+",
        choices=["all", "bci_iv_2a", "physionet_eegmmi"],
        default=["all"],
    )
    preprocess.add_argument("--bci-raw-dir", default="data/raw/bci_iv_2a")
    preprocess.add_argument("--bci-output-dir", default="data/processed/bci_iv_2a")
    preprocess.add_argument("--bci-subjects", default="1-9")
    preprocess.add_argument("--bci-trial-offset-seconds", type=float, default=2.0)
    preprocess.add_argument("--physionet-raw-dir", default="data/raw/physionet_eegmmi")
    preprocess.add_argument("--physionet-output-dir", default="data/processed/physionet_eegmmi")
    preprocess.add_argument("--physionet-subjects", default="1-109")
    preprocess.add_argument("--physionet-runs", default="4,8,12")
    preprocess.add_argument("--l-freq", type=float, default=1.0)
    preprocess.add_argument("--h-freq", type=float, default=40.0)
    preprocess.add_argument("--window-seconds", type=float, default=4.0)
    preprocess.add_argument("--resample-hz", type=float, default=None)
    preprocess.set_defaults(func=_preprocess_data)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
