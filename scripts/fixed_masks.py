#!/usr/bin/env python3
"""Evaluate persistent session-level channel loss using frozen BCI checkpoints."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

from analysis_stats import (
    bh_adjust,
    bootstrap_mean,
    crossed_bootstrap,
    signed_rank,
)
from benchmark import (
    metric_frame,
)
from pnp.covariance_geometry import regularized_covariances
from pnp.data import BCI_IV_2A_EEG_CHANNELS
from pnp.datasets.npz import load_npz_trials
from pnp.eeg_interpolation import spherical_spline_channel_interpolate
from pnp.restoration import create_restorer


BENCHMARK = Path("outputs/pnp_channel_benchmark")
DEFAULT_OUTPUT = Path("outputs/pnp_tnsre_fixed_session_masks_v1")
MODELS = ("ddpm_hdc", "mcfm_hdc", "saits")
SEEDS = (20260512, 20260522, 20260601)
SEVERITIES = {"moderate": 3, "severe": 6}
ENDPOINTS = (
    "mae_miss",
    "rmse_miss",
    "oas_frobenius_error",
    "oas_log_euclidean_error",
    "oas_airm_error",
)
MASK_SEED = 20260816
N_PATTERNS = 3


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "baseline", "run", "stats"), required=True)
    parser.add_argument("--benchmark-dir", default=str(BENCHMARK))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--bootstrap-reps", type=int, default=10000)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sha256_array(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).view(np.uint8)).hexdigest()


def load_bundle(benchmark: Path) -> dict[str, np.ndarray]:
    with np.load(benchmark / "prepared" / "bci" / "bundle.npz", allow_pickle=False) as archive:
        return {name: np.asarray(archive[name]) for name in archive.files}


def fixed_session_mask(
    *,
    subjects: np.ndarray,
    n_channels: int,
    n_samples: int,
    drop_channels: int,
    pattern: int,
) -> np.ndarray:
    mask = np.ones((len(subjects), n_channels, n_samples), dtype=bool)
    for subject in np.unique(subjects).astype(int):
        rng = np.random.default_rng(
            np.random.SeedSequence([MASK_SEED, subject, drop_channels, pattern])
        )
        dropped = np.sort(rng.choice(n_channels, size=drop_channels, replace=False))
        positions = np.flatnonzero(subjects == subject)
        mask[positions[:, None], dropped[None, :], :] = False
    return mask


def prepare(benchmark: Path, output: Path, overwrite: bool) -> None:
    marker = output / "prepared" / "DONE.json"
    if marker.is_file() and not overwrite:
        print(marker.read_text(encoding="utf-8"))
        return
    batch = load_npz_trials("data/processed/bci_iv_2a/trials.npz")
    bundle = load_bundle(benchmark)
    subjects = bundle["score_subjects"].astype(int)
    arrays: dict[str, np.ndarray] = {}
    rows: list[dict[str, object]] = []
    for severity, n_drop in SEVERITIES.items():
        for pattern in range(N_PATTERNS):
            mask = fixed_session_mask(
                subjects=subjects,
                n_channels=batch.n_channels,
                n_samples=batch.n_samples,
                drop_channels=n_drop,
                pattern=pattern,
            )
            arrays[f"mask__{severity}__{pattern}"] = mask
            for subject in sorted(np.unique(subjects).astype(int)):
                first = np.flatnonzero(subjects == subject)[0]
                dropped = np.flatnonzero(~mask[first, :, 0])
                rows.append(
                    {
                        "subject": subject,
                        "severity": severity,
                        "pattern": pattern,
                        "n_dropped_channels": n_drop,
                        "dropped_channel_indices": ";".join(map(str, dropped)),
                        "dropped_channels": ";".join(BCI_IV_2A_EEG_CHANNELS[index] for index in dropped),
                        "stored_channel_labels": ";".join(batch.channels[index] for index in dropped),
                        "mask_sha256": sha256_array(mask[subjects == subject]),
                    }
                )
    destination = output / "prepared"
    destination.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination / "fixed_session_masks.npz", **arrays)
    pd.DataFrame(rows).to_csv(destination / "mask_manifest.csv", index=False)
    write_json(
        marker,
        {
            "completed_at_utc": utc_now(),
            "mask_seed": MASK_SEED,
            "n_patterns_per_subject_severity": N_PATTERNS,
            "n_subjects": int(np.unique(subjects).size),
            "status": "complete",
        },
    )


def load_checkpoint(path: Path, model: str, *, n_channels: int, n_samples: int, device: str) -> Any:
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=False)
    restorer = create_restorer(model)
    for name, value in payload["config"].items():
        if hasattr(restorer, name):
            setattr(restorer, name, value)
    restorer.device = device
    if model == "saits":
        restorer._initialize_model(n_channels, n_samples)
    else:
        restorer._initialize_model(n_channels)
    restorer.model_.load_state_dict(payload["state_dict"], strict=True)
    restorer.mean_ = np.asarray(payload["mean"])
    restorer.scale_ = np.asarray(payload["scale"])
    return restorer


def evaluate(
    *,
    benchmark: Path,
    output: Path,
    model: str,
    seed: int,
    device: str,
    overwrite: bool,
) -> None:
    run_dir = output / "runs" / f"{model}_seed_{seed}"
    done = run_dir / "DONE.json"
    if done.is_file() and not overwrite:
        print(done.read_text(encoding="utf-8"))
        return
    batch = load_npz_trials("data/processed/bci_iv_2a/trials.npz")
    bundle = load_bundle(benchmark)
    target = batch.signals[bundle["score_indices"].astype(int)]
    with np.load(output / "prepared" / "fixed_session_masks.npz", allow_pickle=False) as archive:
        masks = {name: np.asarray(archive[name]) for name in archive.files}
    if model == "spherical_spline":
        restorer = None
        checkpoint = None
    else:
        checkpoint = (
            benchmark
            / "runs"
            / "bci"
            / "full_cohort"
            / f"{model}_channel_mask_seed_{seed}"
            / "checkpoint.pt"
        )
        restorer = load_checkpoint(
            checkpoint,
            model,
            n_channels=batch.n_channels,
            n_samples=batch.n_samples,
            device=device,
        )
    started = perf_counter()
    frames: list[pd.DataFrame] = []
    for severity in SEVERITIES:
        for pattern in range(N_PATTERNS):
            mask = masks[f"mask__{severity}__{pattern}"]
            corrupted = np.where(mask, target, 0.0)
            if restorer is None:
                restored = spherical_spline_channel_interpolate(
                    corrupted, mask, batch.channels
                )
            else:
                restored = restorer.restore(corrupted, mask)
            restored = np.where(mask, target, restored)
            frame = metric_frame(
                restored=restored,
                corrupted=corrupted,
                target=target,
                mask=mask,
                bundle=bundle,
                trial_indices=bundle["score_indices"].astype(int),
                subjects=bundle["score_subjects"].astype(int),
                labels=bundle["score_labels"].astype(int),
                model=model,
                seed=seed,
                condition="fixed_session_channel_dropout",
                severity=severity,
                training_contract=("spatial_classical" if restorer is None else "channel_mask"),
                evaluation_scope="fixed_session_sensitivity",
                corrupted_oas=regularized_covariances(corrupted, estimator="oas"),
                artifact_marked=bundle["score_artifact_marked"].astype(bool),
            )
            frame["mask_pattern"] = pattern
            frames.append(frame)
    run_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(run_dir / "trial_metrics.csv", index=False)
    write_json(
        done,
        {
            "checkpoint": None if checkpoint is None else str(checkpoint),
            "completed_at_utc": utc_now(),
            "model": model,
            "n_patterns_per_subject_severity": N_PATTERNS,
            "seed": seed,
            "status": "complete",
            "total_seconds": perf_counter() - started,
        },
    )


def statistics(output: Path, reps: int) -> None:
    paths = sorted((output / "runs").glob("*/trial_metrics.csv"))
    frames = [pd.read_csv(path) for path in paths]
    if len(frames) != 1 + len(MODELS) * len(SEEDS):
        raise RuntimeError(f"fixed-session runs incomplete: {len(frames)} tables")
    trial = pd.concat(frames, ignore_index=True)
    units = trial.groupby(
        ["model", "seed", "subject", "severity"],
        observed=True,
        as_index=False,
    )[list(ENDPOINTS)].mean()
    baseline = units.loc[units["model"].eq("spherical_spline")].drop(columns=["model", "seed"])
    learned = units.loc[units["model"].isin(MODELS)].copy()
    paired = learned.merge(
        baseline,
        on=["subject", "severity"],
        suffixes=("_learned", "_spherical"),
        validate="many_to_one",
    )
    for endpoint in ENDPOINTS:
        paired[f"delta_{endpoint}"] = paired[f"{endpoint}_learned"] - paired[f"{endpoint}_spherical"]
    rng = np.random.default_rng(MASK_SEED)
    rows: list[dict[str, object]] = []
    for (model, severity), group in paired.groupby(["model", "severity"], observed=True, sort=True):
        for endpoint in ENDPOINTS:
            column = f"delta_{endpoint}"
            subject_values = group.groupby("subject", observed=True)[column].mean()
            mean, low, high = bootstrap_mean(subject_values.to_numpy(float), reps=reps, rng=rng)
            crossed_mean, crossed_low, crossed_high = crossed_bootstrap(
                group[["subject", "seed", column]], column, reps=reps, rng=rng
            )
            rows.append(
                {
                    "model": model,
                    "severity": severity,
                    "endpoint": endpoint,
                    "participant_mean": mean,
                    "participant_ci95_low": low,
                    "participant_ci95_high": high,
                    "crossed_mean": crossed_mean,
                    "crossed_ci95_low": crossed_low,
                    "crossed_ci95_high": crossed_high,
                    "positive_participants": int((subject_values > 0).sum()),
                    "negative_participants": int((subject_values < 0).sum()),
                    "wilcoxon_p_two_sided": signed_rank(subject_values.to_numpy(float)),
                }
            )
    inference = pd.DataFrame(rows)
    inference["wilcoxon_q_bh"] = np.nan
    for endpoint, indices in inference.groupby("endpoint", observed=True).groups.items():
        del endpoint
        inference.loc[indices, "wilcoxon_q_bh"] = bh_adjust(
            inference.loc[indices, "wilcoxon_p_two_sided"]
        )
    stats = output / "statistics"
    stats.mkdir(parents=True, exist_ok=True)
    units.to_csv(stats / "fixed_session_participant_seed_units.csv", index=False)
    paired.to_csv(stats / "fixed_session_paired_units.csv", index=False)
    inference.to_csv(stats / "fixed_session_inference.csv", index=False)
    write_json(
        stats / "DONE.json",
        {
            "completed_at_utc": utc_now(),
            "n_patterns_per_subject_severity": N_PATTERNS,
            "status": "complete",
        },
    )


def main() -> int:
    args = build_parser().parse_args()
    benchmark = Path(args.benchmark_dir)
    output = Path(args.output_dir)
    if args.stage == "prepare":
        prepare(benchmark, output, bool(args.overwrite))
    elif args.stage == "baseline":
        evaluate(
            benchmark=benchmark,
            output=output,
            model="spherical_spline",
            seed=0,
            device=str(args.device),
            overwrite=bool(args.overwrite),
        )
    elif args.stage == "run":
        if args.model is None or args.seed is None:
            raise ValueError("--model and --seed are required for run stage")
        evaluate(
            benchmark=benchmark,
            output=output,
            model=args.model,
            seed=int(args.seed),
            device=str(args.device),
            overwrite=bool(args.overwrite),
        )
    else:
        statistics(output, int(args.bootstrap_reps))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
