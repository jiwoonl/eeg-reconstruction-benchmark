#!/usr/bin/env python3
"""Run the fixed V4 matched-channel and generalization benchmark."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import fields
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import sys
from time import perf_counter
from typing import Any, Iterable, Iterator

import numpy as np
import pandas as pd

from analysis_stats import (
    bh_adjust,
    bootstrap_mean,
    crossed_bootstrap,
    signed_rank,
)
from pnp.covariance_geometry import (
    frobenius_distance,
    log_euclidean_mean,
    matrix_inverse_sqrt,
    matrix_log,
    regularized_covariances,
)
from pnp.datasets.npz import load_npz_trials
from pnp.eeg_interpolation import spherical_spline_channel_interpolate
from pnp.metrics import data_consistency_error, missing_region_errors_by_trial
from pnp.restoration.registry import create_restorer


DEFAULT_OUTPUT_DIR = Path(
    "outputs/pnp_channel_benchmark"
)
DEFAULT_ARTIFACT_MANIFEST = Path("protocol/trials.csv")
PROTOCOL_SHA256 = "47f0e2c98eebf73c9b9b7cb58890ee81ea3852c59b0755b95b5e4a541c118650"
MODELS = ("ddpm_hdc", "mcfm_hdc", "saits")
SEEDS = (20260512, 20260522, 20260601)
PHYSIONET_HELDOUT = (
    2,
    8,
    9,
    10,
    13,
    16,
    21,
    27,
    30,
    32,
    36,
    40,
    41,
    44,
    45,
    51,
    53,
    55,
    59,
    69,
    72,
    75,
    85,
    94,
    97,
    98,
    100,
    101,
    105,
    107,
)
ENDPOINTS = (
    "mae_miss",
    "rmse_miss",
    "oas_frobenius_error",
    "oas_log_euclidean_error",
    "oas_airm_error",
    "ledoit_wolf_frobenius_error",
    "ledoit_wolf_log_euclidean_error",
    "ledoit_wolf_airm_error",
    "oas_reference_movement_frobenius",
)
LOWER_IS_BETTER = {endpoint: not endpoint.startswith("oas_reference_movement") for endpoint in ENDPOINTS}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        required=True,
        choices=(
            "prepare-bci",
            "prepare-physionet",
            "baseline-bci",
            "baseline-physionet",
            "run-bci-full",
            "run-bci-loso",
            "run-physionet",
            "stats",
        ),
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--artifact-manifest", default=str(DEFAULT_ARTIFACT_MANIFEST))
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--training-contract",
        choices=("point_mask", "channel_mask"),
    )
    parser.add_argument("--heldout-subject", type=int)
    parser.add_argument("--bootstrap-reps", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260724)
    parser.add_argument("--zuna-seeds", default="333", help="Expected BCI ZUNA inference seeds for statistics")
    parser.add_argument(
        "--save-arrays",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _seed_for_trial(mask_seed: int, trial_index: int, drop_channels: int) -> int:
    sequence = np.random.SeedSequence([mask_seed, trial_index, drop_channels])
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def deterministic_channel_masks(
    shape: tuple[int, int, int],
    trial_indices: np.ndarray,
    *,
    drop_channels: int,
    mask_seed: int,
) -> np.ndarray:
    n_trials, n_channels, n_samples = shape
    if len(trial_indices) != n_trials:
        raise ValueError("trial index count does not match signal count")
    if not 0 < drop_channels < n_channels:
        raise ValueError("drop_channels must retain at least one channel")
    mask = np.ones(shape, dtype=bool)
    for position, trial_index in enumerate(trial_indices):
        rng = np.random.default_rng(
            _seed_for_trial(mask_seed, int(trial_index), drop_channels)
        )
        missing = rng.choice(n_channels, size=drop_channels, replace=False)
        mask[position, missing, :] = False
    return mask


def _stratified_select(
    metadata: pd.DataFrame,
    candidates: np.ndarray,
    *,
    group_columns: tuple[str, ...],
    count: int,
    seed: int,
) -> np.ndarray:
    frame = metadata.loc[candidates].copy()
    groups: list[list[int]] = []
    for group_number, (_, part) in enumerate(
        frame.groupby(list(group_columns), sort=True)
    ):
        values = part.index.to_numpy(dtype=int)
        rng = np.random.default_rng(seed + group_number)
        groups.append(rng.permutation(values).tolist())
    order_rng = np.random.default_rng(seed + 100000)
    selected: list[int] = []
    depth = 0
    while len(selected) < count:
        group_order = order_rng.permutation(len(groups))
        added = 0
        for group_index in group_order:
            group = groups[int(group_index)]
            if depth < len(group):
                selected.append(int(group[depth]))
                added += 1
                if len(selected) == count:
                    break
        if added == 0:
            break
        depth += 1
    if len(selected) != count:
        raise RuntimeError(f"could select only {len(selected)} of {count} trials")
    return np.asarray(sorted(selected), dtype=int)


def _artifact_lookup(path: Path) -> pd.Series:
    frame = pd.read_csv(path, usecols=["trial_index", "artifact_marked"])
    values = (
        frame["artifact_marked"].astype(str).str.lower().map({"true": True, "false": False})
    )
    if values.isna().any():
        raise RuntimeError("invalid artifact flags")
    return pd.Series(values.to_numpy(bool), index=frame["trial_index"].to_numpy(int))


def _reference_payload(signals: np.ndarray) -> dict[str, np.ndarray]:
    oas = regularized_covariances(signals, estimator="oas")
    lw = regularized_covariances(signals, estimator="ledoit_wolf")
    return {
        "reference_oas_arithmetic": oas.mean(axis=0),
        "reference_oas_log_euclidean": log_euclidean_mean(oas),
        "reference_lw_arithmetic": lw.mean(axis=0),
        "reference_lw_log_euclidean": log_euclidean_mean(lw),
    }


def _target_payload(signals: np.ndarray) -> dict[str, np.ndarray]:
    oas = regularized_covariances(signals, estimator="oas")
    lw = regularized_covariances(signals, estimator="ledoit_wolf")
    return {
        "target_oas": oas,
        "target_oas_log": matrix_log(oas),
        "target_oas_inverse_sqrt": matrix_inverse_sqrt(oas),
        "target_ledoit_wolf": lw,
        "target_ledoit_wolf_log": matrix_log(lw),
        "target_ledoit_wolf_inverse_sqrt": matrix_inverse_sqrt(lw),
    }


def _log_distance_from_target_log(
    covariances: np.ndarray,
    target_log: np.ndarray,
) -> np.ndarray:
    difference = matrix_log(covariances) - target_log
    return np.sqrt(np.sum(difference * difference, axis=(1, 2)))


def _airm_distance_from_target_inverse_sqrt(
    covariances: np.ndarray,
    target_inverse_sqrt: np.ndarray,
) -> np.ndarray:
    congruence = np.einsum(
        "nij,njk,nkl->nil",
        target_inverse_sqrt,
        covariances,
        target_inverse_sqrt,
    )
    congruence = 0.5 * (congruence + np.swapaxes(congruence, -1, -2))
    eigenvalues = np.maximum(np.linalg.eigvalsh(congruence), 1.0e-12)
    return np.sqrt(np.sum(np.log(eigenvalues) ** 2, axis=1))


def prepare_bci(output_dir: Path, artifact_manifest: Path, overwrite: bool) -> None:
    stage_dir = output_dir / "prepared" / "bci"
    marker = stage_dir / "PREPARED.json"
    if marker.is_file() and not overwrite:
        print(f"already prepared: {marker}")
        return
    stage_dir.mkdir(parents=True, exist_ok=True)
    trials_path = Path("data/processed/bci_iv_2a/trials.npz")
    metadata_path = Path("data/processed/bci_iv_2a/trials.csv")
    batch = load_npz_trials(trials_path)
    metadata = pd.read_csv(metadata_path)
    assignments = pd.read_csv(DEFAULT_ARTIFACT_MANIFEST, usecols=["trial_index", "role"])
    fit_indices = np.sort(
        assignments.loc[assignments["role"].eq("model_fit"), "trial_index"].to_numpy(int)
    )
    reference_indices = np.sort(
        assignments.loc[
            assignments["role"].eq("reference_calibration"), "trial_index"
        ].to_numpy(int)
    )
    score_indices = np.sort(
        metadata.index[
            metadata["session"].astype(str).eq("E")
        ].to_numpy(dtype=int)
    )
    score_signals = batch.signals[score_indices]
    score_subjects = metadata.loc[score_indices, "subject"].to_numpy(int)
    score_labels = batch.labels[score_indices]
    artifact = _artifact_lookup(artifact_manifest)
    score_artifact = artifact.loc[score_indices].to_numpy(bool)
    mask_3 = deterministic_channel_masks(
        score_signals.shape,
        score_indices,
        drop_channels=3,
        mask_seed=20260719,
    )
    mask_6 = deterministic_channel_masks(
        score_signals.shape,
        score_indices,
        drop_channels=6,
        mask_seed=20260719,
    )
    corrupted_3 = np.where(mask_3, score_signals, 0.0)
    corrupted_6 = np.where(mask_6, score_signals, 0.0)
    payload = {
        "fit_indices": fit_indices,
        "reference_indices": reference_indices,
        "score_indices": score_indices,
        "score_subjects": score_subjects,
        "score_labels": score_labels,
        "score_artifact_marked": score_artifact,
        "mask__channel_dropout_moderate": mask_3,
        "mask__channel_dropout_severe": mask_6,
        "corrupted_oas__channel_dropout_moderate": regularized_covariances(
            corrupted_3, estimator="oas"
        ),
        "corrupted_oas__channel_dropout_severe": regularized_covariances(
            corrupted_6, estimator="oas"
        ),
        **_target_payload(score_signals),
        **_reference_payload(batch.signals[reference_indices]),
    }
    np.savez_compressed(stage_dir / "bundle.npz", **payload)
    manifest = metadata.loc[score_indices].copy().reset_index(names="trial_index")
    manifest["artifact_marked"] = score_artifact
    manifest["role"] = "all_session_e_score"
    manifest.to_csv(stage_dir / "score_manifest.csv", index=False)
    write_json(
        marker,
        {
            "created_at_utc": utc_now(),
            "dataset": "bci_iv_2a",
            "trials_npz": str(trials_path),
            "trials_npz_sha256": sha256(trials_path),
            "metadata_csv": str(metadata_path),
            "metadata_csv_sha256": sha256(metadata_path),
            "n_fit": len(fit_indices),
            "n_reference": len(reference_indices),
            "n_score": len(score_indices),
            "n_subjects": int(np.unique(score_subjects).size),
            "mask_seed": 20260719,
            "drop_channels": [3, 6],
        },
    )


def prepare_physionet(output_dir: Path, overwrite: bool) -> None:
    stage_dir = output_dir / "prepared" / "physionet"
    marker = stage_dir / "PREPARED.json"
    if marker.is_file() and not overwrite:
        print(f"already prepared: {marker}")
        return
    stage_dir.mkdir(parents=True, exist_ok=True)
    trials_path = Path("data/processed/physionet_eegmmi/trials.npz")
    metadata_path = Path("data/processed/physionet_eegmmi/trials.csv")
    batch = load_npz_trials(trials_path)
    metadata = pd.read_csv(metadata_path)
    heldout = np.asarray(PHYSIONET_HELDOUT, dtype=int)
    score_indices = metadata.index[metadata["subject"].isin(heldout)].to_numpy(int)
    candidate = metadata.index[~metadata["subject"].isin(heldout)].to_numpy(int)
    fit_indices = _stratified_select(
        metadata,
        candidate,
        group_columns=("subject", "run", "label"),
        count=1512,
        seed=20260724,
    )
    remaining = np.setdiff1d(candidate, fit_indices, assume_unique=True)
    reference_indices = _stratified_select(
        metadata,
        remaining,
        group_columns=("subject", "run", "label"),
        count=512,
        seed=20260725,
    )
    score_indices = np.sort(score_indices)
    score_signals = batch.signals[score_indices]
    score_subjects = metadata.loc[score_indices, "subject"].to_numpy(int)
    score_labels = batch.labels[score_indices]
    mask_8 = deterministic_channel_masks(
        score_signals.shape,
        score_indices,
        drop_channels=8,
        mask_seed=20260719,
    )
    mask_16 = deterministic_channel_masks(
        score_signals.shape,
        score_indices,
        drop_channels=16,
        mask_seed=20260719,
    )
    corrupted_8 = np.where(mask_8, score_signals, 0.0)
    corrupted_16 = np.where(mask_16, score_signals, 0.0)
    payload = {
        "fit_indices": fit_indices,
        "reference_indices": reference_indices,
        "score_indices": score_indices,
        "score_subjects": score_subjects,
        "score_labels": score_labels,
        "mask__channel_dropout_moderate": mask_8,
        "mask__channel_dropout_severe": mask_16,
        "corrupted_oas__channel_dropout_moderate": regularized_covariances(
            corrupted_8, estimator="oas"
        ),
        "corrupted_oas__channel_dropout_severe": regularized_covariances(
            corrupted_16, estimator="oas"
        ),
        **_target_payload(score_signals),
        **_reference_payload(batch.signals[reference_indices]),
    }
    np.savez_compressed(stage_dir / "bundle.npz", **payload)
    metadata.loc[fit_indices].assign(role="model_fit").reset_index(
        names="trial_index"
    ).to_csv(stage_dir / "fit_manifest.csv", index=False)
    metadata.loc[reference_indices].assign(role="reference_calibration").reset_index(
        names="trial_index"
    ).to_csv(stage_dir / "reference_manifest.csv", index=False)
    metadata.loc[score_indices].assign(role="heldout_score").reset_index(
        names="trial_index"
    ).to_csv(stage_dir / "score_manifest.csv", index=False)
    write_json(
        marker,
        {
            "created_at_utc": utc_now(),
            "dataset": "physionet_eegmmi",
            "trials_npz": str(trials_path),
            "trials_npz_sha256": sha256(trials_path),
            "metadata_csv": str(metadata_path),
            "metadata_csv_sha256": sha256(metadata_path),
            "split_seed": 20260724,
            "heldout_subjects": list(PHYSIONET_HELDOUT),
            "n_training_subjects": int(metadata.loc[fit_indices, "subject"].nunique()),
            "n_fit": len(fit_indices),
            "n_reference": len(reference_indices),
            "n_score": len(score_indices),
            "n_score_subjects": int(np.unique(score_subjects).size),
            "mask_seed": 20260719,
            "drop_channels": [8, 16],
        },
    )


def load_prepared(output_dir: Path, dataset: str) -> dict[str, np.ndarray]:
    path = output_dir / "prepared" / dataset / "bundle.npz"
    with np.load(path, allow_pickle=False) as archive:
        return {key: np.asarray(archive[key]) for key in archive.files}


def restored_array_for_storage(restored: np.ndarray) -> np.ndarray:
    """Keep compact float32 output unless it would create infinities."""
    values = np.asarray(restored)
    nonfinite = int((~np.isfinite(values)).sum())
    if nonfinite:
        raise FloatingPointError(
            f"refusing to store {nonfinite} non-finite reconstructed values"
        )
    maximum = float(np.max(np.abs(values))) if values.size else 0.0
    float32_max = float(np.finfo(np.float32).max)
    dtype = np.float32 if maximum <= float32_max else np.float64
    return values.astype(dtype)


def dataset_paths(dataset: str) -> tuple[Path, Path]:
    if dataset == "bci":
        return (
            Path("data/processed/bci_iv_2a/trials.npz"),
            Path("data/processed/bci_iv_2a/trials.csv"),
        )
    if dataset == "physionet":
        return (
            Path("data/processed/physionet_eegmmi/trials.npz"),
            Path("data/processed/physionet_eegmmi/trials.csv"),
        )
    raise ValueError(dataset)


def metric_frame(
    *,
    restored: np.ndarray,
    corrupted: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    bundle: dict[str, np.ndarray],
    trial_indices: np.ndarray,
    subjects: np.ndarray,
    labels: np.ndarray,
    model: str,
    seed: int,
    condition: str,
    severity: str,
    training_contract: str,
    evaluation_scope: str,
    corrupted_oas: np.ndarray,
    artifact_marked: np.ndarray | None = None,
) -> pd.DataFrame:
    sample = missing_region_errors_by_trial(restored, target, mask)
    restored_oas = regularized_covariances(restored, estimator="oas")
    restored_lw = regularized_covariances(restored, estimator="ledoit_wolf")
    target_oas = bundle["target_oas"]
    target_lw = bundle["target_ledoit_wolf"]
    target_oas_log = bundle.get("target_oas_log")
    if target_oas_log is None:
        target_oas_log = matrix_log(target_oas)
    target_lw_log = bundle.get("target_ledoit_wolf_log")
    if target_lw_log is None:
        target_lw_log = matrix_log(target_lw)
    target_oas_inverse_sqrt = bundle.get("target_oas_inverse_sqrt")
    if target_oas_inverse_sqrt is None:
        target_oas_inverse_sqrt = matrix_inverse_sqrt(target_oas)
    target_lw_inverse_sqrt = bundle.get("target_ledoit_wolf_inverse_sqrt")
    if target_lw_inverse_sqrt is None:
        target_lw_inverse_sqrt = matrix_inverse_sqrt(target_lw)
    return pd.DataFrame(
        {
            "trial_index": trial_indices,
            "subject": subjects,
            "label": labels,
            "model": model,
            "seed": int(seed),
            "condition": condition,
            "severity": severity,
            "training_contract": training_contract,
            "evaluation_scope": evaluation_scope,
            "artifact_marked": (
                np.zeros(len(trial_indices), dtype=bool)
                if artifact_marked is None
                else np.asarray(artifact_marked, dtype=bool)
            ),
            "mae_miss": sample["mae_miss"],
            "rmse_miss": sample["rmse_miss"],
            "dce": data_consistency_error(restored, corrupted, mask),
            "oas_frobenius_error": frobenius_distance(
                restored_oas, target_oas
            ),
            "oas_log_euclidean_error": _log_distance_from_target_log(
                restored_oas, target_oas_log
            ),
            "oas_airm_error": _airm_distance_from_target_inverse_sqrt(
                restored_oas, target_oas_inverse_sqrt
            ),
            "ledoit_wolf_frobenius_error": frobenius_distance(
                restored_lw, target_lw
            ),
            "ledoit_wolf_log_euclidean_error": _log_distance_from_target_log(
                restored_lw, target_lw_log
            ),
            "ledoit_wolf_airm_error": _airm_distance_from_target_inverse_sqrt(
                restored_lw, target_lw_inverse_sqrt
            ),
            "oas_reference_movement_frobenius": frobenius_distance(
                corrupted_oas, bundle["reference_oas_arithmetic"]
            )
            - frobenius_distance(
                restored_oas, bundle["reference_oas_arithmetic"]
            ),
        }
    )


def score_restorer(
    *,
    restorer: Any,
    batch: Any,
    bundle: dict[str, np.ndarray],
    score_keep: np.ndarray,
    model: str,
    seed: int,
    training_contract: str,
    evaluation_scope: str,
    save_arrays: bool,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    target = batch.signals[bundle["score_indices"][score_keep]]
    indices = bundle["score_indices"][score_keep].astype(int)
    subjects = bundle["score_subjects"][score_keep].astype(int)
    labels = bundle["score_labels"][score_keep].astype(int)
    artifact_marked = (
        bundle["score_artifact_marked"][score_keep].astype(bool)
        if "score_artifact_marked" in bundle
        else np.zeros(score_keep.sum(), dtype=bool)
    )
    local_bundle = dict(bundle)
    local_bundle["target_oas"] = bundle["target_oas"][score_keep]
    local_bundle["target_ledoit_wolf"] = bundle["target_ledoit_wolf"][score_keep]
    for key in (
        "target_oas_log",
        "target_oas_inverse_sqrt",
        "target_ledoit_wolf_log",
        "target_ledoit_wolf_inverse_sqrt",
    ):
        if key in bundle:
            local_bundle[key] = bundle[key][score_keep]
    frames: list[pd.DataFrame] = []
    arrays: dict[str, np.ndarray] = {}
    for severity in ("moderate", "severe"):
        condition = f"channel_dropout_{severity}"
        mask = bundle[f"mask__{condition}"][score_keep].astype(bool)
        corrupted = np.where(mask, target, 0.0)
        restored = restorer.restore(corrupted, mask)
        frame = metric_frame(
            restored=restored,
            corrupted=corrupted,
            target=target,
            mask=mask,
            bundle=local_bundle,
            trial_indices=indices,
            subjects=subjects,
            labels=labels,
            model=model,
            seed=seed,
            condition=condition,
            severity=severity,
            training_contract=training_contract,
            evaluation_scope=evaluation_scope,
            corrupted_oas=bundle[f"corrupted_oas__{condition}"][score_keep],
            artifact_marked=artifact_marked,
        )
        if float(frame["dce"].max()) != 0.0:
            raise RuntimeError(f"{model} changed observed samples under {condition}")
        frames.append(frame)
        if save_arrays:
            arrays[f"restored__{condition}"] = restored_array_for_storage(restored)
    return pd.concat(frames, ignore_index=True), arrays


def baseline(
    *,
    dataset: str,
    output_dir: Path,
    save_arrays: bool,
    overwrite: bool,
) -> None:
    run_dir = output_dir / "runs" / dataset / "baseline_spherical_spline"
    done = run_dir / "DONE.json"
    if done.is_file() and not overwrite:
        print(f"already complete: {done}")
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    trials_path, _ = dataset_paths(dataset)
    batch = load_npz_trials(trials_path)
    bundle = load_prepared(output_dir, dataset)
    score_keep = np.ones(bundle["score_indices"].size, dtype=bool)

    class SphericalRestorer:
        def restore(self, corrupted: np.ndarray, mask: np.ndarray) -> np.ndarray:
            return spherical_spline_channel_interpolate(
                corrupted, mask, batch.channels
            )

    metrics, arrays = score_restorer(
        restorer=SphericalRestorer(),
        batch=batch,
        bundle=bundle,
        score_keep=score_keep,
        model="spherical_spline",
        seed=0,
        training_contract="spatial_classical",
        evaluation_scope="full_cohort",
        save_arrays=save_arrays,
    )
    metrics.to_csv(run_dir / "trial_metrics.csv", index=False)
    if arrays:
        np.savez_compressed(run_dir / "restored_arrays.npz", **arrays)
    write_json(
        done,
        {
            "completed_at_utc": utc_now(),
            "dataset": dataset,
            "model": "spherical_spline",
            "n_rows": len(metrics),
        },
    )


def _locked_environment(
    *,
    model: str,
    seed: int,
    contract: str,
    drop_channels: tuple[int, int],
) -> dict[str, str]:
    prefix = {
        "ddpm_hdc": "DDPM",
        "mcfm_hdc": "MCFM",
        "saits": "SAITS",
    }[model]
    return {
        f"PNP_{prefix}_SEED": str(seed),
        f"PNP_{prefix}_TRAIN_MASK_KIND": (
            "channel_dropout" if contract == "channel_mask" else "random_point"
        ),
        f"PNP_{prefix}_TRAIN_DROP_CHANNELS": ",".join(
            str(value) for value in drop_channels
        ),
    }


def assert_locked_budget() -> None:
    expected = {
        "PNP_DDPM_EPOCHS": "60",
        "PNP_MCFM_EPOCHS": "60",
        "PNP_SAITS_EPOCHS": "60",
    }
    mismatched = {
        key: os.environ.get(key)
        for key, value in expected.items()
        if os.environ.get(key) != value
    }
    if os.environ.get("PNP_PHASE1A_BUDGET") not in {"locked", "lock"} or mismatched:
        raise RuntimeError(
            "source scripts/budget_env.sh with PNP_PHASE1A_BUDGET=locked; "
            f"mismatch={mismatched}"
        )


@contextmanager
def patched_environment(values: dict[str, str]) -> Iterator[None]:
    previous = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def checkpoint_payload(restorer: Any) -> dict[str, Any]:
    import torch

    config: dict[str, Any] = {}
    for field in fields(restorer):
        if not field.init or field.name.endswith("_"):
            continue
        value = getattr(restorer, field.name)
        if isinstance(value, (str, int, float, bool, type(None), tuple, list)):
            config[field.name] = value
    return {
        "restorer_class": restorer.__class__.__name__,
        "config": config,
        "state_dict": {
            key: value.detach().cpu()
            for key, value in restorer.model_.state_dict().items()
        },
        "mean": np.asarray(restorer.mean_),
        "scale": np.asarray(restorer.scale_),
        "torch_version": torch.__version__,
    }


def model_run(
    *,
    dataset: str,
    scope: str,
    output_dir: Path,
    model: str,
    seed: int,
    contract: str,
    heldout_subject: int | None,
    save_arrays: bool,
    overwrite: bool,
) -> None:
    assert_locked_budget()
    if dataset == "bci":
        drop_channels = (3, 6)
    else:
        drop_channels = (8, 16)
    suffix = f"{model}_{contract}_seed_{seed}"
    if heldout_subject is not None:
        suffix += f"_heldout_{heldout_subject:03d}"
    run_dir = output_dir / "runs" / dataset / scope / suffix
    done = run_dir / "DONE.json"
    if done.is_file() and not overwrite:
        print(f"already complete: {done}")
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    trials_path, metadata_path = dataset_paths(dataset)
    batch = load_npz_trials(trials_path)
    metadata = pd.read_csv(metadata_path)
    bundle = load_prepared(output_dir, dataset)
    fit_indices = bundle["fit_indices"].astype(int)
    score_keep = np.ones(bundle["score_indices"].size, dtype=bool)
    if scope == "participant_heldout":
        if heldout_subject is None:
            raise ValueError("--heldout-subject is required")
        fit_indices = fit_indices[
            metadata.loc[fit_indices, "subject"].to_numpy(int) != heldout_subject
        ]
        score_keep = bundle["score_subjects"].astype(int) == heldout_subject
    train = batch.signals[fit_indices]
    environment = _locked_environment(
        model=model,
        seed=seed,
        contract=contract,
        drop_channels=drop_channels,
    )
    random.seed(seed)
    np.random.seed(seed)
    started = perf_counter()
    with patched_environment(environment):
        restorer = create_restorer(model)
        fit_started = perf_counter()
        restorer.fit(train)
        fit_seconds = perf_counter() - fit_started
        metrics, arrays = score_restorer(
            restorer=restorer,
            batch=batch,
            bundle=bundle,
            score_keep=score_keep,
            model=model,
            seed=seed,
            training_contract=contract,
            evaluation_scope=scope,
            save_arrays=save_arrays,
        )
        import torch

        torch.save(checkpoint_payload(restorer), run_dir / "checkpoint.pt")
        pd.DataFrame(restorer.fit_history_).to_csv(
            run_dir / "fit_history.csv", index=False
        )
        metrics.to_csv(run_dir / "trial_metrics.csv", index=False)
        if arrays:
            np.savez_compressed(run_dir / "restored_arrays.npz", **arrays)
        parameter_count = int(
            sum(value.numel() for value in restorer.model_.parameters())
        )
    provenance = {
        "completed_at_utc": utc_now(),
        "dataset": dataset,
        "scope": scope,
        "model": model,
        "seed": seed,
        "training_contract": contract,
        "heldout_subject": heldout_subject,
        "training_subjects": sorted(
            metadata.loc[fit_indices, "subject"].astype(int).unique().tolist()
        ),
        "n_fit_trials": len(fit_indices),
        "n_score_trials": int(score_keep.sum()),
        "drop_channels": list(drop_channels),
        "fit_seconds": fit_seconds,
        "total_seconds": perf_counter() - started,
        "parameter_count": parameter_count,
        "checkpoint_sha256": sha256(run_dir / "checkpoint.pt"),
        "protocol_sha256": PROTOCOL_SHA256,
        "environment": {
            key: value
            for key, value in sorted(os.environ.items())
            if key.startswith("PNP_")
        }
        | environment,
        "python": sys.version,
        "platform": platform.platform(),
    }
    write_json(run_dir / "provenance.json", provenance)
    write_json(done, {"status": "complete", **provenance})
    del restorer
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def collect_metrics(output_dir: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for path in sorted((output_dir / "runs").glob("**/trial_metrics.csv")):
        frame = pd.read_csv(path)
        parts = path.relative_to(output_dir / "runs").parts
        dataset = parts[0]
        frame["dataset"] = dataset
        if "participant_heldout" in parts:
            frame["evaluation_scope"] = "participant_heldout"
        frames.append(frame)
    if not frames:
        raise FileNotFoundError("no V4 run metrics")
    return pd.concat(frames, ignore_index=True)


def paired_spherical(metrics: pd.DataFrame) -> pd.DataFrame:
    keys = [
        "dataset",
        "trial_index",
        "subject",
        "label",
        "condition",
        "severity",
    ]
    baseline = metrics[metrics["model"].eq("spherical_spline")][
        keys + list(ENDPOINTS)
    ].drop_duplicates(keys)
    learned = metrics[metrics["model"].ne("spherical_spline")].copy()
    paired = learned.merge(
        baseline,
        on=keys,
        suffixes=("_learned", "_spherical"),
        validate="many_to_one",
    )
    for endpoint in ENDPOINTS:
        paired[f"delta_{endpoint}"] = (
            paired[f"{endpoint}_learned"]
            - paired[f"{endpoint}_spherical"]
        )
    return paired


def participant_units(paired: pd.DataFrame) -> pd.DataFrame:
    scoped = [paired.assign(artifact_scope="all")]
    if paired["dataset"].eq("bci").any():
        bci = paired[paired["dataset"].eq("bci")]
        scoped.extend(
            [
                bci[~bci["artifact_marked"].astype(bool)].assign(
                    artifact_scope="unmarked"
                ),
                bci[bci["artifact_marked"].astype(bool)].assign(
                    artifact_scope="marked"
                ),
            ]
        )
    paired = pd.concat(scoped, ignore_index=True)
    group = [
        "dataset",
        "evaluation_scope",
        "artifact_scope",
        "training_contract",
        "model",
        "seed",
        "subject",
        "condition",
        "severity",
    ]
    aggregations = {
        f"delta_{endpoint}": (f"delta_{endpoint}", "mean")
        for endpoint in ENDPOINTS
    }
    aggregations["n_trials"] = ("trial_index", "size")
    return paired.groupby(group, as_index=False).agg(**aggregations)


def inference(
    units: pd.DataFrame,
    *,
    reps: int,
    seed: int,
) -> pd.DataFrame:
    groups = [
        "dataset",
        "evaluation_scope",
        "artifact_scope",
        "training_contract",
        "model",
        "condition",
        "severity",
    ]
    rows: list[dict[str, Any]] = []
    for group_index, (key, frame) in enumerate(units.groupby(groups, sort=True)):
        base = dict(zip(groups, key))
        for endpoint_index, endpoint in enumerate(ENDPOINTS):
            column = f"delta_{endpoint}"
            subject_seed = frame.groupby(["subject", "seed"], as_index=False)[column].mean()
            subject_values = (
                subject_seed.groupby("subject")[column].mean().to_numpy(float)
            )
            mean, low, high = bootstrap_mean(
                subject_values,
                reps=reps,
                rng=np.random.default_rng(seed + group_index * 1000 + endpoint_index),
            )
            crossed_mean, crossed_low, crossed_high = crossed_bootstrap(
                subject_seed.rename(columns={column: "effect"}),
                "effect",
                reps=reps,
                rng=np.random.default_rng(
                    seed + 500000 + group_index * 1000 + endpoint_index
                ),
            )
            rows.append(
                {
                    **base,
                    "endpoint": endpoint,
                    "n_subjects": len(subject_values),
                    "n_seeds": int(subject_seed["seed"].nunique()),
                    "mean_learned_minus_spherical": mean,
                    "ci95_low": low,
                    "ci95_high": high,
                    "crossed_mean": crossed_mean,
                    "crossed_ci95_low": crossed_low,
                    "crossed_ci95_high": crossed_high,
                    "positive_subjects": int(np.sum(subject_values > 0.0)),
                    "negative_subjects": int(np.sum(subject_values < 0.0)),
                    "wilcoxon_p_two_sided": signed_rank(subject_values),
                }
            )
    result = pd.DataFrame(rows)
    result["wilcoxon_q_bh"] = np.nan
    for _, indices in result.groupby(
        [
            "dataset",
            "evaluation_scope",
            "artifact_scope",
            "training_contract",
            "endpoint",
        ]
    ).groups.items():
        result.loc[indices, "wilcoxon_q_bh"] = bh_adjust(
            result.loc[indices, "wilcoxon_p_two_sided"]
        )
    return result


def matched_training_contrasts(
    units: pd.DataFrame,
    *,
    reps: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = units[
        units["dataset"].eq("bci")
        & units["evaluation_scope"].eq("full_cohort")
        & units["artifact_scope"].eq("all")
        & units["model"].isin(MODELS)
    ].copy()
    keys = ["model", "seed", "subject", "condition", "severity"]
    channel = frame[frame["training_contract"].eq("channel_mask")]
    point = frame[frame["training_contract"].eq("point_mask")]
    endpoint_columns = [f"delta_{endpoint}" for endpoint in ENDPOINTS]
    paired = channel[keys + endpoint_columns].merge(
        point[keys + endpoint_columns],
        on=keys,
        suffixes=("_channel", "_point"),
        validate="one_to_one",
    )
    for endpoint in ENDPOINTS:
        paired[f"matched_minus_point_{endpoint}"] = (
            paired[f"delta_{endpoint}_channel"]
            - paired[f"delta_{endpoint}_point"]
        )
    rows: list[dict[str, Any]] = []
    groups = ["model", "condition", "severity"]
    for group_index, (key, group) in enumerate(paired.groupby(groups, sort=True)):
        base = dict(zip(groups, key))
        for endpoint_index, endpoint in enumerate(ENDPOINTS):
            column = f"matched_minus_point_{endpoint}"
            subject_seed = group.groupby(["subject", "seed"], as_index=False)[column].mean()
            values = subject_seed.groupby("subject")[column].mean().to_numpy(float)
            mean, low, high = bootstrap_mean(
                values,
                reps=reps,
                rng=np.random.default_rng(
                    seed + 1000000 + group_index * 1000 + endpoint_index
                ),
            )
            crossed_mean, crossed_low, crossed_high = crossed_bootstrap(
                subject_seed.rename(columns={column: "effect"}),
                "effect",
                reps=reps,
                rng=np.random.default_rng(
                    seed + 1500000 + group_index * 1000 + endpoint_index
                ),
            )
            rows.append(
                {
                    **base,
                    "endpoint": endpoint,
                    "n_subjects": len(values),
                    "n_seeds": int(subject_seed["seed"].nunique()),
                    "mean_matched_minus_point": mean,
                    "ci95_low": low,
                    "ci95_high": high,
                    "crossed_mean": crossed_mean,
                    "crossed_ci95_low": crossed_low,
                    "crossed_ci95_high": crossed_high,
                    "positive_subjects": int(np.sum(values > 0.0)),
                    "negative_subjects": int(np.sum(values < 0.0)),
                    "wilcoxon_p_two_sided": signed_rank(values),
                }
            )
    result = pd.DataFrame(rows)
    result["wilcoxon_q_bh"] = np.nan
    for _, indices in result.groupby("endpoint").groups.items():
        result.loc[indices, "wilcoxon_q_bh"] = bh_adjust(
            result.loc[indices, "wilcoxon_p_two_sided"]
        )
    return paired, result


def seed_leave_one_out(
    units: pd.DataFrame,
    *,
    reps: int,
    seed: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    groups = [
        "dataset",
        "evaluation_scope",
        "artifact_scope",
        "training_contract",
        "model",
        "condition",
        "severity",
    ]
    for group_index, (key, group) in enumerate(units.groupby(groups, sort=True)):
        base = dict(zip(groups, key))
        available = tuple(sorted(group["seed"].unique()))
        if len(available) < 2:
            continue
        for omitted in available:
            retained = group[group["seed"].ne(omitted)]
            for endpoint_index, endpoint in enumerate(ENDPOINTS):
                column = f"delta_{endpoint}"
                values = retained.groupby("subject")[column].mean().to_numpy(float)
                mean, low, high = bootstrap_mean(
                    values,
                    reps=reps,
                    rng=np.random.default_rng(
                        seed
                        + 2000000
                        + group_index * 10000
                        + int(omitted % 1000)
                        + endpoint_index
                    ),
                )
                rows.append(
                    {
                        **base,
                        "omitted_seed": int(omitted),
                        "endpoint": endpoint,
                        "mean_learned_minus_spherical": mean,
                        "ci95_low": low,
                        "ci95_high": high,
                        "positive_subjects": int(np.sum(values > 0.0)),
                    }
                )
    return pd.DataFrame(rows)


def seed_inference(
    units: pd.DataFrame,
    *,
    reps: int,
    seed: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    groups = [
        "dataset",
        "evaluation_scope",
        "artifact_scope",
        "training_contract",
        "model",
        "seed",
        "condition",
        "severity",
    ]
    for group_index, (key, group) in enumerate(units.groupby(groups, sort=True)):
        base = dict(zip(groups, key))
        for endpoint_index, endpoint in enumerate(ENDPOINTS):
            column = f"delta_{endpoint}"
            values = group.groupby("subject")[column].mean().to_numpy(float)
            mean, low, high = bootstrap_mean(
                values,
                reps=reps,
                rng=np.random.default_rng(
                    seed + 3000000 + group_index * 1000 + endpoint_index
                ),
            )
            rows.append(
                {
                    **base,
                    "endpoint": endpoint,
                    "n_subjects": len(values),
                    "mean_learned_minus_spherical": mean,
                    "ci95_low": low,
                    "ci95_high": high,
                    "positive_subjects": int(np.sum(values > 0.0)),
                    "negative_subjects": int(np.sum(values < 0.0)),
                    "wilcoxon_p_two_sided": signed_rank(values),
                }
            )
    result = pd.DataFrame(rows)
    result["wilcoxon_q_bh"] = np.nan
    for _, indices in result.groupby(
        [
            "dataset",
            "evaluation_scope",
            "artifact_scope",
            "training_contract",
            "seed",
            "endpoint",
        ]
    ).groups.items():
        result.loc[indices, "wilcoxon_q_bh"] = bh_adjust(
            result.loc[indices, "wilcoxon_p_two_sided"]
        )
    return result


def validate_complete_units(units: pd.DataFrame, *, zuna_seeds: tuple[int, ...] = (333,)) -> None:
    if not zuna_seeds or len(set(zuna_seeds)) != len(zuna_seeds):
        raise ValueError("ZUNA seeds must be nonempty and unique")
    all_scope = units[units["artifact_scope"].eq("all")]
    specifications = (
        {
            "name": "bci_full_local",
            "dataset": "bci",
            "evaluation_scope": "full_cohort",
            "training_contracts": {"channel_mask", "point_mask"},
            "models": set(MODELS),
            "seeds": set(SEEDS),
            "subjects": set(range(1, 10)),
            "expected_rows": 3 * 2 * 3 * 9 * 2,
        },
        {
            "name": "bci_full_zuna",
            "dataset": "bci",
            "evaluation_scope": "full_cohort",
            "training_contracts": {"released_channel_aware"},
            "models": {"zuna_1_1"},
            "seeds": set(zuna_seeds),
            "subjects": set(range(1, 10)),
            "expected_rows": len(zuna_seeds) * 9 * 2,
        },
        {
            "name": "bci_participant_heldout",
            "dataset": "bci",
            "evaluation_scope": "participant_heldout",
            "training_contracts": {"channel_mask"},
            "models": set(MODELS),
            "seeds": set(SEEDS),
            "subjects": set(range(1, 10)),
            "expected_rows": 3 * 1 * 3 * 9 * 2,
        },
        {
            "name": "physionet_independent",
            "dataset": "physionet",
            "evaluation_scope": "independent_participant_holdout",
            "training_contracts": {"channel_mask"},
            "models": set(MODELS),
            "seeds": set(SEEDS),
            "subjects": set(PHYSIONET_HELDOUT),
            "expected_rows": 3 * 1 * 3 * 30 * 2,
        },
    )
    failures: list[str] = []
    for specification in specifications:
        frame = all_scope[
            all_scope["dataset"].eq(specification["dataset"])
            & all_scope["evaluation_scope"].eq(
                specification["evaluation_scope"]
            )
            & all_scope["training_contract"].isin(
                specification["training_contracts"]
            )
            & all_scope["model"].isin(specification["models"])
        ]
        observed = {
            "rows": len(frame),
            "contracts": set(frame["training_contract"].unique()),
            "models": set(frame["model"].unique()),
            "seeds": set(frame["seed"].astype(int).unique()),
            "subjects": set(frame["subject"].astype(int).unique()),
            "severities": set(frame["severity"].unique()),
        }
        expected = {
            "rows": specification["expected_rows"],
            "contracts": specification["training_contracts"],
            "models": specification["models"],
            "seeds": specification["seeds"],
            "subjects": specification["subjects"],
            "severities": {"moderate", "severe"},
        }
        if observed != expected:
            failures.append(
                f"{specification['name']}: observed={observed}, expected={expected}"
            )
    if failures:
        raise RuntimeError("incomplete V4 evidence units:\n" + "\n".join(failures))


def run_stats(output_dir: Path, reps: int, seed: int, *, zuna_seeds: tuple[int, ...] = (333,)) -> None:
    stage_dir = output_dir / "statistics"
    stage_dir.mkdir(parents=True, exist_ok=True)
    metrics = collect_metrics(output_dir)
    # Coordinate sensitivity is analyzed separately, not as a main candidate.
    metrics = metrics.loc[metrics["model"].ne("zuna_1_1_isotropic_fit")].copy()
    paired = paired_spherical(metrics)
    units = participant_units(paired)
    validate_complete_units(units, zuna_seeds=zuna_seeds)
    infer = inference(units, reps=reps, seed=seed)
    per_seed = seed_inference(units, reps=reps, seed=seed)
    matched_pairs, matched = matched_training_contrasts(
        units, reps=reps, seed=seed
    )
    leave_one = seed_leave_one_out(units, reps=reps, seed=seed)
    metrics.to_csv(stage_dir / "all_trial_metrics.csv", index=False)
    paired.to_csv(stage_dir / "learned_vs_spherical_trials.csv", index=False)
    units.to_csv(stage_dir / "participant_seed_units.csv", index=False)
    infer.to_csv(stage_dir / "learned_vs_spherical_inference.csv", index=False)
    per_seed.to_csv(stage_dir / "seed_inference.csv", index=False)
    matched_pairs.to_csv(
        stage_dir / "matched_vs_point_participant_seed_pairs.csv",
        index=False,
    )
    matched.to_csv(stage_dir / "matched_vs_point_inference.csv", index=False)
    leave_one.to_csv(stage_dir / "leave_one_seed_out.csv", index=False)
    write_json(
        stage_dir / "DONE.json",
        {
            "completed_at_utc": utc_now(),
            "bootstrap_reps": reps,
            "bootstrap_seed": seed,
            "zuna_seeds": list(zuna_seeds),
            "n_metric_rows": len(metrics),
            "n_participant_seed_units": len(units),
        },
    )


def main() -> int:
    args = build_parser().parse_args()
    output_dir = Path(args.output_dir)
    artifact_manifest = Path(args.artifact_manifest)
    if args.stage == "prepare-bci":
        prepare_bci(output_dir, artifact_manifest, bool(args.overwrite))
    elif args.stage == "prepare-physionet":
        prepare_physionet(output_dir, bool(args.overwrite))
    elif args.stage == "baseline-bci":
        baseline(
            dataset="bci",
            output_dir=output_dir,
            save_arrays=bool(args.save_arrays),
            overwrite=bool(args.overwrite),
        )
    elif args.stage == "baseline-physionet":
        baseline(
            dataset="physionet",
            output_dir=output_dir,
            save_arrays=bool(args.save_arrays),
            overwrite=bool(args.overwrite),
        )
    elif args.stage in {"run-bci-full", "run-bci-loso", "run-physionet"}:
        if args.model is None or args.seed is None:
            raise ValueError("--model and --seed are required")
        if args.stage == "run-bci-full":
            dataset = "bci"
            scope = "full_cohort"
            if args.training_contract is None:
                raise ValueError("--training-contract is required")
            contract = args.training_contract
            heldout = None
        elif args.stage == "run-bci-loso":
            dataset = "bci"
            scope = "participant_heldout"
            contract = "channel_mask"
            heldout = args.heldout_subject
            if heldout is None:
                raise ValueError("--heldout-subject is required")
        else:
            dataset = "physionet"
            scope = "independent_participant_holdout"
            contract = "channel_mask"
            heldout = None
        model_run(
            dataset=dataset,
            scope=scope,
            output_dir=output_dir,
            model=args.model,
            seed=int(args.seed),
            contract=contract,
            heldout_subject=heldout,
            save_arrays=bool(args.save_arrays),
            overwrite=bool(args.overwrite),
        )
    else:
        run_stats(
            output_dir,
            reps=int(args.bootstrap_reps),
            seed=int(args.bootstrap_seed),
            zuna_seeds=tuple(int(value) for value in args.zuna_seeds.split(",")),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
