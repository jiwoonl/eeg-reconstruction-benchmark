#!/usr/bin/env python3
"""Run fully participant-held-out reconstruction-method selection for TNSRE."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from analysis_stats import (
    bh_adjust,
    bootstrap_mean,
    signed_rank,
)
from pnp.covariance_geometry import frobenius_distance, regularized_covariances
from pnp.datasets.npz import load_npz_trials
from pnp.metrics import data_consistency_error, missing_region_errors_by_trial
from pnp.restoration.external import (
    ConditionalDDPMRestorer,
    ExternalSAITSRestorer,
    TorchCFMMCFMRestorer,
)
from decode import bandpass


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BENCHMARK_DIR = ROOT / "outputs/pnp_channel_benchmark"
DEFAULT_DOWNSTREAM_DIR = ROOT / "outputs/pnp_tnsre_classifier_v1"
DEFAULT_SOURCE_DIR = ROOT / "data/source_data"
DEFAULT_OUTPUT_DIR = ROOT / "outputs/pnp_tnsre_bci_selection_v1"
PROTOCOL_SHA256 = "01cf603f9285380a2eee3c663a470caa2d845f9e0a33c21ed0f3cf0ee9e7fae5"

SUBJECTS = tuple(range(1, 10))
MODELS = ("ddpm_hdc", "mcfm_hdc", "saits")
METHOD_ORDER = (
    "spherical_spline",
    "ddpm_hdc",
    "mcfm_hdc",
    "saits",
    "zuna_1_1",
)
METHOD_ORDER_WITHOUT_ZUNA = tuple(
    method for method in METHOD_ORDER if method != "zuna_1_1"
)
SEEDS = (20260512, 20260522, 20260601)
SEVERITIES = ("moderate", "severe")
SELECTION_CRITERIA = {
    "missing_channel_mae": "mae_miss",
    "frobenius_error": "oas_frobenius_error",
    "prediction_change": "prediction_flip_rate",
}
BOOTSTRAP_SEED = 20260825


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        required=True,
        choices=("audit", "run-unit", "run-all", "statistics", "status"),
    )
    parser.add_argument("--benchmark-dir", default=str(DEFAULT_BENCHMARK_DIR))
    parser.add_argument("--downstream-dir", default=str(DEFAULT_DOWNSTREAM_DIR))
    parser.add_argument("--source-dir", default=str(DEFAULT_SOURCE_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--outer-subject", type=int, choices=SUBJECTS)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--bootstrap-reps", type=int, default=10000)
    parser.add_argument("--max-trials-per-subject", type=int)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_bundle(benchmark_dir: Path) -> dict[str, np.ndarray]:
    path = benchmark_dir / "prepared/bci/bundle.npz"
    with np.load(path, allow_pickle=False) as archive:
        return {key: np.asarray(archive[key]) for key in archive.files}


def checkpoint_dir(
    benchmark_dir: Path,
    *,
    outer_subject: int,
    model: str,
    seed: int,
) -> Path:
    return (
        benchmark_dir
        / "runs/bci/participant_heldout"
        / f"{model}_channel_mask_seed_{seed}_heldout_{outer_subject:03d}"
    )


def unit_dir(
    output_dir: Path,
    *,
    outer_subject: int,
    model: str,
    seed: int,
) -> Path:
    return output_dir / "units" / f"{model}_seed_{seed}_heldout_{outer_subject:03d}"


def select_score_positions(
    score_subjects: np.ndarray,
    max_trials_per_subject: int | None,
) -> np.ndarray:
    if max_trials_per_subject is None:
        return np.arange(score_subjects.size, dtype=int)
    selected: list[int] = []
    for subject in SUBJECTS:
        positions = np.flatnonzero(score_subjects == subject)
        selected.extend(positions[:max_trials_per_subject].tolist())
    return np.asarray(selected, dtype=int)


def expected_checkpoint_class(model: str) -> str:
    return {
        "ddpm_hdc": "ConditionalDDPMRestorer",
        "mcfm_hdc": "TorchCFMMCFMRestorer",
        "saits": "ExternalSAITSRestorer",
    }[model]


def load_checkpoint_restorer(
    path: Path,
    *,
    model: str,
    n_channels: int = 22,
    n_times: int = 1000,
) -> Any:
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=False)
    expected = expected_checkpoint_class(model)
    if payload.get("restorer_class") != expected:
        raise RuntimeError(
            f"checkpoint class mismatch for {path}: "
            f"{payload.get('restorer_class')} != {expected}"
        )
    config = dict(payload["config"])
    classes = {
        "ddpm_hdc": ConditionalDDPMRestorer,
        "mcfm_hdc": TorchCFMMCFMRestorer,
        "saits": ExternalSAITSRestorer,
    }
    restorer = classes[model](**config)
    if model == "saits":
        restorer._initialize_model(n_channels, n_times)
    else:
        restorer._initialize_model(n_channels)
    restorer.model_.load_state_dict(payload["state_dict"], strict=True)
    restorer.model_.eval()
    restorer.mean_ = np.asarray(payload["mean"])
    restorer.scale_ = np.asarray(payload["scale"])
    restorer.fit_history_ = []
    if hasattr(restorer, "restore_calls_"):
        restorer.restore_calls_ = 0
    return restorer


def load_classifiers(downstream_dir: Path) -> dict[int, Any]:
    classifiers: dict[int, Any] = {}
    for subject in SUBJECTS:
        path = downstream_dir / "classifiers" / f"subject_{subject:02d}.joblib"
        if not path.is_file():
            raise FileNotFoundError(path)
        classifiers[subject] = joblib.load(path)
    return classifiers


def audit_inputs(
    *,
    benchmark_dir: Path,
    downstream_dir: Path,
    source_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    lock_hash = PROTOCOL_SHA256
    bundle = load_bundle(benchmark_dir)
    score_subjects = bundle["score_subjects"].astype(int)
    score_indices = bundle["score_indices"].astype(int)
    if score_indices.size != 2592:
        raise RuntimeError(f"expected 2592 BCI Session-E trials, found {score_indices.size}")
    subject_counts = pd.Series(score_subjects).value_counts().sort_index().to_dict()
    if subject_counts != {subject: 288 for subject in SUBJECTS}:
        raise RuntimeError(f"unexpected Session-E participant counts: {subject_counts}")
    mask_counts: dict[str, list[int]] = {}
    for severity, expected_missing in (("moderate", 3), ("severe", 6)):
        mask = bundle[f"mask__channel_dropout_{severity}"].astype(bool)
        if not np.all(mask == mask[:, :, :1]):
            raise RuntimeError(f"{severity} masks are not complete-channel masks")
        missing = np.sum(~mask[:, :, 0], axis=1)
        if not np.all(missing == expected_missing):
            raise RuntimeError(
                f"{severity} masks do not remove {expected_missing} channels"
            )
        mask_counts[severity] = sorted(np.unique(missing).astype(int).tolist())

    checkpoint_rows: list[dict[str, Any]] = []
    for outer_subject in SUBJECTS:
        expected_training = sorted(set(SUBJECTS) - {outer_subject})
        for model in MODELS:
            for seed in SEEDS:
                run_dir = checkpoint_dir(
                    benchmark_dir,
                    outer_subject=outer_subject,
                    model=model,
                    seed=seed,
                )
                checkpoint = run_dir / "checkpoint.pt"
                provenance_path = run_dir / "provenance.json"
                if not checkpoint.is_file() or not provenance_path.is_file():
                    raise FileNotFoundError(run_dir)
                provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
                observed_hash = sha256(checkpoint)
                checks = {
                    "checkpoint_hash": observed_hash == provenance["checkpoint_sha256"],
                    "model": provenance["model"] == model,
                    "seed": int(provenance["seed"]) == seed,
                    "heldout": int(provenance["heldout_subject"]) == outer_subject,
                    "training_subjects": provenance["training_subjects"] == expected_training,
                    "contract": provenance["training_contract"] == "channel_mask",
                    "fit_trials": int(provenance["n_fit_trials"]) == 1344,
                }
                if not all(checks.values()):
                    raise RuntimeError(f"checkpoint audit failed for {run_dir}: {checks}")
                checkpoint_rows.append(
                    {
                        "outer_subject": outer_subject,
                        "model": model,
                        "seed": seed,
                        "checkpoint_sha256": observed_hash,
                        "training_subjects": ";".join(map(str, expected_training)),
                    }
                )

    clean_predictions = pd.read_csv(downstream_dir / "clean_trial_predictions.csv")
    if len(clean_predictions) != 2592 or set(clean_predictions["subject"]) != set(SUBJECTS):
        raise RuntimeError("clean classifier predictions are incomplete")
    load_classifiers(downstream_dir)
    source_files = (
        source_dir / "table_s6_absolute_endpoint_participant_units.csv",
        source_dir / "downstream_restored_participant_seed_metrics.csv",
    )
    source_hashes = {path.name: sha256(path) for path in source_files}
    checkpoint_frame = pd.DataFrame(checkpoint_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_frame.to_csv(output_dir / "checkpoint_manifest.csv", index=False)
    payload = {
        "status": "passed",
        "completed_at_utc": utc_now(),
        "analysis_lock_sha256": lock_hash,
        "n_checkpoints": len(checkpoint_rows),
        "n_score_trials": int(score_indices.size),
        "subject_counts": {str(key): int(value) for key, value in subject_counts.items()},
        "missing_channel_counts": mask_counts,
        "classifier_count": len(SUBJECTS),
        "fixed_comparator_source_sha256": source_hashes,
    }
    write_json(output_dir / "AUDIT.json", payload)
    return payload


def minimal_metric_frame(
    *,
    restored: np.ndarray,
    corrupted: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    target_oas: np.ndarray,
    trial_indices: np.ndarray,
    subjects: np.ndarray,
    outer_subject: int,
    model: str,
    seed: int,
    severity: str,
) -> pd.DataFrame:
    sample = missing_region_errors_by_trial(restored, target, mask)
    dce = data_consistency_error(restored, corrupted, mask)
    restored_oas = regularized_covariances(restored, estimator="oas")
    return pd.DataFrame(
        {
            "outer_heldout_subject": outer_subject,
            "trial_index": trial_indices,
            "subject": subjects,
            "model": model,
            "seed": seed,
            "severity": severity,
            "mae_miss": sample["mae_miss"],
            "rmse_miss": sample["rmse_miss"],
            "oas_frobenius_error": frobenius_distance(restored_oas, target_oas),
            "dce": dce,
        }
    )


def classifier_prediction_frame(
    *,
    restored: np.ndarray,
    positions: np.ndarray,
    score_indices: np.ndarray,
    score_subjects: np.ndarray,
    classifiers: dict[int, Any],
    clean_predictions: pd.DataFrame,
    sampling_rate: float,
    outer_subject: int,
    model: str,
    seed: int,
    severity: str,
) -> pd.DataFrame:
    clean_lookup = clean_predictions.set_index("score_position")
    rows: list[pd.DataFrame] = []
    for subject in SUBJECTS:
        local = np.flatnonzero(score_subjects[positions] == subject)
        if local.size == 0:
            continue
        subject_positions = positions[local]
        clean = clean_lookup.loc[subject_positions]
        if not np.array_equal(clean["trial_index"].to_numpy(int), score_indices[subject_positions]):
            raise RuntimeError(f"clean prediction alignment failed for participant {subject}")
        filtered = bandpass(restored[local], sampling_rate)
        predictions = classifiers[subject].predict(filtered).astype(int)
        truth = clean["true_label"].to_numpy(int)
        clean_label = clean["clean_prediction"].to_numpy(int)
        rows.append(
            pd.DataFrame(
                {
                    "outer_heldout_subject": outer_subject,
                    "trial_index": score_indices[subject_positions],
                    "subject": subject,
                    "model": model,
                    "seed": seed,
                    "severity": severity,
                    "true_label": truth,
                    "clean_prediction": clean_label,
                    "restored_prediction": predictions,
                    "restored_correct": predictions == truth,
                    "prediction_flip": predictions != clean_label,
                    "clean_correct_to_wrong": (clean_label == truth)
                    & (predictions != truth),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def run_unit(
    *,
    benchmark_dir: Path,
    downstream_dir: Path,
    output_dir: Path,
    outer_subject: int,
    model: str,
    seed: int,
    max_trials_per_subject: int | None,
    overwrite: bool,
) -> dict[str, Any]:
    lock_hash = PROTOCOL_SHA256
    destination = unit_dir(
        output_dir,
        outer_subject=outer_subject,
        model=model,
        seed=seed,
    )
    done_path = destination / "DONE.json"
    if done_path.is_file() and not overwrite:
        return json.loads(done_path.read_text(encoding="utf-8"))
    destination.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    batch = load_npz_trials(ROOT / "data/processed/bci_iv_2a/trials.npz")
    bundle = load_bundle(benchmark_dir)
    score_indices = bundle["score_indices"].astype(int)
    score_subjects = bundle["score_subjects"].astype(int)
    positions = select_score_positions(score_subjects, max_trials_per_subject)
    target = batch.signals[score_indices[positions]]
    classifiers = load_classifiers(downstream_dir)
    clean_predictions = pd.read_csv(downstream_dir / "clean_trial_predictions.csv")
    run_dir = checkpoint_dir(
        benchmark_dir,
        outer_subject=outer_subject,
        model=model,
        seed=seed,
    )
    provenance = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))
    checkpoint_path = run_dir / "checkpoint.pt"
    checkpoint_hash = sha256(checkpoint_path)
    if checkpoint_hash != provenance["checkpoint_sha256"]:
        raise RuntimeError(f"checkpoint hash mismatch: {checkpoint_path}")
    restorer = load_checkpoint_restorer(checkpoint_path, model=model)
    metric_frames: list[pd.DataFrame] = []
    prediction_frames: list[pd.DataFrame] = []
    severity_seconds: dict[str, float] = {}
    for severity_index, severity in enumerate(SEVERITIES):
        severity_started = perf_counter()
        condition = f"channel_dropout_{severity}"
        mask = bundle[f"mask__{condition}"][positions].astype(bool)
        corrupted = np.where(mask, target, 0.0)
        if model == "mcfm_hdc":
            inference_seed = seed + 5000 + severity_index
            random.seed(inference_seed)
            np.random.seed(inference_seed)
            import torch

            torch.manual_seed(inference_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(inference_seed)
        restored = restorer.restore(corrupted, mask)
        metrics = minimal_metric_frame(
            restored=restored,
            corrupted=corrupted,
            target=target,
            mask=mask,
            target_oas=bundle["target_oas"][positions],
            trial_indices=score_indices[positions],
            subjects=score_subjects[positions],
            outer_subject=outer_subject,
            model=model,
            seed=seed,
            severity=severity,
        )
        if not np.isfinite(metrics[["mae_miss", "oas_frobenius_error", "dce"]]).all().all():
            raise FloatingPointError(f"non-finite metric in {destination} {severity}")
        if float(metrics["dce"].max()) != 0.0:
            raise RuntimeError(f"observed samples changed in {destination} {severity}")
        predictions = classifier_prediction_frame(
            restored=restored,
            positions=positions,
            score_indices=score_indices,
            score_subjects=score_subjects,
            classifiers=classifiers,
            clean_predictions=clean_predictions,
            sampling_rate=batch.sampling_rate,
            outer_subject=outer_subject,
            model=model,
            seed=seed,
            severity=severity,
        )
        metric_frames.append(metrics)
        prediction_frames.append(predictions)
        severity_seconds[severity] = perf_counter() - severity_started
        del restored, corrupted, mask, metrics, predictions
        gc.collect()

    metric_frame = pd.concat(metric_frames, ignore_index=True)
    prediction_frame = pd.concat(prediction_frames, ignore_index=True)
    metric_frame.to_csv(destination / "trial_metrics.csv.gz", index=False)
    prediction_frame.to_csv(destination / "trial_predictions.csv.gz", index=False)
    payload = {
        "status": "complete",
        "completed_at_utc": utc_now(),
        "analysis_lock_sha256": lock_hash,
        "outer_heldout_subject": outer_subject,
        "training_subjects": sorted(set(SUBJECTS) - {outer_subject}),
        "model": model,
        "seed": seed,
        "checkpoint_sha256": checkpoint_hash,
        "n_trials_per_severity": int(len(positions)),
        "n_metric_rows": int(len(metric_frame)),
        "n_prediction_rows": int(len(prediction_frame)),
        "max_dce": float(metric_frame["dce"].max()),
        "severity_seconds": severity_seconds,
        "elapsed_seconds": perf_counter() - started,
        "smoke_limited": max_trials_per_subject is not None,
    }
    write_json(done_path, payload)
    del restorer
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
    return payload


def progress_payload(output_dir: Path) -> dict[str, Any]:
    completed: list[dict[str, Any]] = []
    for done_path in sorted((output_dir / "units").glob("*/DONE.json")):
        payload = json.loads(done_path.read_text(encoding="utf-8"))
        if not payload.get("smoke_limited", False):
            completed.append(payload)
    expected = len(SUBJECTS) * len(MODELS) * len(SEEDS)
    by_model = {
        model: sum(row["model"] == model for row in completed) for model in MODELS
    }
    elapsed = [float(row["elapsed_seconds"]) for row in completed]
    return {
        "status": "complete" if len(completed) == expected else "running",
        "updated_at_utc": utc_now(),
        "completed_units": len(completed),
        "expected_units": expected,
        "remaining_units": expected - len(completed),
        "completed_by_model": by_model,
        "median_unit_seconds": float(np.median(elapsed)) if elapsed else None,
    }


def run_all(
    *,
    benchmark_dir: Path,
    downstream_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    audit_path = output_dir / "AUDIT.json"
    if not audit_path.is_file():
        raise RuntimeError("run --stage audit before the full queue")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("analysis_lock_sha256") != PROTOCOL_SHA256:
        raise RuntimeError("audit and current analysis lock do not match")
    for model in MODELS:
        for outer_subject in SUBJECTS:
            for seed in SEEDS:
                payload = run_unit(
                    benchmark_dir=benchmark_dir,
                    downstream_dir=downstream_dir,
                    output_dir=output_dir,
                    outer_subject=outer_subject,
                    model=model,
                    seed=seed,
                    max_trials_per_subject=None,
                    overwrite=False,
                )
                progress = progress_payload(output_dir)
                progress["last_unit"] = {
                    key: payload[key]
                    for key in ("model", "seed", "outer_heldout_subject", "elapsed_seconds")
                }
                write_json(output_dir / "PROGRESS.json", progress)
                print(json.dumps(progress, sort_keys=True), flush=True)
    return progress_payload(output_dir)


def read_completed_units(output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics: list[pd.DataFrame] = []
    predictions: list[pd.DataFrame] = []
    for done_path in sorted((output_dir / "units").glob("*/DONE.json")):
        payload = json.loads(done_path.read_text(encoding="utf-8"))
        if payload.get("smoke_limited", False):
            continue
        metrics.append(pd.read_csv(done_path.parent / "trial_metrics.csv.gz"))
        predictions.append(pd.read_csv(done_path.parent / "trial_predictions.csv.gz"))
    if len(metrics) != 81 or len(predictions) != 81:
        raise RuntimeError(
            f"statistics require 81 complete units, found {len(metrics)}/{len(predictions)}"
        )
    return pd.concat(metrics, ignore_index=True), pd.concat(predictions, ignore_index=True)


def participant_units(
    metrics: pd.DataFrame,
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    group = ["outer_heldout_subject", "model", "seed", "subject", "severity"]
    metric_units = metrics.groupby(group, as_index=False, observed=True)[
        ["mae_miss", "rmse_miss", "oas_frobenius_error", "dce"]
    ].mean()
    rows: list[dict[str, Any]] = []
    for key, frame in predictions.groupby(group, sort=True, observed=True):
        truth = frame["true_label"].to_numpy(int)
        restored = frame["restored_prediction"].to_numpy(int)
        rows.append(
            {
                **dict(zip(group, key, strict=True)),
                "balanced_accuracy": balanced_accuracy_score(truth, restored),
                "prediction_flip_rate": float(frame["prediction_flip"].mean()),
                "clean_correct_to_wrong_rate": float(
                    frame["clean_correct_to_wrong"].mean()
                ),
                "clean_wrong_to_correct_rate": float(
                    (
                        frame["clean_prediction"].ne(frame["true_label"])
                        & frame["restored_prediction"].eq(frame["true_label"])
                    ).mean()
                ),
            }
        )
    classifier_units = pd.DataFrame(rows)
    return metric_units.merge(
        classifier_units,
        on=group,
        validate="one_to_one",
    )


def fixed_comparator_units(source_dir: Path) -> pd.DataFrame:
    reconstruction = pd.read_csv(
        source_dir / "table_s6_absolute_endpoint_participant_units.csv"
    )
    reconstruction = reconstruction.loc[
        reconstruction["dataset"].eq("bci")
        & reconstruction["evaluation_scope"].eq("full_cohort")
        & reconstruction["model"].isin(("spherical_spline", "zuna_1_1"))
    ][
        ["model", "subject", "severity", "mae_miss", "rmse_miss", "oas_frobenius_error"]
    ]
    classifier = pd.read_csv(
        source_dir / "downstream_restored_participant_seed_metrics.csv"
    )
    classifier = classifier.loc[
        classifier["model"].isin(("spherical_spline", "zuna_1_1"))
    ].groupby(["model", "subject", "severity"], as_index=False, observed=True)[
        ["balanced_accuracy", "prediction_flip_rate", "clean_correct_to_wrong_rate"]
    ].mean()
    trial_predictions = pd.read_csv(
        source_dir / "downstream_restored_trial_predictions.csv"
    )
    trial_predictions = trial_predictions.loc[
        trial_predictions["model"].isin(("spherical_spline", "zuna_1_1"))
    ].copy()
    trial_predictions["clean_wrong_to_correct"] = (
        trial_predictions["clean_prediction"].ne(trial_predictions["true_label"])
        & trial_predictions["restored_prediction"].eq(
            trial_predictions["true_label"]
        )
    )
    wrong_to_correct = trial_predictions.groupby(
        ["model", "subject", "severity"], as_index=False, observed=True
    )["clean_wrong_to_correct"].mean().rename(
        columns={"clean_wrong_to_correct": "clean_wrong_to_correct_rate"}
    )
    classifier = classifier.merge(
        wrong_to_correct,
        on=["model", "subject", "severity"],
        validate="one_to_one",
    )
    fixed = reconstruction.merge(
        classifier,
        on=["model", "subject", "severity"],
        validate="one_to_one",
    )
    if len(fixed) != 36:
        raise RuntimeError(f"expected 36 fixed-comparator rows, found {len(fixed)}")
    fixed["dce"] = 0.0
    return fixed


def _select_method(method_means: pd.Series) -> tuple[str, bool]:
    order = {method: index for index, method in enumerate(METHOD_ORDER)}
    ranked = sorted(
        ((float(value), order[str(method)], str(method)) for method, value in method_means.items())
    )
    selected = ranked[0][2]
    tied = len(ranked) > 1 and np.isclose(ranked[0][0], ranked[1][0], rtol=0.0, atol=1e-12)
    return selected, tied


def selection_analysis(
    local_units: pd.DataFrame,
    fixed_units: pd.DataFrame,
    *,
    candidate_methods: tuple[str, ...] = METHOD_ORDER,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    local = local_units.groupby(
        ["outer_heldout_subject", "model", "subject", "severity"],
        as_index=False,
        observed=True,
    )[
        [
            "mae_miss",
            "rmse_miss",
            "oas_frobenius_error",
            "dce",
            "balanced_accuracy",
            "prediction_flip_rate",
            "clean_correct_to_wrong_rate",
            "clean_wrong_to_correct_rate",
        ]
    ].mean()
    rows: list[dict[str, Any]] = []
    for outer_subject in SUBJECTS:
        fold = local.loc[local["outer_heldout_subject"].eq(outer_subject)].copy()
        fixed = fixed_units.copy()
        fixed["outer_heldout_subject"] = outer_subject
        fold = pd.concat([fold, fixed], ignore_index=True, sort=False)
        fold = fold.loc[fold["model"].isin(candidate_methods)]
        expected_rows = len(candidate_methods) * len(SUBJECTS) * len(SEVERITIES)
        if len(fold) != expected_rows or set(fold["model"]) != set(candidate_methods):
            raise RuntimeError(
                f"outer fold {outer_subject} has incomplete method coverage: {len(fold)}"
            )
        for severity in SEVERITIES:
            severity_frame = fold.loc[fold["severity"].eq(severity)]
            selection_frame = severity_frame.loc[
                ~severity_frame["subject"].eq(outer_subject)
            ]
            heldout = severity_frame.loc[
                severity_frame["subject"].eq(outer_subject)
            ].set_index("model")
            for criterion, column in SELECTION_CRITERIA.items():
                means = selection_frame.groupby("model", observed=True)[column].mean()
                selected, tied = _select_method(means)
                value = heldout.loc[selected]
                rows.append(
                    {
                        "outer_heldout_subject": outer_subject,
                        "severity": severity,
                        "selection_criterion": criterion,
                        "selected_model": selected,
                        "selection_mean": float(means.loc[selected]),
                        "selection_tie": tied,
                        "n_selection_subjects": 8,
                        "heldout_mae_miss": float(value["mae_miss"]),
                        "heldout_oas_frobenius_error": float(
                            value["oas_frobenius_error"]
                        ),
                        "heldout_prediction_flip_rate": float(
                            value["prediction_flip_rate"]
                        ),
                        "heldout_balanced_accuracy": float(value["balanced_accuracy"]),
                        "heldout_clean_correct_to_wrong_rate": float(
                            value["clean_correct_to_wrong_rate"]
                        ),
                        "heldout_clean_wrong_to_correct_rate": float(
                            value["clean_wrong_to_correct_rate"]
                        ),
                    }
                )
    selections = pd.DataFrame(rows)
    reference = selections.loc[
        selections["selection_criterion"].eq("prediction_change")
    ][
        [
            "outer_heldout_subject",
            "severity",
            "selected_model",
            "heldout_prediction_flip_rate",
            "heldout_balanced_accuracy",
            "heldout_clean_correct_to_wrong_rate",
            "heldout_clean_wrong_to_correct_rate",
        ]
    ].rename(
        columns={
            "selected_model": "reference_selected_model",
            "heldout_prediction_flip_rate": "reference_prediction_flip_rate",
            "heldout_balanced_accuracy": "reference_balanced_accuracy",
            "heldout_clean_correct_to_wrong_rate": "reference_clean_correct_to_wrong_rate",
            "heldout_clean_wrong_to_correct_rate": "reference_clean_wrong_to_correct_rate",
        }
    )
    comparisons = selections.loc[
        selections["selection_criterion"].isin(
            ("missing_channel_mae", "frobenius_error")
        )
    ].merge(
        reference,
        on=["outer_heldout_subject", "severity"],
        validate="many_to_one",
    )
    comparisons["excess_prediction_change_rate"] = (
        comparisons["heldout_prediction_flip_rate"]
        - comparisons["reference_prediction_flip_rate"]
    )
    comparisons["balanced_accuracy_loss"] = (
        comparisons["reference_balanced_accuracy"]
        - comparisons["heldout_balanced_accuracy"]
    )
    comparisons["excess_clean_correct_to_wrong_rate"] = (
        comparisons["heldout_clean_correct_to_wrong_rate"]
        - comparisons["reference_clean_correct_to_wrong_rate"]
    )
    comparisons["difference_clean_wrong_to_correct_rate"] = (
        comparisons["heldout_clean_wrong_to_correct_rate"]
        - comparisons["reference_clean_wrong_to_correct_rate"]
    )
    return selections, comparisons


def inference_table(comparisons: pd.DataFrame, *, reps: int) -> pd.DataFrame:
    outcomes = (
        "excess_prediction_change_rate",
        "balanced_accuracy_loss",
        "excess_clean_correct_to_wrong_rate",
        "difference_clean_wrong_to_correct_rate",
    )
    rows: list[dict[str, Any]] = []
    for outcome_index, outcome in enumerate(outcomes):
        family_rows: list[int] = []
        family_p: list[float] = []
        for criterion in ("missing_channel_mae", "frobenius_error"):
            for severity in SEVERITIES:
                frame = comparisons.loc[
                    comparisons["selection_criterion"].eq(criterion)
                    & comparisons["severity"].eq(severity)
                ].sort_values("outer_heldout_subject")
                values = frame[outcome].to_numpy(float)
                count_values = np.round(values, decimals=12)
                mean, low, high = bootstrap_mean(
                    values,
                    reps=reps,
                    rng=np.random.default_rng(
                        BOOTSTRAP_SEED + outcome_index * 100 + len(rows)
                    ),
                )
                p_value = signed_rank(values)
                family_rows.append(len(rows))
                family_p.append(p_value)
                rows.append(
                    {
                        "outcome": outcome,
                        "selection_criterion": criterion,
                        "reference_criterion": "prediction_change",
                        "severity": severity,
                        "n_outer_participants": len(values),
                        "mean_difference": mean,
                        "ci95_low": low,
                        "ci95_high": high,
                        "positive_participants": int(np.sum(count_values > 0)),
                        "negative_participants": int(np.sum(count_values < 0)),
                        "zero_participants": int(np.sum(count_values == 0)),
                        "wilcoxon_p_two_sided": p_value,
                    }
                )
        adjusted = bh_adjust(family_p)
        for row_index, q_value in zip(family_rows, adjusted, strict=True):
            rows[row_index]["wilcoxon_q_bh"] = float(q_value)
    return pd.DataFrame(rows)


def decision(inference: pd.DataFrame) -> dict[str, Any]:
    primary = inference.loc[
        inference["outcome"].eq("excess_prediction_change_rate")
        & inference["selection_criterion"].eq("missing_channel_mae")
    ].set_index("severity")
    moderate = primary.loc["moderate"]
    severe = primary.loc["severe"]
    severe_confirmed = bool(
        severe["mean_difference"] > 0
        and (
            severe["ci95_low"] > 0
            or severe["wilcoxon_q_bh"] < 0.05
        )
    )
    moderate_positive = bool(moderate["mean_difference"] > 0)
    moderate_confirmed = bool(
        moderate_positive
        and (
            moderate["ci95_low"] > 0
            or moderate["wilcoxon_q_bh"] < 0.05
        )
    )
    if severe_confirmed and moderate_confirmed:
        result = "strong_support"
        action = "retain_headline"
    elif severe_confirmed and moderate_positive:
        result = "acceptable_support"
        action = "qualify_moderate"
    else:
        result = "stop_and_narrow"
        action = "demote_headline"
    return {
        "status": result,
        "action": action,
        "severe_confirmed": severe_confirmed,
        "moderate_positive": moderate_positive,
        "moderate_confirmed": moderate_confirmed,
        "primary_rows": primary.reset_index().to_dict(orient="records"),
    }


def write_report(
    path: Path,
    *,
    selections: pd.DataFrame,
    inference: pd.DataFrame,
    decision_payload: dict[str, Any],
) -> None:
    counts = (
        selections.groupby(["severity", "selection_criterion", "selected_model"])
        .size()
        .rename("outer_folds")
        .reset_index()
    )
    primary = inference.loc[
        inference["outcome"].eq("excess_prediction_change_rate")
    ]
    lines = [
        "# Fully Participant-Held-Out Method Selection",
        "",
        f"Decision: `{decision_payload['status']}`",
        "",
        "## Selected methods",
        "",
        counts.to_markdown(index=False),
        "",
        "## Excess prediction-change inference",
        "",
        primary.to_markdown(index=False),
        "",
        "## Interpretation",
        "",
        f"Action: `{decision_payload['action']}`.",
        "",
        "Positive differences indicate worse performance than direct selection "
        "by prediction-change rate.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_statistics(
    *,
    output_dir: Path,
    source_dir: Path,
    reps: int,
) -> dict[str, Any]:
    metrics, predictions = read_completed_units(output_dir)
    local_units = participant_units(metrics, predictions)
    fixed_units = fixed_comparator_units(source_dir)
    selections, comparisons = selection_analysis(local_units, fixed_units)
    inference = inference_table(comparisons, reps=reps)
    candidate_selections, candidate_comparisons = selection_analysis(
        local_units,
        fixed_units,
        candidate_methods=METHOD_ORDER_WITHOUT_ZUNA,
    )
    candidate_inference = inference_table(candidate_comparisons, reps=reps)
    decision_payload = decision(inference)
    statistics_dir = output_dir / "statistics"
    statistics_dir.mkdir(parents=True, exist_ok=True)
    local_units.to_csv(statistics_dir / "participant_seed_units.csv", index=False)
    fixed_units.to_csv(statistics_dir / "fixed_comparator_units.csv", index=False)
    selections.to_csv(statistics_dir / "selection_units.csv", index=False)
    comparisons.to_csv(statistics_dir / "selection_comparisons.csv", index=False)
    inference.to_csv(statistics_dir / "selection_inference.csv", index=False)
    counts = (
        selections.groupby(["severity", "selection_criterion", "selected_model"])
        .size()
        .rename("outer_folds")
        .reset_index()
    )
    counts.to_csv(statistics_dir / "selection_counts.csv", index=False)
    candidate_selections.to_csv(
        statistics_dir / "candidate_selection_units.csv", index=False
    )
    candidate_comparisons.to_csv(
        statistics_dir / "candidate_selection_comparisons.csv", index=False
    )
    candidate_inference.to_csv(
        statistics_dir / "candidate_selection_inference.csv", index=False
    )
    candidate_counts = (
        candidate_selections.groupby(
            ["severity", "selection_criterion", "selected_model"]
        )
        .size()
        .rename("outer_folds")
        .reset_index()
    )
    candidate_counts.to_csv(
        statistics_dir / "candidate_selection_counts.csv", index=False
    )
    write_json(statistics_dir / "DECISION.json", decision_payload)
    write_report(
        statistics_dir / "REPORT.md",
        selections=selections,
        inference=inference,
        decision_payload=decision_payload,
    )
    payload = {
        "status": "complete",
        "completed_at_utc": utc_now(),
        "analysis_lock_sha256": PROTOCOL_SHA256,
        "bootstrap_reps": reps,
        "n_outer_participants": len(SUBJECTS),
        "candidate_sensitivity": "zuna_1_1_excluded",
        "decision": decision_payload,
    }
    write_json(output_dir / "DONE.json", payload)
    return payload


def main() -> int:
    args = build_parser().parse_args()
    benchmark_dir = Path(args.benchmark_dir).resolve()
    downstream_dir = Path(args.downstream_dir).resolve()
    source_dir = Path(args.source_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    if args.stage == "audit":
        result = audit_inputs(
            benchmark_dir=benchmark_dir,
            downstream_dir=downstream_dir,
            source_dir=source_dir,
            output_dir=output_dir,
        )
    elif args.stage == "run-unit":
        if args.outer_subject is None or args.model is None or args.seed is None:
            raise SystemExit("run-unit requires --outer-subject, --model and --seed")
        result = run_unit(
            benchmark_dir=benchmark_dir,
            downstream_dir=downstream_dir,
            output_dir=output_dir,
            outer_subject=args.outer_subject,
            model=args.model,
            seed=args.seed,
            max_trials_per_subject=args.max_trials_per_subject,
            overwrite=args.overwrite,
        )
    elif args.stage == "run-all":
        if args.max_trials_per_subject is not None:
            raise SystemExit("run-all does not accept --max-trials-per-subject")
        result = run_all(
            benchmark_dir=benchmark_dir,
            downstream_dir=downstream_dir,
            output_dir=output_dir,
        )
    elif args.stage == "statistics":
        result = run_statistics(
            output_dir=output_dir,
            source_dir=source_dir,
            reps=args.bootstrap_reps,
        )
    else:
        result = progress_payload(output_dir)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
