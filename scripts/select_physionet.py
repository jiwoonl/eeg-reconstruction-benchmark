#!/usr/bin/env python3
"""Run the fixed PhysioNet downstream method-selection replication."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from analysis_stats import (
    bootstrap_mean,
)
from pnp.datasets.npz import load_npz_trials
from pnp.metrics import data_consistency_error
from select_bci import (
    METHOD_ORDER,
    METHOD_ORDER_WITHOUT_ZUNA,
    SEEDS,
    SELECTION_CRITERIA,
    SEVERITIES,
    inference_table,
    load_checkpoint_restorer,
    sha256,
)
from decode import bandpass, make_classifier


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BENCHMARK_DIR = ROOT / "outputs/pnp_channel_benchmark"
DEFAULT_OUTPUT_DIR = ROOT / "outputs/pnp_tnsre_physionet_selection_v1"
PROTOCOL_SHA256 = "d9505b1bef0b01eec4e98cfd228b99bc50f7118fe0eeff3603bbc2e7eeae73ad"
MODELS = ("ddpm_hdc", "mcfm_hdc", "saits")
BOOTSTRAP_SEED = 20260826


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("audit", "clean", "run-unit", "run-all", "statistics", "status"),
        required=True,
    )
    parser.add_argument("--benchmark-dir", default=str(DEFAULT_BENCHMARK_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--bootstrap-reps", type=int, default=10_000)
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


def load_bundle(benchmark_dir: Path) -> dict[str, np.ndarray]:
    path = benchmark_dir / "prepared/physionet/bundle.npz"
    with np.load(path, allow_pickle=False) as archive:
        return {key: np.asarray(archive[key]) for key in archive.files}


def checkpoint_dir(benchmark_dir: Path, *, model: str, seed: int) -> Path:
    return (
        benchmark_dir
        / "runs/physionet/independent_participant_holdout"
        / f"{model}_channel_mask_seed_{seed}"
    )


def unit_dir(output_dir: Path, *, model: str, seed: int) -> Path:
    return output_dir / "units" / f"{model}_seed_{seed}"


def score_positions_for_run(
    metadata: pd.DataFrame,
    score_indices: np.ndarray,
    *,
    run: int,
) -> np.ndarray:
    runs = metadata.loc[score_indices, "run"].to_numpy(int)
    return np.flatnonzero(runs == run)


def audit_inputs(benchmark_dir: Path, output_dir: Path) -> dict[str, Any]:
    lock_hash = PROTOCOL_SHA256
    bundle = load_bundle(benchmark_dir)
    metadata = pd.read_csv(ROOT / "data/processed/physionet_eegmmi/trials.csv")
    score_indices = bundle["score_indices"].astype(int)
    subjects = tuple(sorted(np.unique(bundle["score_subjects"]).astype(int)))
    if len(subjects) != 30:
        raise RuntimeError(f"expected 30 held-out participants, found {len(subjects)}")
    score_metadata = metadata.loc[score_indices]
    if set(score_metadata["run"].astype(int)) != {4, 8, 12}:
        raise RuntimeError("PhysioNet score trials are not limited to runs 4, 8, and 12")
    if not np.array_equal(
        score_metadata["subject"].to_numpy(int),
        bundle["score_subjects"].astype(int),
    ):
        raise RuntimeError("score metadata and prepared subject order differ")
    checkpoint_rows: list[dict[str, Any]] = []
    for model in MODELS:
        for seed in SEEDS:
            run_dir = checkpoint_dir(benchmark_dir, model=model, seed=seed)
            checkpoint = run_dir / "checkpoint.pt"
            provenance_path = run_dir / "provenance.json"
            if not checkpoint.is_file() or not provenance_path.is_file():
                raise FileNotFoundError(run_dir)
            provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
            observed_hash = sha256(checkpoint)
            checks = {
                "model": provenance.get("model") == model,
                "seed": int(provenance.get("seed", -1)) == seed,
                "contract": provenance.get("training_contract") == "channel_mask",
                "fit_trials": int(provenance.get("n_fit_trials", -1)) == 1512,
                "hash": provenance.get("checkpoint_sha256") == observed_hash,
                "heldout_absent": not set(subjects).intersection(
                    set(map(int, provenance.get("training_subjects", [])))
                ),
            }
            if not all(checks.values()):
                raise RuntimeError(f"checkpoint audit failed for {run_dir}: {checks}")
            checkpoint_rows.append(
                {
                    "model": model,
                    "seed": seed,
                    "checkpoint_sha256": observed_hash,
                    "n_training_subjects": len(provenance["training_subjects"]),
                }
            )
    fixed_paths = {
        "spherical": benchmark_dir
        / "runs/physionet/baseline_spherical_spline/restored_arrays.npz",
        "zuna": benchmark_dir
        / "runs/physionet/independent_participant_holdout/"
        "zuna_1_1_released_channel_aware_seed_333/restored_arrays.npz",
    }
    for path in fixed_paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(checkpoint_rows).to_csv(
        output_dir / "checkpoint_manifest.csv", index=False
    )
    payload = {
        "status": "passed",
        "completed_at_utc": utc_now(),
        "analysis_lock_sha256": lock_hash,
        "n_heldout_participants": len(subjects),
        "n_score_trials": len(score_indices),
        "n_run12_trials": int(np.sum(score_metadata["run"].to_numpy(int) == 12)),
        "n_checkpoints": len(checkpoint_rows),
        "fixed_array_sha256": {
            name: sha256(path) for name, path in fixed_paths.items()
        },
    }
    write_json(output_dir / "AUDIT.json", payload)
    return payload


def fit_clean_classifiers(
    benchmark_dir: Path,
    output_dir: Path,
    *,
    reps: int,
    overwrite: bool,
) -> dict[str, Any]:
    done_path = output_dir / "CLEAN_GATE.json"
    if done_path.is_file() and not overwrite:
        return json.loads(done_path.read_text(encoding="utf-8"))
    if not (output_dir / "AUDIT.json").is_file():
        raise RuntimeError("run --stage audit before clean classifier validation")
    batch = load_npz_trials(ROOT / "data/processed/physionet_eegmmi/trials.npz")
    metadata = pd.read_csv(ROOT / "data/processed/physionet_eegmmi/trials.csv")
    bundle = load_bundle(benchmark_dir)
    score_indices = bundle["score_indices"].astype(int)
    score_subjects = bundle["score_subjects"].astype(int)
    score_position = {int(index): i for i, index in enumerate(score_indices)}
    subjects = tuple(sorted(np.unique(score_subjects).astype(int)))
    classifier_dir = output_dir / "classifiers"
    classifier_dir.mkdir(parents=True, exist_ok=True)
    prediction_rows: list[dict[str, Any]] = []
    participant_rows: list[dict[str, Any]] = []
    for subject in subjects:
        train_indices = metadata.index[
            metadata["subject"].eq(subject) & metadata["run"].isin([4, 8])
        ].to_numpy(int)
        test_indices = metadata.index[
            metadata["subject"].eq(subject) & metadata["run"].eq(12)
        ].to_numpy(int)
        if not train_indices.size or not test_indices.size:
            raise RuntimeError(f"missing classifier trials for participant {subject}")
        if any(int(index) not in score_position for index in test_indices):
            raise RuntimeError(f"run-12 trial outside held-out score set: {subject}")
        classifier = make_classifier()
        classifier.fit(
            bandpass(batch.signals[train_indices], batch.sampling_rate),
            batch.labels[train_indices],
        )
        filtered = bandpass(batch.signals[test_indices], batch.sampling_rate)
        predictions = classifier.predict(filtered).astype(int)
        truth = batch.labels[test_indices].astype(int)
        participant_rows.append(
            {
                "subject": subject,
                "n_train": len(train_indices),
                "n_test": len(test_indices),
                "balanced_accuracy": balanced_accuracy_score(truth, predictions),
                "accuracy": float(np.mean(predictions == truth)),
            }
        )
        for trial_index, true_label, prediction in zip(
            test_indices, truth, predictions, strict=True
        ):
            prediction_rows.append(
                {
                    "trial_index": int(trial_index),
                    "score_position": score_position[int(trial_index)],
                    "subject": subject,
                    "true_label": int(true_label),
                    "clean_prediction": int(prediction),
                    "clean_correct": bool(prediction == true_label),
                }
            )
        joblib.dump(classifier, classifier_dir / f"subject_{subject:03d}.joblib")
    participants = pd.DataFrame(participant_rows)
    predictions = pd.DataFrame(prediction_rows).sort_values("score_position")
    participants.to_csv(output_dir / "clean_participant_performance.csv", index=False)
    predictions.to_csv(output_dir / "clean_trial_predictions.csv", index=False)
    values = participants["balanced_accuracy"].to_numpy(float)
    mean, low, high = bootstrap_mean(
        values,
        reps=reps,
        rng=np.random.default_rng(BOOTSTRAP_SEED),
    )
    payload = {
        "status": "passed" if low > 0.5 else "failed",
        "completed_at_utc": utc_now(),
        "analysis_lock_sha256": PROTOCOL_SHA256,
        "n_participants": len(values),
        "mean_balanced_accuracy": mean,
        "ci95_low": low,
        "ci95_high": high,
        "chance": 0.5,
        "positive_participants_above_chance": int(np.sum(values > 0.5)),
        "bootstrap_reps": reps,
    }
    write_json(done_path, payload)
    return payload


def load_classifiers(output_dir: Path, subjects: tuple[int, ...]) -> dict[int, Any]:
    return {
        subject: joblib.load(
            output_dir / "classifiers" / f"subject_{subject:03d}.joblib"
        )
        for subject in subjects
    }


def prediction_frame(
    *,
    restored: np.ndarray,
    positions: np.ndarray,
    score_indices: np.ndarray,
    score_subjects: np.ndarray,
    classifiers: dict[int, Any],
    clean_predictions: pd.DataFrame,
    sampling_rate: float,
    model: str,
    seed: int,
    severity: str,
) -> pd.DataFrame:
    clean_lookup = clean_predictions.set_index("score_position")
    rows: list[pd.DataFrame] = []
    for subject in sorted(classifiers):
        local = np.flatnonzero(score_subjects[positions] == subject)
        if not local.size:
            continue
        subject_positions = positions[local]
        clean = clean_lookup.loc[subject_positions]
        if not np.array_equal(
            clean["trial_index"].to_numpy(int), score_indices[subject_positions]
        ):
            raise RuntimeError(f"prediction alignment failed for participant {subject}")
        filtered = bandpass(restored[local], sampling_rate)
        predictions = classifiers[subject].predict(filtered).astype(int)
        truth = clean["true_label"].to_numpy(int)
        clean_label = clean["clean_prediction"].to_numpy(int)
        rows.append(
            pd.DataFrame(
                {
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
    benchmark_dir: Path,
    output_dir: Path,
    *,
    model: str,
    seed: int,
    overwrite: bool,
) -> dict[str, Any]:
    destination = unit_dir(output_dir, model=model, seed=seed)
    done_path = destination / "DONE.json"
    if done_path.is_file() and not overwrite:
        return json.loads(done_path.read_text(encoding="utf-8"))
    clean_gate = json.loads((output_dir / "CLEAN_GATE.json").read_text())
    if clean_gate.get("status") != "passed":
        raise RuntimeError("PhysioNet clean classifier validation did not pass")
    destination.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    batch = load_npz_trials(ROOT / "data/processed/physionet_eegmmi/trials.npz")
    metadata = pd.read_csv(ROOT / "data/processed/physionet_eegmmi/trials.csv")
    bundle = load_bundle(benchmark_dir)
    score_indices = bundle["score_indices"].astype(int)
    score_subjects = bundle["score_subjects"].astype(int)
    positions = score_positions_for_run(metadata, score_indices, run=12)
    target = batch.signals[score_indices[positions]]
    subjects = tuple(sorted(np.unique(score_subjects).astype(int)))
    classifiers = load_classifiers(output_dir, subjects)
    clean_predictions = pd.read_csv(output_dir / "clean_trial_predictions.csv")
    run_dir = checkpoint_dir(benchmark_dir, model=model, seed=seed)
    checkpoint_path = run_dir / "checkpoint.pt"
    provenance = json.loads((run_dir / "provenance.json").read_text())
    checkpoint_hash = sha256(checkpoint_path)
    if checkpoint_hash != provenance["checkpoint_sha256"]:
        raise RuntimeError(f"checkpoint hash mismatch: {checkpoint_path}")
    restorer = load_checkpoint_restorer(
        checkpoint_path,
        model=model,
        n_channels=target.shape[1],
        n_times=target.shape[2],
    )
    prediction_frames: list[pd.DataFrame] = []
    max_dce = 0.0
    severity_seconds: dict[str, float] = {}
    for severity_index, severity in enumerate(SEVERITIES):
        severity_started = perf_counter()
        mask = bundle[f"mask__channel_dropout_{severity}"][positions].astype(bool)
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
        dce = data_consistency_error(restored, corrupted, mask)
        max_dce = max(max_dce, float(np.max(dce)))
        if max_dce != 0.0:
            raise RuntimeError(f"observed samples changed for {model} {severity}")
        prediction_frames.append(
            prediction_frame(
                restored=restored,
                positions=positions,
                score_indices=score_indices,
                score_subjects=score_subjects,
                classifiers=classifiers,
                clean_predictions=clean_predictions,
                sampling_rate=batch.sampling_rate,
                model=model,
                seed=seed,
                severity=severity,
            )
        )
        severity_seconds[severity] = perf_counter() - severity_started
        del restored, corrupted, mask
        gc.collect()
    predictions = pd.concat(prediction_frames, ignore_index=True)
    predictions.to_csv(destination / "trial_predictions.csv.gz", index=False)
    payload = {
        "status": "complete",
        "completed_at_utc": utc_now(),
        "analysis_lock_sha256": PROTOCOL_SHA256,
        "model": model,
        "seed": seed,
        "checkpoint_sha256": checkpoint_hash,
        "n_prediction_rows": len(predictions),
        "n_trials_per_severity": len(positions),
        "max_dce": max_dce,
        "severity_seconds": severity_seconds,
        "elapsed_seconds": perf_counter() - started,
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


def fixed_predictions(benchmark_dir: Path, output_dir: Path) -> pd.DataFrame:
    destination = output_dir / "fixed_trial_predictions.csv.gz"
    if destination.is_file():
        return pd.read_csv(destination)
    batch = load_npz_trials(ROOT / "data/processed/physionet_eegmmi/trials.npz")
    metadata = pd.read_csv(ROOT / "data/processed/physionet_eegmmi/trials.csv")
    bundle = load_bundle(benchmark_dir)
    score_indices = bundle["score_indices"].astype(int)
    score_subjects = bundle["score_subjects"].astype(int)
    positions = score_positions_for_run(metadata, score_indices, run=12)
    subjects = tuple(sorted(np.unique(score_subjects).astype(int)))
    classifiers = load_classifiers(output_dir, subjects)
    clean_predictions = pd.read_csv(output_dir / "clean_trial_predictions.csv")
    sources = (
        (
            "spherical_spline",
            0,
            benchmark_dir
            / "runs/physionet/baseline_spherical_spline/restored_arrays.npz",
        ),
        (
            "zuna_1_1",
            333,
            benchmark_dir
            / "runs/physionet/independent_participant_holdout/"
            "zuna_1_1_released_channel_aware_seed_333/restored_arrays.npz",
        ),
    )
    frames: list[pd.DataFrame] = []
    for model, seed, path in sources:
        with np.load(path, allow_pickle=False) as archive:
            for severity in SEVERITIES:
                restored = np.asarray(
                    archive[f"restored__channel_dropout_{severity}"]
                )[positions]
                frames.append(
                    prediction_frame(
                        restored=restored,
                        positions=positions,
                        score_indices=score_indices,
                        score_subjects=score_subjects,
                        classifiers=classifiers,
                        clean_predictions=clean_predictions,
                        sampling_rate=batch.sampling_rate,
                        model=model,
                        seed=seed,
                        severity=severity,
                    )
                )
    predictions = pd.concat(frames, ignore_index=True)
    predictions.to_csv(destination, index=False)
    return predictions


def progress_payload(output_dir: Path) -> dict[str, Any]:
    rows = [
        json.loads(path.read_text())
        for path in sorted((output_dir / "units").glob("*/DONE.json"))
    ]
    expected = len(MODELS) * len(SEEDS)
    elapsed = [float(row["elapsed_seconds"]) for row in rows]
    return {
        "status": "complete" if len(rows) == expected else "running",
        "updated_at_utc": utc_now(),
        "completed_units": len(rows),
        "expected_units": expected,
        "remaining_units": expected - len(rows),
        "completed_by_model": {
            model: sum(row["model"] == model for row in rows) for model in MODELS
        },
        "median_unit_seconds": float(np.median(elapsed)) if elapsed else None,
    }


def run_all(benchmark_dir: Path, output_dir: Path) -> dict[str, Any]:
    if json.loads((output_dir / "CLEAN_GATE.json").read_text()).get("status") != "passed":
        raise RuntimeError("PhysioNet clean classifier validation did not pass")
    fixed_predictions(benchmark_dir, output_dir)
    for model in MODELS:
        for seed in SEEDS:
            payload = run_unit(
                benchmark_dir,
                output_dir,
                model=model,
                seed=seed,
                overwrite=False,
            )
            progress = progress_payload(output_dir)
            progress["last_unit"] = {
                key: payload[key] for key in ("model", "seed", "elapsed_seconds")
            }
            write_json(output_dir / "PROGRESS.json", progress)
            print(json.dumps(progress, sort_keys=True), flush=True)
    return progress_payload(output_dir)


def participant_prediction_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    groups = ["model", "seed", "subject", "severity"]
    rows: list[dict[str, Any]] = []
    for key, frame in predictions.groupby(groups, sort=True):
        truth = frame["true_label"].to_numpy(int)
        restored = frame["restored_prediction"].to_numpy(int)
        rows.append(
            {
                **dict(zip(groups, key, strict=True)),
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
    return pd.DataFrame(rows)


def filter_metrics_to_run(
    metrics: pd.DataFrame,
    metadata: pd.DataFrame,
    *,
    run: int,
) -> pd.DataFrame:
    run_indices = metadata.index[metadata["run"].eq(run)]
    return metrics.loc[metrics["trial_index"].isin(run_indices)].copy()


def endpoint_units(benchmark_dir: Path) -> pd.DataFrame:
    sources: list[pd.DataFrame] = []
    baseline = benchmark_dir / "runs/physionet/baseline_spherical_spline/trial_metrics.csv"
    sources.append(pd.read_csv(baseline))
    full = benchmark_dir / "runs/physionet/independent_participant_holdout"
    for model in (*MODELS, "zuna_1_1"):
        pattern = (
            f"{model}_channel_mask_seed_*"
            if model != "zuna_1_1"
            else "zuna_1_1_released_channel_aware_seed_*"
        )
        for run_dir in sorted(full.glob(pattern)):
            sources.append(pd.read_csv(run_dir / "trial_metrics.csv"))
    metrics = pd.concat(sources, ignore_index=True)
    metadata = pd.read_csv(ROOT / "data/processed/physionet_eegmmi/trials.csv")
    metrics = filter_metrics_to_run(metrics, metadata, run=12)
    if metrics["subject"].nunique() != 30:
        raise RuntimeError("run-12 reconstruction metrics must cover 30 participants")
    return metrics.groupby(
        ["model", "seed", "subject", "severity"],
        as_index=False,
        observed=True,
    )[["mae_miss", "oas_frobenius_error"]].mean()


def selection_analysis(
    units: pd.DataFrame,
    *,
    candidate_methods: tuple[str, ...] = METHOD_ORDER,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    units = units.loc[units["model"].isin(candidate_methods)].copy()
    subjects = sorted(units["subject"].unique())
    order = {model: index for index, model in enumerate(METHOD_ORDER)}
    for outer_subject in subjects:
        for severity in SEVERITIES:
            selection = units.loc[
                ~units["subject"].eq(outer_subject)
                & units["severity"].eq(severity)
            ]
            heldout = units.loc[
                units["subject"].eq(outer_subject)
                & units["severity"].eq(severity)
            ].set_index("model")
            for criterion, column in SELECTION_CRITERIA.items():
                means = selection.groupby("model", observed=True)[column].mean()
                minimum = float(means.min())
                tied = sorted(
                    means.index[np.isclose(means.to_numpy(float), minimum)],
                    key=order.__getitem__,
                )
                selected = tied[0]
                value = heldout.loc[selected]
                rows.append(
                    {
                        "outer_heldout_subject": int(outer_subject),
                        "severity": severity,
                        "selection_criterion": criterion,
                        "selected_model": selected,
                        "selection_mean": float(means.loc[selected]),
                        "selection_tie": ";".join(tied),
                        "n_selection_subjects": len(subjects) - 1,
                        "heldout_mae_miss": float(value["mae_miss"]),
                        "heldout_oas_frobenius_error": float(
                            value["oas_frobenius_error"]
                        ),
                        "heldout_prediction_flip_rate": float(
                            value["prediction_flip_rate"]
                        ),
                        "heldout_balanced_accuracy": float(
                            value["balanced_accuracy"]
                        ),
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
            "heldout_clean_correct_to_wrong_rate": (
                "reference_clean_correct_to_wrong_rate"
            ),
            "heldout_clean_wrong_to_correct_rate": (
                "reference_clean_wrong_to_correct_rate"
            ),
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


def classifier_quality_sensitivity(
    units: pd.DataFrame,
    clean_performance: pd.DataFrame,
    *,
    reps: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Repeat selection among participants whose clean accuracy exceeds chance."""

    eligible = clean_performance.loc[
        clean_performance["balanced_accuracy"].gt(0.5), "subject"
    ].astype(int)
    eligible_subjects = set(eligible)
    if len(eligible_subjects) != 24:
        raise RuntimeError(
            "expected 24 PhysioNet participants above binary chance, "
            f"found {len(eligible_subjects)}"
        )
    filtered = units.loc[units["subject"].isin(eligible_subjects)].copy()
    selections, comparisons = selection_analysis(filtered)
    inference = inference_table(comparisons, reps=reps)
    counts = (
        selections.groupby(["severity", "selection_criterion", "selected_model"])
        .size()
        .rename("outer_folds")
        .reset_index()
    )
    return selections, comparisons, inference, counts


def run_statistics(
    benchmark_dir: Path,
    output_dir: Path,
    *,
    reps: int,
) -> dict[str, Any]:
    if progress_payload(output_dir)["completed_units"] != 9:
        raise RuntimeError("statistics require all nine study-trained inference units")
    prediction_frames = [
        pd.read_csv(path)
        for path in sorted((output_dir / "units").glob("*/trial_predictions.csv.gz"))
    ]
    prediction_frames.append(fixed_predictions(benchmark_dir, output_dir))
    prediction_units = participant_prediction_metrics(
        pd.concat(prediction_frames, ignore_index=True)
    )
    reconstruction_units = endpoint_units(benchmark_dir)
    units = reconstruction_units.merge(
        prediction_units,
        on=["model", "seed", "subject", "severity"],
        validate="one_to_one",
    )
    units = units.groupby(
        ["model", "subject", "severity"], as_index=False, observed=True
    )[
        [
            "mae_miss",
            "oas_frobenius_error",
            "balanced_accuracy",
            "prediction_flip_rate",
            "clean_correct_to_wrong_rate",
            "clean_wrong_to_correct_rate",
        ]
    ].mean()
    selections, comparisons = selection_analysis(units)
    inference = inference_table(comparisons, reps=reps)
    candidate_selections, candidate_comparisons = selection_analysis(
        units,
        candidate_methods=METHOD_ORDER_WITHOUT_ZUNA,
    )
    candidate_inference = inference_table(candidate_comparisons, reps=reps)
    clean_performance = pd.read_csv(output_dir / "clean_participant_performance.csv")
    (
        quality_selections,
        quality_comparisons,
        quality_inference,
        quality_counts,
    ) = classifier_quality_sensitivity(
        units,
        clean_performance,
        reps=reps,
    )
    statistics = output_dir / "statistics"
    statistics.mkdir(parents=True, exist_ok=True)
    units.to_csv(statistics / "participant_units.csv", index=False)
    selections.to_csv(statistics / "selection_units.csv", index=False)
    comparisons.to_csv(statistics / "selection_comparisons.csv", index=False)
    inference.to_csv(statistics / "selection_inference.csv", index=False)
    quality_selections.to_csv(
        statistics / "classifier_quality_selection_units.csv", index=False
    )
    quality_comparisons.to_csv(
        statistics / "classifier_quality_comparisons.csv", index=False
    )
    quality_inference.to_csv(
        statistics / "classifier_quality_inference.csv", index=False
    )
    quality_counts.to_csv(
        statistics / "classifier_quality_selection_counts.csv", index=False
    )
    candidate_selections.to_csv(
        statistics / "candidate_selection_units.csv", index=False
    )
    candidate_comparisons.to_csv(
        statistics / "candidate_selection_comparisons.csv", index=False
    )
    candidate_inference.to_csv(
        statistics / "candidate_selection_inference.csv", index=False
    )
    counts = (
        selections.groupby(["severity", "selection_criterion", "selected_model"])
        .size()
        .rename("outer_folds")
        .reset_index()
    )
    counts.to_csv(statistics / "selection_counts.csv", index=False)
    candidate_counts = (
        candidate_selections.groupby(
            ["severity", "selection_criterion", "selected_model"]
        )
        .size()
        .rename("outer_folds")
        .reset_index()
    )
    candidate_counts.to_csv(
        statistics / "candidate_selection_counts.csv", index=False
    )
    payload = {
        "status": "complete",
        "completed_at_utc": utc_now(),
        "analysis_lock_sha256": PROTOCOL_SHA256,
        "n_outer_participants": 30,
        "n_classifier_quality_participants": 24,
        "candidate_sensitivity": "zuna_1_1_excluded",
        "bootstrap_reps": reps,
        "selection_trial_scope": "run_12",
    }
    write_json(output_dir / "DONE.json", payload)
    return payload


def main() -> int:
    args = build_parser().parse_args()
    benchmark_dir = Path(args.benchmark_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    if args.stage == "audit":
        result = audit_inputs(benchmark_dir, output_dir)
    elif args.stage == "clean":
        result = fit_clean_classifiers(
            benchmark_dir,
            output_dir,
            reps=args.bootstrap_reps,
            overwrite=args.overwrite,
        )
    elif args.stage == "run-unit":
        if args.model is None or args.seed is None:
            raise SystemExit("run-unit requires --model and --seed")
        result = run_unit(
            benchmark_dir,
            output_dir,
            model=args.model,
            seed=args.seed,
            overwrite=args.overwrite,
        )
    elif args.stage == "run-all":
        result = run_all(benchmark_dir, output_dir)
    elif args.stage == "statistics":
        result = run_statistics(
            benchmark_dir,
            output_dir,
            reps=args.bootstrap_reps,
        )
    else:
        result = progress_payload(output_dir)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
