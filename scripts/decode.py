#!/usr/bin/env python3
"""Evaluate covariance-based BCI classifiers on stored reconstructions.

Classifier fitting and the minimum accuracy criterion use fully observed BCI
Competition IV 2a data. This analysis is secondary.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import numpy as np
import pandas as pd
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from scipy.signal import butter, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline

from analysis_stats import (
    bh_adjust,
    bootstrap_mean,
    crossed_bootstrap,
    signed_rank,
)
from pnp.datasets.npz import load_npz_trials


DEFAULT_BENCHMARK_DIR = Path(
    "outputs/pnp_channel_benchmark"
)
DEFAULT_OUTPUT_DIR = Path("outputs/pnp_tnsre_classifier_v1")
SEVERITIES = ("moderate", "severe")
ENDPOINTS = (
    "balanced_accuracy",
    "accuracy",
    "prediction_flip_rate",
    "clean_correct_to_wrong_rate",
)
RANDOM_STATE = 20260816


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    parser.add_argument("--benchmark-dir", default=str(DEFAULT_BENCHMARK_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--bootstrap-reps", type=int)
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
    path = benchmark_dir / "prepared" / "bci" / "bundle.npz"
    with np.load(path, allow_pickle=False) as archive:
        return {key: np.asarray(archive[key]) for key in archive.files}


def bandpass(signals: np.ndarray, sampling_rate: float) -> np.ndarray:
    sos = butter(4, [8.0, 30.0], btype="bandpass", fs=sampling_rate, output="sos")
    return sosfiltfilt(sos, np.asarray(signals), axis=-1)


def make_classifier() -> Any:
    return make_pipeline(
        Covariances(estimator="oas"),
        TangentSpace(metric="riemann"),
        LogisticRegression(
            C=1.0,
            max_iter=2000,
            solver="lbfgs",
            random_state=RANDOM_STATE,
        ),
    )


def fit_clean_classifiers(
    *,
    signals: np.ndarray,
    labels: np.ndarray,
    metadata: pd.DataFrame,
    score_indices: np.ndarray,
    score_subjects: np.ndarray,
    subjects: tuple[int, ...],
    sampling_rate: float,
    output_dir: Path,
) -> tuple[dict[int, Any], pd.DataFrame, pd.DataFrame]:
    classifier_dir = output_dir / "classifiers"
    classifier_dir.mkdir(parents=True, exist_ok=True)
    score_position = {int(index): position for position, index in enumerate(score_indices)}
    classifiers: dict[int, Any] = {}
    prediction_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for subject in subjects:
        train_indices = metadata.index[
            metadata["subject"].eq(subject) & metadata["session"].eq("T")
        ].to_numpy(int)
        test_indices = metadata.index[
            metadata["subject"].eq(subject) & metadata["session"].eq("E")
        ].to_numpy(int)
        if len(train_indices) != 288 or len(test_indices) != 288:
            raise RuntimeError(
                f"subject {subject} has {len(train_indices)}/"
                f"{len(test_indices)} Session-T/Session-E trials"
            )
        test_positions = np.asarray([score_position[int(index)] for index in test_indices])
        if not np.all(score_subjects[test_positions] == subject):
            raise RuntimeError("score bundle and BCI metadata are misaligned")
        classifier = make_classifier()
        classifier.fit(
            bandpass(signals[train_indices], sampling_rate),
            labels[train_indices],
        )
        clean_test = bandpass(signals[test_indices], sampling_rate)
        predictions = classifier.predict(clean_test).astype(int)
        probabilities = classifier.predict_proba(clean_test)
        truth = labels[test_indices].astype(int)
        classifiers[subject] = classifier
        joblib.dump(classifier, classifier_dir / f"subject_{subject:02d}.joblib")
        summary_rows.append(
            {
                "subject": subject,
                "n_train": len(train_indices),
                "n_test": len(test_indices),
                "balanced_accuracy": balanced_accuracy_score(truth, predictions),
                "accuracy": float(np.mean(truth == predictions)),
            }
        )
        for position, trial_index in enumerate(test_indices):
            prediction_rows.append(
                {
                    "trial_index": int(trial_index),
                    "score_position": int(test_positions[position]),
                    "subject": subject,
                    "true_label": int(truth[position]),
                    "clean_prediction": int(predictions[position]),
                    "clean_correct": bool(predictions[position] == truth[position]),
                    "clean_confidence": float(np.max(probabilities[position])),
                }
            )
    clean_predictions = pd.DataFrame(prediction_rows).sort_values("score_position")
    clean_summary = pd.DataFrame(summary_rows)
    clean_predictions.to_csv(output_dir / "clean_trial_predictions.csv", index=False)
    clean_summary.to_csv(output_dir / "clean_participant_performance.csv", index=False)
    return classifiers, clean_predictions, clean_summary


def restoration_sources(
    benchmark_dir: Path,
    *,
    smoke: bool,
) -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = [
        {
            "model": "spherical_spline",
            "seed": 0,
            "training_contract": "spatial_classical",
            "path": benchmark_dir
            / "runs"
            / "bci"
            / "baseline_spherical_spline"
            / "restored_arrays.npz",
        }
    ]
    full = benchmark_dir / "runs" / "bci" / "full_cohort"
    for done_path in sorted(full.glob("*/DONE.json")):
        done = json.loads(done_path.read_text(encoding="utf-8"))
        model = str(done.get("model", ""))
        contract = str(done.get("training_contract", ""))
        if model == "zuna_1_1" or contract == "channel_mask":
            sources.append(
                {
                    "model": model,
                    "seed": int(done.get("seed", 0)),
                    "training_contract": contract,
                    "path": done_path.parent / "restored_arrays.npz",
                }
            )
    if smoke:
        keep = {"spherical_spline", "ddpm_hdc", "zuna_1_1"}
        selected: list[dict[str, Any]] = []
        seen: set[str] = set()
        for source in sources:
            if source["model"] in keep and source["model"] not in seen:
                selected.append(source)
                seen.add(source["model"])
        sources = selected
    missing = [str(source["path"]) for source in sources if not source["path"].is_file()]
    if missing:
        raise FileNotFoundError(f"missing restoration arrays: {missing}")
    return sources


def score_restorations(
    *,
    sources: list[dict[str, Any]],
    classifiers: dict[int, Any],
    clean_predictions: pd.DataFrame,
    subjects: tuple[int, ...],
    sampling_rate: float,
    output_dir: Path,
) -> pd.DataFrame:
    by_subject = {
        subject: frame.sort_values("score_position").reset_index(drop=True)
        for subject, frame in clean_predictions.groupby("subject", sort=True)
    }
    rows: list[pd.DataFrame] = []
    total = len(sources) * len(SEVERITIES)
    completed = 0
    for source in sources:
        with np.load(source["path"], allow_pickle=False) as archive:
            for severity in SEVERITIES:
                restored = np.asarray(archive[f"restored__channel_dropout_{severity}"])
                subject_frames: list[pd.DataFrame] = []
                for subject in subjects:
                    clean = by_subject[subject]
                    positions = clean["score_position"].to_numpy(int)
                    filtered = bandpass(restored[positions], sampling_rate)
                    predictions = classifiers[subject].predict(filtered).astype(int)
                    probabilities = classifiers[subject].predict_proba(filtered)
                    truth = clean["true_label"].to_numpy(int)
                    clean_label = clean["clean_prediction"].to_numpy(int)
                    subject_frames.append(
                        pd.DataFrame(
                            {
                                "trial_index": clean["trial_index"].to_numpy(int),
                                "subject": subject,
                                "true_label": truth,
                                "clean_prediction": clean_label,
                                "clean_correct": clean["clean_correct"].to_numpy(bool),
                                "model": source["model"],
                                "seed": source["seed"],
                                "training_contract": source["training_contract"],
                                "severity": severity,
                                "restored_prediction": predictions,
                                "restored_confidence": probabilities.max(axis=1),
                                "restored_correct": predictions == truth,
                                "prediction_flip": predictions != clean_label,
                                "clean_correct_to_wrong": (clean_label == truth)
                                & (predictions != truth),
                            }
                        )
                    )
                rows.append(pd.concat(subject_frames, ignore_index=True))
                completed += 1
                write_json(
                    output_dir / "PROGRESS.json",
                    {
                        "status": "running",
                        "stage": "restored_scoring",
                        "completed": completed,
                        "total": total,
                        "model": source["model"],
                        "seed": source["seed"],
                        "severity": severity,
                        "updated_at_utc": utc_now(),
                    },
                )
    predictions = pd.concat(rows, ignore_index=True)
    predictions.to_csv(output_dir / "restored_trial_predictions.csv", index=False)
    return predictions


def participant_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    groups = ["model", "seed", "training_contract", "subject", "severity"]
    for key, frame in predictions.groupby(groups, sort=True):
        truth = frame["true_label"].to_numpy(int)
        restored = frame["restored_prediction"].to_numpy(int)
        rows.append(
            {
                **dict(zip(groups, key, strict=True)),
                "n_trials": len(frame),
                "balanced_accuracy": balanced_accuracy_score(truth, restored),
                "accuracy": float(np.mean(truth == restored)),
                "prediction_flip_rate": float(frame["prediction_flip"].mean()),
                "clean_correct_to_wrong_rate": float(
                    frame["clean_correct_to_wrong"].mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def pair_spherical(units: pd.DataFrame) -> pd.DataFrame:
    keys = ["subject", "severity"]
    baseline = units[units["model"].eq("spherical_spline")][
        keys + list(ENDPOINTS)
    ].drop_duplicates(keys)
    learned = units[~units["model"].eq("spherical_spline")].copy()
    paired = learned.merge(
        baseline,
        on=keys,
        suffixes=("", "_spherical"),
        validate="many_to_one",
    )
    for endpoint in ENDPOINTS:
        paired[f"delta_{endpoint}_vs_spherical"] = (
            paired[endpoint] - paired[f"{endpoint}_spherical"]
        )
    return paired


def infer_units(
    units: pd.DataFrame,
    paired: pd.DataFrame,
    *,
    reps: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    specs: list[tuple[str, pd.DataFrame]] = [(endpoint, units) for endpoint in ENDPOINTS]
    specs.extend(
        (f"delta_{endpoint}_vs_spherical", paired) for endpoint in ENDPOINTS
    )
    for spec_index, (endpoint, frame) in enumerate(specs):
        for group_index, ((model, severity), part) in enumerate(
            frame.groupby(["model", "severity"], sort=True)
        ):
            subject_seed = part.groupby(["subject", "seed"], as_index=False)[endpoint].mean()
            subject_values = subject_seed.groupby("subject")[endpoint].mean().to_numpy(float)
            mean, low, high = bootstrap_mean(
                subject_values,
                reps=reps,
                rng=np.random.default_rng(RANDOM_STATE + spec_index * 10000 + group_index),
            )
            if subject_seed["seed"].nunique() > 1:
                crossed_mean, crossed_low, crossed_high = crossed_bootstrap(
                    subject_seed,
                    endpoint,
                    reps=reps,
                    rng=np.random.default_rng(
                        RANDOM_STATE + 1000000 + spec_index * 10000 + group_index
                    ),
                )
            else:
                crossed_mean, crossed_low, crossed_high = mean, low, high
            rows.append(
                {
                    "model": model,
                    "severity": severity,
                    "endpoint": endpoint,
                    "n_subjects": len(subject_values),
                    "n_seeds": int(subject_seed["seed"].nunique()),
                    "mean": mean,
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
    inference = pd.DataFrame(rows)
    inference["wilcoxon_q_bh"] = np.nan
    for _, indices in inference.groupby("endpoint").groups.items():
        inference.loc[indices, "wilcoxon_q_bh"] = bh_adjust(
            inference.loc[indices, "wilcoxon_p_two_sided"]
        )
    return inference


def covariance_flip_association(
    predictions: pd.DataFrame,
    *,
    benchmark_dir: Path,
    reps: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics = pd.read_csv(benchmark_dir / "statistics" / "all_trial_metrics.csv")
    metrics = metrics.loc[
        metrics["dataset"].eq("bci")
        & metrics["evaluation_scope"].eq("full_cohort")
        & (
            metrics["training_contract"].eq("channel_mask")
            | metrics["model"].isin(["spherical_spline", "zuna_1_1"])
        )
    ]
    keys = ["trial_index", "subject", "model", "seed", "severity"]
    columns = keys + [
        "oas_frobenius_error",
        "oas_log_euclidean_error",
        "oas_airm_error",
    ]
    merged = predictions.merge(metrics[columns], on=keys, validate="one_to_one")
    rows: list[dict[str, Any]] = []
    for key, frame in merged.groupby(
        ["model", "seed", "subject", "severity"], sort=True
    ):
        stable = frame.loc[~frame["prediction_flip"]]
        flipped = frame.loc[frame["prediction_flip"]]
        if stable.empty or flipped.empty:
            continue
        row = dict(zip(["model", "seed", "subject", "severity"], key, strict=True))
        row["n_stable"] = len(stable)
        row["n_flipped"] = len(flipped)
        for endpoint in (
            "oas_frobenius_error",
            "oas_log_euclidean_error",
            "oas_airm_error",
        ):
            row[f"flipped_minus_stable_{endpoint}"] = float(
                flipped[endpoint].mean() - stable[endpoint].mean()
            )
        rows.append(row)
    units = pd.DataFrame(rows)
    inference_rows: list[dict[str, Any]] = []
    endpoints = [column for column in units if column.startswith("flipped_minus_stable_")]
    for endpoint_index, endpoint in enumerate(endpoints):
        for group_index, ((model, severity), frame) in enumerate(
            units.groupby(["model", "severity"], sort=True)
        ):
            subject_seed = frame.groupby(["subject", "seed"], as_index=False)[endpoint].mean()
            subject_values = subject_seed.groupby("subject")[endpoint].mean().to_numpy(float)
            mean, low, high = bootstrap_mean(
                subject_values,
                reps=reps,
                rng=np.random.default_rng(
                    RANDOM_STATE + 2000000 + endpoint_index * 10000 + group_index
                ),
            )
            inference_rows.append(
                {
                    "model": model,
                    "severity": severity,
                    "endpoint": endpoint,
                    "n_subjects": len(subject_values),
                    "mean": mean,
                    "ci95_low": low,
                    "ci95_high": high,
                    "positive_subjects": int(np.sum(subject_values > 0.0)),
                    "wilcoxon_p_two_sided": signed_rank(subject_values),
                }
            )
    inference = pd.DataFrame(inference_rows)
    inference["wilcoxon_q_bh"] = np.nan
    for _, indices in inference.groupby("endpoint").groups.items():
        inference.loc[indices, "wilcoxon_q_bh"] = bh_adjust(
            inference.loc[indices, "wilcoxon_p_two_sided"]
        )
    return units, inference


def main() -> int:
    args = build_parser().parse_args()
    benchmark_dir = Path(args.benchmark_dir)
    output_dir = Path(args.output_dir)
    if args.mode == "smoke" and output_dir == DEFAULT_OUTPUT_DIR:
        output_dir = Path(f"{DEFAULT_OUTPUT_DIR}_smoke")
    done_path = output_dir / "DONE.json"
    if done_path.is_file() and not args.overwrite:
        print(done_path.read_text(encoding="utf-8"))
        return 0
    output_dir.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    reps = int(args.bootstrap_reps or (200 if args.mode == "smoke" else 10000))
    batch = load_npz_trials("data/processed/bci_iv_2a/trials.npz")
    metadata = pd.read_csv("data/processed/bci_iv_2a/trials.csv")
    bundle = load_bundle(benchmark_dir)
    all_subjects = tuple(sorted(int(value) for value in np.unique(bundle["score_subjects"])))
    subjects = (1,) if args.mode == "smoke" else all_subjects
    write_json(
        output_dir / "PROGRESS.json",
        {
            "status": "running",
            "stage": "clean_gate",
            "mode": args.mode,
            "started_at_utc": utc_now(),
        },
    )
    classifiers, clean_predictions, clean_summary = fit_clean_classifiers(
        signals=batch.signals,
        labels=batch.labels,
        metadata=metadata,
        score_indices=bundle["score_indices"].astype(int),
        score_subjects=bundle["score_subjects"].astype(int),
        subjects=subjects,
        sampling_rate=batch.sampling_rate,
        output_dir=output_dir,
    )
    clean_mean = float(clean_summary["balanced_accuracy"].mean())
    clean_gate = {
        "consumer": "8-30 Hz OAS tangent-space logistic regression",
        "selection_data": "fully observed BCI Session T and Session E only",
        "n_subjects": len(subjects),
        "mean_balanced_accuracy": clean_mean,
        "threshold": 0.65,
        "passed": clean_mean >= 0.65,
        "role": "reviewer-motivated post hoc sensitivity",
    }
    write_json(output_dir / "CLEAN_GATE.json", clean_gate)
    if args.mode == "full" and not clean_gate["passed"]:
        raise RuntimeError(f"clean-data gate failed: {clean_gate}")
    sources = restoration_sources(benchmark_dir, smoke=args.mode == "smoke")
    predictions = score_restorations(
        sources=sources,
        classifiers=classifiers,
        clean_predictions=clean_predictions,
        subjects=subjects,
        sampling_rate=batch.sampling_rate,
        output_dir=output_dir,
    )
    units = participant_metrics(predictions)
    paired = pair_spherical(units)
    inference = infer_units(units, paired, reps=reps)
    association_units, association_inference = covariance_flip_association(
        predictions,
        benchmark_dir=benchmark_dir,
        reps=reps,
    )
    units.to_csv(output_dir / "restored_participant_seed_metrics.csv", index=False)
    paired.to_csv(output_dir / "paired_vs_spherical_units.csv", index=False)
    inference.to_csv(output_dir / "downstream_inference.csv", index=False)
    association_units.to_csv(
        output_dir / "covariance_flip_association_units.csv", index=False
    )
    association_inference.to_csv(
        output_dir / "covariance_flip_association_inference.csv", index=False
    )
    payload = {
        "status": "complete",
        "mode": args.mode,
        "completed_at_utc": utc_now(),
        "elapsed_seconds": perf_counter() - started,
        "bootstrap_reps": reps,
        "clean_gate": clean_gate,
        "n_sources": len(sources),
        "n_prediction_rows": len(predictions),
    }
    write_json(done_path, payload)
    write_json(output_dir / "PROGRESS.json", payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
