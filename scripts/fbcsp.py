#!/usr/bin/env python3
"""Audit the fixed FBCSP-LDA implementation and BCI IV 2a data path."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import mne
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

from analysis_stats import bootstrap_mean
from pnp.classifiers import DEFAULT_FILTER_BANK, FilterBankCspClassifier
from pnp.datasets.bci_iv_2a import _pick_bci_eeg
from pnp.datasets.npz import load_npz_trials


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_SHA256 = "01cf603f9285380a2eee3c663a470caa2d845f9e0a33c21ed0f3cf0ee9e7fae5"
DEFAULT_OUTPUT_DIR = ROOT / "outputs/pnp_tnsre_fbcsp_v1"
TRIAL_ROLES = ROOT / "protocol/trials.csv"
REFERENCE_SCORES = ROOT / "data/source_data/fbcsp_planned_role_split_reproduction.csv"
SUBJECTS = tuple(range(1, 10))
LABELS = tuple(range(4))
CV_SEED = 20260825


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--bootstrap-reps", type=int, default=10000)
    parser.add_argument("--skip-raw-audit", action="store_true")
    return parser


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def predict(classifier: FilterBankCspClassifier, signals: np.ndarray) -> np.ndarray:
    if classifier.model_ is None:
        raise RuntimeError("classifier is not fitted")
    probabilities = classifier.predict_proba(signals)
    classes = np.asarray(classifier.model_.classes_, dtype=int)
    return classes[np.argmax(probabilities, axis=1)]


def raw_event_audit(batch_channels: tuple[str, ...]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    raw_dir = ROOT / "data/raw/bci_iv_2a/gdf"
    for subject in SUBJECTS:
        for session in ("T", "E"):
            path = raw_dir / f"A{subject:02d}{session}.gdf"
            raw = mne.io.read_raw_gdf(path, preload=False, verbose="ERROR")
            events, event_id = mne.events_from_annotations(raw, verbose="ERROR")
            inverse = {int(value): key for key, value in event_id.items()}
            descriptions = np.asarray([inverse[int(code)] for code in events[:, 2]])
            trial_samples = events[descriptions == "768", 0]
            cue_descriptions = {"769", "770", "771", "772", "783"}
            cue_keep = np.asarray([value in cue_descriptions for value in descriptions])
            cue_samples = events[cue_keep, 0]
            cue_labels = descriptions[cue_keep]
            if len(trial_samples) != 288 or len(cue_samples) != 288:
                raise RuntimeError(
                    f"{path.name}: expected 288 trial/cue events, found "
                    f"{len(trial_samples)}/{len(cue_samples)}"
                )
            delays = (cue_samples - trial_samples) / float(raw.info["sfreq"])
            if not np.allclose(delays, 2.0, rtol=0.0, atol=1.0 / raw.info["sfreq"]):
                raise RuntimeError(f"{path.name}: cue delay differs from 2 s")
            picked = tuple(_pick_bci_eeg(raw))
            if picked != batch_channels:
                raise RuntimeError(f"{path.name}: retained channel order changed")
            if session == "T":
                expected_cues = {"769", "770", "771", "772"}
                if set(cue_labels) != expected_cues:
                    raise RuntimeError(f"{path.name}: training cue labels changed")
            rows.append(
                {
                    "subject": subject,
                    "session": session,
                    "source_file": path.name,
                    "sampling_rate": float(raw.info["sfreq"]),
                    "n_trial_events": len(trial_samples),
                    "n_cue_events": len(cue_samples),
                    "cue_delay_mean_seconds": float(delays.mean()),
                    "cue_delay_min_seconds": float(delays.min()),
                    "cue_delay_max_seconds": float(delays.max()),
                    "n_retained_eeg_channels": len(picked),
                    "cue_codes": ";".join(sorted(set(cue_labels))),
                }
            )
    return pd.DataFrame(rows)


def dataset_audit(
    signals: np.ndarray,
    labels: np.ndarray,
    metadata: pd.DataFrame,
) -> dict[str, Any]:
    if signals.shape != (5184, 22, 1000):
        raise RuntimeError(f"unexpected processed signal shape: {signals.shape}")
    if tuple(sorted(metadata["subject"].unique())) != SUBJECTS:
        raise RuntimeError("processed participant IDs changed")
    if tuple(sorted(np.unique(labels))) != LABELS:
        raise RuntimeError("processed class labels changed")
    if not np.array_equal(labels.astype(int), metadata["label"].to_numpy(int)):
        raise RuntimeError("NPZ and metadata labels are misaligned")
    duplicate_keys = metadata.duplicated(
        ["subject", "session", "source_file", "trial_in_file"]
    ).sum()
    if duplicate_keys:
        raise RuntimeError(f"processed metadata contains {duplicate_keys} duplicate trials")
    counts = metadata.groupby(["subject", "session", "label"]).size()
    if not np.all(counts.to_numpy() == 72):
        raise RuntimeError("each participant/session/class must contain 72 trials")
    return {
        "n_trials": len(metadata),
        "signal_shape": list(signals.shape),
        "labels": list(LABELS),
        "trials_per_participant_session_class": 72,
        "duplicate_trial_keys": int(duplicate_keys),
        "finite_signal_fraction": float(np.isfinite(signals).mean()),
    }


def feature_audit(signals: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    classifier = FilterBankCspClassifier(
        sampling_rate=250.0,
        estimator="lda",
        n_components_per_class=2,
        feature_select_k=40,
    ).fit(signals, labels)
    if classifier.extractor_ is None or classifier.model_ is None:
        raise RuntimeError("FBCSP fit did not create extractor and LDA pipeline")
    features = classifier.extractor_.transform(signals)
    expected_unselected = len(DEFAULT_FILTER_BANK) * len(LABELS) * 4
    if features.shape != (len(signals), expected_unselected):
        raise RuntimeError(
            f"unexpected FBCSP feature shape: {features.shape}, "
            f"expected {(len(signals), expected_unselected)}"
        )
    if not np.isfinite(features).all():
        raise FloatingPointError("FBCSP features contain non-finite values")
    filter_shapes = [
        list(extractor.filters_.shape)
        for extractor in classifier.extractor_.extractors_ or []
    ]
    if filter_shapes != [[16, 22]] * len(DEFAULT_FILTER_BANK):
        raise RuntimeError(f"unexpected CSP filter shapes: {filter_shapes}")
    selector = classifier.model_.named_steps["selectkbest"]
    return {
        "filter_bank_hz": [list(band) for band in DEFAULT_FILTER_BANK],
        "n_bands": len(DEFAULT_FILTER_BANK),
        "n_components_per_class_per_tail": 2,
        "n_csp_features_before_selection": int(features.shape[1]),
        "n_selected_features": int(selector.get_support().sum()),
        "feature_min": float(features.min()),
        "feature_max": float(features.max()),
        "feature_finite": True,
        "csp_filter_shapes": filter_shapes,
        "multiclass_strategy": "one class versus remaining classes per band",
        "estimator": "standardized SelectKBest mutual information plus LDA",
    }


def session_t_positive_control(
    *,
    signals: np.ndarray,
    labels: np.ndarray,
    metadata: pd.DataFrame,
    folds: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=CV_SEED)
    for subject in SUBJECTS:
        indices = metadata.index[
            metadata["subject"].eq(subject) & metadata["session"].eq("T")
        ].to_numpy(int)
        subject_labels = labels[indices].astype(int)
        for fold, (train_local, test_local) in enumerate(
            splitter.split(indices, subject_labels),
            start=1,
        ):
            train_indices = indices[train_local]
            test_indices = indices[test_local]
            classifier = FilterBankCspClassifier(
                sampling_rate=250.0,
                estimator="lda",
                n_components_per_class=2,
                feature_select_k=40,
            ).fit(signals[train_indices], labels[train_indices])
            predictions = predict(classifier, signals[test_indices])
            rows.append(
                {
                    "subject": subject,
                    "fold": fold,
                    "n_train": len(train_indices),
                    "n_test": len(test_indices),
                    "balanced_accuracy": balanced_accuracy_score(
                        labels[test_indices], predictions
                    ),
                    "accuracy": float(np.mean(labels[test_indices] == predictions)),
                }
            )
    fold_frame = pd.DataFrame(rows)
    participant = fold_frame.groupby("subject", as_index=False)[
        ["balanced_accuracy", "accuracy"]
    ].mean()
    return fold_frame, participant


def role_split_audit(
    *,
    signals: np.ndarray,
    labels: np.ndarray,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    roles = pd.read_csv(TRIAL_ROLES)
    classifier_indices = roles.loc[roles["role"].eq("classifier_fit"), "trial_index"].to_numpy(int)
    score_indices = roles.loc[roles["role"].eq("score"), "trial_index"].to_numpy(int)
    rows: list[dict[str, Any]] = []
    for subject in SUBJECTS:
        test_indices = score_indices[metadata.loc[score_indices, "subject"].to_numpy(int) == subject]
        for policy in ("within_subject_session", "leave_one_subject_out"):
            fit_subjects = metadata.loc[classifier_indices, "subject"].to_numpy(int)
            fit_indices = classifier_indices[
                fit_subjects == subject
                if policy == "within_subject_session"
                else fit_subjects != subject
            ]
            classifier = FilterBankCspClassifier(
                sampling_rate=250.0,
                estimator="lda",
                n_components_per_class=2,
                feature_select_k=40,
            ).fit(signals[fit_indices], labels[fit_indices])
            predictions = predict(classifier, signals[test_indices])
            rows.append(
                {
                    "policy": policy,
                    "subject": subject,
                    "n_train": len(fit_indices),
                    "n_test": len(test_indices),
                    "balanced_accuracy": balanced_accuracy_score(
                        labels[test_indices], predictions
                    ),
                    "accuracy": float(np.mean(labels[test_indices] == predictions)),
                }
            )
    recreated = pd.DataFrame(rows).sort_values(["policy", "subject"]).reset_index(drop=True)
    existing = pd.read_csv(REFERENCE_SCORES).sort_values(["policy", "subject"]).reset_index(drop=True)
    for column in ("balanced_accuracy", "accuracy"):
        if not np.allclose(recreated[column], existing[column], rtol=0.0, atol=1e-12):
            raise RuntimeError(f"existing FBCSP result was not reproduced: {column}")
    return recreated


def write_report(
    path: Path,
    *,
    participant_cv: pd.DataFrame,
    role_split: pd.DataFrame,
    positive_control: dict[str, Any],
) -> None:
    role_means = role_split.groupby("policy", as_index=False)[
        ["balanced_accuracy", "accuracy"]
    ].mean()
    lines = [
        "# FBCSP-LDA Audit",
        "",
        f"Positive-control status: `{positive_control['status']}`.",
        "",
        "## Session-T five-fold positive control",
        "",
        participant_cv.to_markdown(index=False),
        "",
        "## Reproduction of the original fixed role split",
        "",
        role_means.to_markdown(index=False),
        "",
        "The original clean-data gate used only 72 Session-T trials per "
        "participant for within-participant fitting and 96 selected Session-E "
        "trials for evaluation. The positive control uses all 288 Session-T "
        "trials within stratified cross-validation and does not tune the "
        "classifier.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_parser().parse_args()
    lock_hash = PROTOCOL_SHA256
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    batch = load_npz_trials(ROOT / "data/processed/bci_iv_2a/trials.npz")
    metadata = pd.read_csv(ROOT / "data/processed/bci_iv_2a/trials.csv")
    data_summary = dataset_audit(batch.signals, batch.labels, metadata)
    raw_events = pd.DataFrame()
    if not args.skip_raw_audit:
        raw_events = raw_event_audit(batch.channels)
        raw_events.to_csv(output_dir / "raw_event_audit.csv", index=False)
    feature_summary = feature_audit(
        batch.signals[metadata["subject"].eq(1) & metadata["session"].eq("T")],
        batch.labels[metadata["subject"].eq(1) & metadata["session"].eq("T")],
    )
    cv_folds, cv_participants = session_t_positive_control(
        signals=batch.signals,
        labels=batch.labels,
        metadata=metadata,
        folds=args.folds,
    )
    role_split = role_split_audit(
        signals=batch.signals,
        labels=batch.labels,
        metadata=metadata,
    )
    mean, low, high = bootstrap_mean(
        cv_participants["balanced_accuracy"].to_numpy(float),
        reps=args.bootstrap_reps,
        rng=np.random.default_rng(CV_SEED),
    )
    positive_control = {
        "status": "passed" if low > 0.25 else "failed_requires_implementation_review",
        "chance_balanced_accuracy": 0.25,
        "mean_balanced_accuracy": mean,
        "ci95_low": low,
        "ci95_high": high,
        "positive_participants_above_chance": int(
            np.sum(cv_participants["balanced_accuracy"].to_numpy(float) > 0.25)
        ),
        "n_participants": len(cv_participants),
        "bootstrap_reps": args.bootstrap_reps,
    }
    cv_folds.to_csv(output_dir / "session_t_cv_folds.csv", index=False)
    cv_participants.to_csv(output_dir / "session_t_cv_participants.csv", index=False)
    role_split.to_csv(output_dir / "fixed_role_split_reproduction.csv", index=False)
    write_json(output_dir / "dataset_audit.json", data_summary)
    write_json(output_dir / "feature_audit.json", feature_summary)
    write_json(output_dir / "positive_control.json", positive_control)
    write_report(
        output_dir / "REPORT.md",
        participant_cv=cv_participants,
        role_split=role_split,
        positive_control=positive_control,
    )
    payload = {
        "status": "complete",
        "completed_at_utc": utc_now(),
        "elapsed_seconds": perf_counter() - started,
        "analysis_lock_sha256": lock_hash,
        "raw_event_audit_completed": not args.skip_raw_audit,
        "data_audit": data_summary,
        "feature_audit": feature_summary,
        "positive_control": positive_control,
    }
    write_json(output_dir / "DONE.json", payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
