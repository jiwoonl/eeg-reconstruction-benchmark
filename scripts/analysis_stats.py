#!/usr/bin/env python3
"""Analyze the fully observed target validation with participant-clustered inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import PermutationMethod, wilcoxon
from sklearn.metrics import balanced_accuracy_score


DEFAULT_INPUT_DIR = Path("outputs/pnp_nature_communications_clean_eeg_true_target_v1")
LEARNED_MODELS = ("csdi", "ddpm_hdc", "mcfm_hdc", "saits")
CLASSICAL_MODELS = ("linear", "spline")
EXPECTED_SEEDS = (20260512, 20260522, 20260601)
TRUE_COVARIANCE_ENDPOINTS = (
    "cov_error_frobenius",
    "cov_error_log_euclidean",
    "cov_error_airm",
    "cov_error_frobenius_shrinkage",
)
DIRECT_DELTA_ENDPOINTS = (
    "delta_mae_vs_best_classical",
    "delta_rmse_vs_best_classical",
    "delta_cov_error_frobenius_vs_best_classical",
    "delta_cov_error_log_euclidean_vs_best_classical",
    "delta_cov_error_airm_vs_best_classical",
    "delta_cov_error_frobenius_shrinkage_vs_best_classical",
    "delta_reference_pdi_frobenius_vs_best_classical",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR))
    parser.add_argument("--output-dir")
    parser.add_argument("--bootstrap-reps", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260720)
    parser.add_argument("--match-caliper-sd", type=float, default=0.25)
    parser.add_argument("--allow-incomplete", action="store_true")
    return parser


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def bh_adjust(p_values: Iterable[float]) -> np.ndarray:
    values = np.asarray(list(p_values), dtype=float)
    adjusted = np.full(values.shape, np.nan, dtype=float)
    finite = np.flatnonzero(np.isfinite(values))
    if finite.size == 0:
        return adjusted
    order = finite[np.argsort(values[finite])]
    ranked = values[order] * finite.size / np.arange(1, finite.size + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted[order] = np.minimum(ranked, 1.0)
    return adjusted


def bootstrap_mean(
    values: np.ndarray,
    *,
    reps: int,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    samples = rng.choice(values, size=(reps, values.size), replace=True).mean(axis=1)
    return (
        float(values.mean()),
        float(np.quantile(samples, 0.025)),
        float(np.quantile(samples, 0.975)),
    )


def crossed_bootstrap(
    frame: pd.DataFrame,
    endpoint: str,
    *,
    reps: int,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    grid = frame.pivot(index="subject", columns="seed", values=endpoint)
    grid = grid.dropna(axis=0, how="any").dropna(axis=1, how="any")
    if grid.empty:
        return float("nan"), float("nan"), float("nan")
    values = grid.to_numpy(dtype=float)
    draws = np.empty(reps, dtype=float)
    for index in range(reps):
        subject_sample = rng.integers(0, values.shape[0], size=values.shape[0])
        seed_sample = rng.integers(0, values.shape[1], size=values.shape[1])
        draws[index] = values[np.ix_(subject_sample, seed_sample)].mean()
    return (
        float(values.mean()),
        float(np.quantile(draws, 0.025)),
        float(np.quantile(draws, 0.975)),
    )


def signed_rank(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    # Preserve ties between rate differences that vary only at floating precision.
    values = np.round(values, decimals=12)
    if values.size == 0 or np.allclose(values, 0.0):
        return 1.0
    method: str | PermutationMethod
    if values.size <= 13:
        method = PermutationMethod(n_resamples=np.inf)
    else:
        method = "asymptotic"
    return float(
        wilcoxon(
            values,
            alternative="two-sided",
            zero_method="wilcox",
            correction=False,
            method=method,
        ).pvalue
    )


def load_runs(input_dir: Path, *, allow_incomplete: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_frames: list[pd.DataFrame] = []
    prediction_frames: list[pd.DataFrame] = []
    observed: set[tuple[str, int]] = set()
    for done_path in sorted((input_dir / "runs").glob("*/DONE.json")):
        run_dir = done_path.parent
        metrics_path = run_dir / "trial_metrics.csv"
        predictions_path = run_dir / "downstream_predictions.csv"
        if not metrics_path.is_file() or not predictions_path.is_file():
            continue
        metrics = pd.read_csv(metrics_path)
        predictions = pd.read_csv(predictions_path)
        metric_frames.append(metrics)
        prediction_frames.append(predictions)
        observed.add((str(metrics["model"].iloc[0]), int(metrics["seed"].iloc[0])))
    if not metric_frames:
        raise FileNotFoundError(f"no complete run tables under {input_dir / 'runs'}")
    required = {(model, 0) for model in CLASSICAL_MODELS}
    required.update((model, seed) for model in LEARNED_MODELS for seed in EXPECTED_SEEDS)
    missing = sorted(required - observed)
    if missing and not allow_incomplete:
        raise RuntimeError(f"final experiment is incomplete; missing model-seed runs: {missing}")
    return pd.concat(metric_frames, ignore_index=True), pd.concat(
        prediction_frames, ignore_index=True
    )


def direct_comparisons(metrics: pd.DataFrame) -> pd.DataFrame:
    keys = ["trial_index", "subject", "label", "condition", "mask_kind", "severity"]
    classical = metrics[metrics["model"].isin(CLASSICAL_MODELS)].copy()
    learned = metrics[metrics["model"].isin(LEARNED_MODELS)].copy()
    if classical.empty or learned.empty:
        raise RuntimeError("both classical and learned model rows are required")

    comparator = classical.groupby(keys, as_index=False).agg(
        best_classical_mae=("mae_miss", "min"),
        best_classical_rmse=("rmse_miss", "min"),
        best_classical_cov_error_frobenius=("cov_error_frobenius", "min"),
        best_classical_cov_error_log_euclidean=("cov_error_log_euclidean", "min"),
        best_classical_cov_error_airm=("cov_error_airm", "min"),
        best_classical_cov_error_frobenius_shrinkage=(
            "cov_error_frobenius_shrinkage",
            "min",
        ),
        best_classical_reference_pdi_frobenius=("reference_pdi_frobenius", "max"),
    )
    result = learned.merge(comparator, on=keys, validate="many_to_one")
    result["delta_mae_vs_best_classical"] = (
        result["mae_miss"] - result["best_classical_mae"]
    )
    result["delta_rmse_vs_best_classical"] = (
        result["rmse_miss"] - result["best_classical_rmse"]
    )
    for endpoint in TRUE_COVARIANCE_ENDPOINTS:
        result[f"delta_{endpoint}_vs_best_classical"] = (
            result[endpoint] - result[f"best_classical_{endpoint}"]
        )
    result["delta_reference_pdi_frobenius_vs_best_classical"] = (
        result["reference_pdi_frobenius"]
        - result["best_classical_reference_pdi_frobenius"]
    )
    return result


def subject_seed_inference(
    units: pd.DataFrame,
    *,
    group_columns: list[str],
    endpoints: Iterable[str],
    reps: int,
    seed: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for group_index, (group_key, group) in enumerate(units.groupby(group_columns, sort=True)):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        group_values = dict(zip(group_columns, group_key))
        for endpoint_index, endpoint in enumerate(endpoints):
            subject_means = group.groupby("subject", as_index=False)[endpoint].mean()
            values = subject_means[endpoint].to_numpy(dtype=float)
            mean, low, high = bootstrap_mean(
                values,
                reps=reps,
                rng=np.random.default_rng(seed + group_index * 1000 + endpoint_index),
            )
            crossed_mean, crossed_low, crossed_high = crossed_bootstrap(
                group.groupby(["subject", "seed"], as_index=False)[endpoint].mean(),
                endpoint,
                reps=reps,
                rng=np.random.default_rng(seed + 500000 + group_index * 1000 + endpoint_index),
            )
            std = float(np.std(values, ddof=1)) if values.size > 1 else float("nan")
            rows.append(
                {
                    **group_values,
                    "endpoint": endpoint,
                    "n_subjects": int(subject_means["subject"].nunique()),
                    "n_seeds": int(group["seed"].nunique()),
                    "mean": mean,
                    "ci95_low": low,
                    "ci95_high": high,
                    "crossed_mean": crossed_mean,
                    "crossed_ci95_low": crossed_low,
                    "crossed_ci95_high": crossed_high,
                    "median": float(np.nanmedian(values)),
                    "positive_subjects": int(np.sum(values > 0.0)),
                    "cohen_dz": mean / std if np.isfinite(std) and std > 0 else float("nan"),
                    "wilcoxon_p_two_sided": signed_rank(values),
                }
            )
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result["wilcoxon_q_bh"] = np.nan
    fdr_groups = [column for column in group_columns if column != "model"] + ["endpoint"]
    fdr_grouper: str | list[str] = fdr_groups[0] if len(fdr_groups) == 1 else fdr_groups
    for _, indices in result.groupby(fdr_grouper, dropna=False).groups.items():
        result.loc[indices, "wilcoxon_q_bh"] = bh_adjust(
            result.loc[indices, "wilcoxon_p_two_sided"]
        )
    return result


def match_on_mae(
    metrics: pd.DataFrame,
    *,
    caliper_sd: float,
) -> pd.DataFrame:
    keys = ["subject", "condition", "label"]
    classical = metrics[metrics["model"].isin(CLASSICAL_MODELS)].copy()
    learned = metrics[metrics["model"].isin(LEARNED_MODELS)].copy()
    rows: list[dict[str, Any]] = []
    for (model, seed, baseline), _ in (
        learned.assign(_join=1)[["model", "seed", "_join"]]
        .drop_duplicates()
        .merge(pd.DataFrame({"baseline": CLASSICAL_MODELS, "_join": 1}), on="_join")
        .drop(columns="_join")
        .groupby(["model", "seed", "baseline"])
    ):
        learned_part = learned[learned["model"].eq(model) & learned["seed"].eq(seed)]
        baseline_part = classical[classical["model"].eq(baseline)]
        for group_key, learned_group in learned_part.groupby(keys, sort=True):
            selector = np.ones(len(baseline_part), dtype=bool)
            for column, value in zip(keys, group_key):
                selector &= baseline_part[column].to_numpy() == value
            baseline_group = baseline_part.loc[selector]
            if learned_group.empty or baseline_group.empty:
                continue
            learned_log = np.log(np.maximum(learned_group["mae_miss"].to_numpy(), 1.0e-12))
            baseline_log = np.log(np.maximum(baseline_group["mae_miss"].to_numpy(), 1.0e-12))
            pooled_sd = float(np.std(np.concatenate([learned_log, baseline_log]), ddof=1))
            pooled_sd = max(pooled_sd, 1.0e-8)
            cost = np.abs(learned_log[:, None] - baseline_log[None, :]) / pooled_sd
            learned_match, baseline_match = linear_sum_assignment(cost)
            for learned_position, baseline_position in zip(learned_match, baseline_match):
                standardized_gap = float(cost[learned_position, baseline_position])
                if standardized_gap > caliper_sd:
                    continue
                learned_row = learned_group.iloc[learned_position]
                baseline_row = baseline_group.iloc[baseline_position]
                row: dict[str, Any] = {
                    "model": model,
                    "seed": int(seed),
                    "baseline": baseline,
                    "subject": int(learned_row["subject"]),
                    "condition": str(learned_row["condition"]),
                    "mask_kind": str(learned_row["mask_kind"]),
                    "severity": str(learned_row["severity"]),
                    "label": int(learned_row["label"]),
                    "learned_trial_index": int(learned_row["trial_index"]),
                    "baseline_trial_index": int(baseline_row["trial_index"]),
                    "mae_log_gap_sd": standardized_gap,
                    "mae_gap": float(learned_row["mae_miss"] - baseline_row["mae_miss"]),
                }
                for endpoint in TRUE_COVARIANCE_ENDPOINTS:
                    row[f"delta_{endpoint}"] = float(
                        learned_row[endpoint] - baseline_row[endpoint]
                    )
                rows.append(row)
    return pd.DataFrame(rows)


def nuisance_design(frame: pd.DataFrame, *, reference: pd.DataFrame) -> np.ndarray:
    baseline_log = np.log(np.maximum(reference["mae_miss"].to_numpy(dtype=float), 1.0e-12))
    mean = float(baseline_log.mean())
    scale = max(float(baseline_log.std(ddof=0)), 1.0e-8)
    log_mae = np.log(np.maximum(frame["mae_miss"].to_numpy(dtype=float), 1.0e-12))
    z = (log_mae - mean) / scale
    categorical = pd.get_dummies(
        pd.concat(
            [
                frame[["subject", "condition", "label"]].astype(str),
                reference[["subject", "condition", "label"]].astype(str),
            ],
            ignore_index=True,
        ),
        columns=["subject", "condition", "label"],
        drop_first=True,
        dtype=float,
    ).iloc[: len(frame)]
    return np.column_stack([np.ones(len(frame)), z, z * z, categorical.to_numpy(dtype=float)])


def residualized_covariance(metrics: pd.DataFrame) -> pd.DataFrame:
    keys = ["trial_index", "subject", "label", "condition", "mask_kind", "severity"]
    classical = metrics[metrics["model"].isin(CLASSICAL_MODELS)].copy()
    learned = metrics[metrics["model"].isin(LEARNED_MODELS)].copy()
    rows: list[pd.DataFrame] = []
    for baseline in CLASSICAL_MODELS:
        baseline_frame = classical[classical["model"].eq(baseline)].copy()
        for model in sorted(learned["model"].unique()):
            for seed in sorted(learned.loc[learned["model"].eq(model), "seed"].unique()):
                learned_frame = learned[
                    learned["model"].eq(model) & learned["seed"].eq(seed)
                ].copy()
                merged = learned_frame.merge(
                    baseline_frame,
                    on=keys,
                    suffixes=("_learned", "_baseline"),
                    validate="one_to_one",
                )
                if merged.empty:
                    continue
                baseline_predictors = baseline_frame.copy()
                combined_predictors = pd.concat(
                    [baseline_predictors, learned_frame], ignore_index=True
                )
                design_combined = nuisance_design(
                    combined_predictors, reference=baseline_predictors
                )
                design_baseline = design_combined[: len(baseline_predictors)]
                design_learned = design_combined[len(baseline_predictors) :]
                for endpoint in TRUE_COVARIANCE_ENDPOINTS:
                    coefficients, *_ = np.linalg.lstsq(
                        design_baseline,
                        baseline_predictors[endpoint].to_numpy(dtype=float),
                        rcond=None,
                    )
                    learned_residual = (
                        learned_frame[endpoint].to_numpy(dtype=float)
                        - design_learned @ coefficients
                    )
                    baseline_residual = (
                        baseline_predictors[endpoint].to_numpy(dtype=float)
                        - design_baseline @ coefficients
                    )
                    learned_lookup = pd.DataFrame(
                        {
                            **{key: learned_frame[key].to_numpy() for key in keys},
                            "learned_residual": learned_residual,
                        }
                    )
                    baseline_lookup = pd.DataFrame(
                        {
                            **{key: baseline_predictors[key].to_numpy() for key in keys},
                            "baseline_residual": baseline_residual,
                        }
                    )
                    paired = learned_lookup.merge(
                        baseline_lookup, on=keys, validate="one_to_one"
                    )
                    paired["model"] = model
                    paired["seed"] = int(seed)
                    paired["baseline"] = baseline
                    paired["endpoint"] = endpoint
                    paired["delta_residualized_covariance_error"] = (
                        paired["learned_residual"] - paired["baseline_residual"]
                    )

                    support = baseline_frame.groupby(
                        ["subject", "condition", "label"], as_index=False
                    ).agg(
                        baseline_mae_min=("mae_miss", "min"),
                        baseline_mae_max=("mae_miss", "max"),
                    )
                    paired = paired.merge(
                        learned_frame[keys + ["mae_miss"]], on=keys, validate="one_to_one"
                    ).merge(
                        support,
                        on=["subject", "condition", "label"],
                        validate="many_to_one",
                    )
                    paired["mae_in_baseline_support"] = (
                        paired["mae_miss"].ge(paired["baseline_mae_min"])
                        & paired["mae_miss"].le(paired["baseline_mae_max"])
                    )
                    rows.append(paired)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def pareto_table(metrics: pd.DataFrame) -> pd.DataFrame:
    mean_keys = ["model", "seed", "subject", "condition", "mask_kind", "severity"]
    means = metrics.groupby(mean_keys, as_index=False).agg(
        mae_miss=("mae_miss", "mean"),
        cov_error_frobenius=("cov_error_frobenius", "mean"),
    )
    classical = means[means["model"].isin(CLASSICAL_MODELS)].copy()
    learned = means[means["model"].isin(LEARNED_MODELS)].copy()
    rows: list[pd.DataFrame] = []
    keys = ["subject", "condition", "mask_kind", "severity"]
    for baseline in CLASSICAL_MODELS:
        baseline_frame = classical[classical["model"].eq(baseline)].drop(columns=["model", "seed"])
        paired = learned.merge(
            baseline_frame,
            on=keys,
            suffixes=("_learned", "_baseline"),
            validate="many_to_one",
        )
        paired["baseline"] = baseline
        paired["baseline_dominates"] = (
            paired["mae_miss_baseline"].le(paired["mae_miss_learned"])
            & paired["cov_error_frobenius_baseline"].le(
                paired["cov_error_frobenius_learned"]
            )
            & (
                paired["mae_miss_baseline"].lt(paired["mae_miss_learned"])
                | paired["cov_error_frobenius_baseline"].lt(
                    paired["cov_error_frobenius_learned"]
                )
            )
        )
        paired["learned_dominates"] = (
            paired["mae_miss_learned"].le(paired["mae_miss_baseline"])
            & paired["cov_error_frobenius_learned"].le(
                paired["cov_error_frobenius_baseline"]
            )
            & (
                paired["mae_miss_learned"].lt(paired["mae_miss_baseline"])
                | paired["cov_error_frobenius_learned"].lt(
                    paired["cov_error_frobenius_baseline"]
                )
            )
        )
        rows.append(paired)
    return pd.concat(rows, ignore_index=True)


def expected_calibration_error(
    confidence: np.ndarray,
    correct: np.ndarray,
    *,
    bins: int = 10,
) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    value = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        if upper == 1.0:
            keep = (confidence >= lower) & (confidence <= upper)
        else:
            keep = (confidence >= lower) & (confidence < upper)
        if not np.any(keep):
            continue
        value += float(keep.mean()) * abs(
            float(correct[keep].mean()) - float(confidence[keep].mean())
        )
    return value


def downstream_units(predictions: pd.DataFrame) -> pd.DataFrame:
    group_columns = [
        "model",
        "seed",
        "subject",
        "condition",
        "mask_kind",
        "severity",
        "policy",
    ]
    rows: list[dict[str, Any]] = []
    for group_key, group in predictions.groupby(group_columns, sort=True):
        row = dict(zip(group_columns, group_key))
        true = group["true_label"].to_numpy(dtype=int)
        restored_prediction = group["restored_prediction"].to_numpy(dtype=int)
        clean_prediction = group["clean_prediction"].to_numpy(dtype=int)
        restored_correct = restored_prediction == true
        clean_correct = clean_prediction == true
        restored_confidence = group["restored_confidence"].to_numpy(dtype=float)
        clean_confidence = group["clean_confidence"].to_numpy(dtype=float)
        row.update(
            {
                "n_trials": len(group),
                "restored_accuracy": float(restored_correct.mean()),
                "clean_accuracy": float(clean_correct.mean()),
                "delta_accuracy_vs_clean": float(
                    restored_correct.mean() - clean_correct.mean()
                ),
                "restored_balanced_accuracy": float(
                    balanced_accuracy_score(true, restored_prediction)
                ),
                "clean_balanced_accuracy": float(balanced_accuracy_score(true, clean_prediction)),
                "prediction_flip_rate": float(group["prediction_flip"].mean()),
                "correct_to_wrong_rate": float(group["correct_to_wrong"].mean()),
                "delta_brier_vs_clean": float(
                    (group["restored_brier"] - group["clean_brier"]).mean()
                ),
                "delta_nll_vs_clean": float(
                    (group["restored_nll"] - group["clean_nll"]).mean()
                ),
                "delta_ece_vs_clean": expected_calibration_error(
                    restored_confidence, restored_correct
                )
                - expected_calibration_error(clean_confidence, clean_correct),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def decision_table(
    residual_inference: pd.DataFrame,
    matched_inference: pd.DataFrame,
    matched_units: pd.DataFrame,
    residual_units: pd.DataFrame,
) -> pd.DataFrame:
    def gate_pass(frame: pd.DataFrame, baseline: str) -> bool:
        if frame.empty or "baseline" not in frame.columns:
            return False
        row = frame[frame["baseline"].eq(baseline)]
        return bool(
            not row.empty
            and float(row.iloc[0]["ci95_low"]) > 0.0
            and float(row.iloc[0]["wilcoxon_q_bh"]) < 0.05
        )

    rows: list[dict[str, Any]] = []
    for model in LEARNED_MODELS:
        model_residual = (
            residual_inference[
                residual_inference["model"].eq(model)
                & residual_inference["covariance_endpoint"].eq("cov_error_frobenius")
                & residual_inference["endpoint"].eq(
                    "delta_residualized_covariance_error"
                )
            ]
            if not residual_inference.empty
            else residual_inference
        )
        model_matched = (
            matched_inference[
                matched_inference["model"].eq(model)
                & matched_inference["endpoint"].eq("delta_cov_error_frobenius")
            ]
            if not matched_inference.empty
            else matched_inference
        )
        baseline_residual_pass = {
            baseline: gate_pass(model_residual, baseline) for baseline in CLASSICAL_MODELS
        }
        baseline_matched_pass = {
            baseline: gate_pass(model_matched, baseline) for baseline in CLASSICAL_MODELS
        }
        model_matches = matched_units[matched_units["model"].eq(model)]
        matched_subjects = int(model_matches["subject"].nunique()) if not model_matches.empty else 0
        model_residual_units = (
            residual_units[
                residual_units["model"].eq(model)
                & residual_units["covariance_endpoint"].eq("cov_error_frobenius")
            ]
            if not residual_units.empty
            else residual_units
        )
        expected_subjects = (
            int(model_residual_units["subject"].nunique())
            if "subject" in model_residual_units.columns
            else 0
        )
        required_matched_subjects = max(1, int(np.ceil(0.80 * expected_subjects)))
        support_rates = {}
        for baseline in CLASSICAL_MODELS:
            if model_residual_units.empty or "baseline" not in model_residual_units.columns:
                support_rates[baseline] = float("nan")
            else:
                support_rates[baseline] = float(
                    model_residual_units.loc[
                        model_residual_units["baseline"].eq(baseline),
                        "mae_support_overlap_rate",
                    ].mean()
                )
        identification_supported = (
            all(baseline_residual_pass.values())
            and all(baseline_matched_pass.values())
            and matched_subjects >= required_matched_subjects
            and all(rate >= 0.50 for rate in support_rates.values())
        )
        rows.append(
            {
                "model": model,
                "residualized_vs_linear_pass": baseline_residual_pass["linear"],
                "residualized_vs_spline_pass": baseline_residual_pass["spline"],
                "matched_vs_linear_pass": baseline_matched_pass["linear"],
                "matched_vs_spline_pass": baseline_matched_pass["spline"],
                "matched_subjects": matched_subjects,
                "required_matched_subjects": required_matched_subjects,
                "residual_mae_support_rate_linear": support_rates["linear"],
                "residual_mae_support_rate_spline": support_rates["spline"],
                "sample_error_independent_covariance_effect_supported": identification_supported,
                "interpretation": (
                    "sample_error_independent_true_covariance_effect_supported"
                    if identification_supported
                    else "reconstruction_error_confound_not_excluded"
                ),
                "experiment_stop_required": True,
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    args = build_parser().parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir) if args.output_dir else input_dir / "formal_stats"
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics, predictions = load_runs(input_dir, allow_incomplete=args.allow_incomplete)
    metrics.to_csv(output_dir / "all_trial_metrics.csv", index=False)
    predictions.to_csv(output_dir / "all_downstream_predictions.csv", index=False)

    direct = direct_comparisons(metrics)
    direct.to_csv(output_dir / "direct_learned_vs_best_classical_trials.csv", index=False)
    direct_units = direct.groupby(["model", "seed", "subject"], as_index=False).agg(
        **{endpoint: (endpoint, "mean") for endpoint in DIRECT_DELTA_ENDPOINTS},
        dce=("dce", "mean"),
    )
    direct_units.to_csv(output_dir / "direct_subject_seed_units.csv", index=False)
    direct_inference = subject_seed_inference(
        direct_units,
        group_columns=["model"],
        endpoints=DIRECT_DELTA_ENDPOINTS,
        reps=args.bootstrap_reps,
        seed=args.bootstrap_seed,
    )
    direct_inference.to_csv(output_dir / "direct_model_inference.csv", index=False)

    matched = match_on_mae(metrics, caliper_sd=float(args.match_caliper_sd))
    matched.to_csv(output_dir / "mae_matched_pairs.csv", index=False)
    matched_endpoints = [f"delta_{endpoint}" for endpoint in TRUE_COVARIANCE_ENDPOINTS]
    if matched.empty:
        matched_units = pd.DataFrame(
            columns=["model", "seed", "baseline", "subject", *matched_endpoints]
        )
        matched_inference = pd.DataFrame()
    else:
        matched_units = matched.groupby(
            ["model", "seed", "baseline", "subject"], as_index=False
        ).agg(
            **{endpoint: (endpoint, "mean") for endpoint in matched_endpoints},
            n_matched=("learned_trial_index", "size"),
            mean_mae_log_gap_sd=("mae_log_gap_sd", "mean"),
        )
        matched_inference = subject_seed_inference(
            matched_units,
            group_columns=["model", "baseline"],
            endpoints=matched_endpoints,
            reps=args.bootstrap_reps,
            seed=args.bootstrap_seed + 10000,
        )
    matched_units.to_csv(output_dir / "mae_matched_subject_seed_units.csv", index=False)
    matched_inference.to_csv(output_dir / "mae_matched_inference.csv", index=False)

    residual = residualized_covariance(metrics)
    residual.to_csv(output_dir / "residualized_covariance_trials.csv", index=False)
    if residual.empty:
        residual_units = pd.DataFrame()
        residual_inference = pd.DataFrame()
    else:
        residual = residual.rename(columns={"endpoint": "covariance_endpoint"})
        residual_units = residual.groupby(
            ["model", "seed", "baseline", "covariance_endpoint", "subject"], as_index=False
        ).agg(
            delta_residualized_covariance_error=(
                "delta_residualized_covariance_error",
                "mean",
            ),
            mae_support_overlap_rate=("mae_in_baseline_support", "mean"),
        )
        residual_inference = subject_seed_inference(
            residual_units,
            group_columns=["model", "baseline", "covariance_endpoint"],
            endpoints=["delta_residualized_covariance_error"],
            reps=args.bootstrap_reps,
            seed=args.bootstrap_seed + 20000,
        )
    residual_units.to_csv(output_dir / "residualized_subject_seed_units.csv", index=False)
    residual_inference.to_csv(output_dir / "residualized_inference.csv", index=False)

    pareto = pareto_table(metrics)
    pareto.to_csv(output_dir / "mae_covariance_pareto_units.csv", index=False)
    pareto.groupby(["model", "baseline"], as_index=False).agg(
        n_units=("subject", "size"),
        baseline_dominance_rate=("baseline_dominates", "mean"),
        learned_dominance_rate=("learned_dominates", "mean"),
    ).to_csv(output_dir / "mae_covariance_pareto_summary.csv", index=False)

    downstream = downstream_units(predictions)
    downstream.to_csv(output_dir / "downstream_subject_seed_condition_units.csv", index=False)
    downstream_endpoints = [
        "delta_accuracy_vs_clean",
        "prediction_flip_rate",
        "correct_to_wrong_rate",
        "delta_brier_vs_clean",
        "delta_nll_vs_clean",
        "delta_ece_vs_clean",
    ]
    downstream_subject_seed = downstream.groupby(
        ["model", "seed", "subject", "policy"], as_index=False
    ).agg(**{endpoint: (endpoint, "mean") for endpoint in downstream_endpoints})
    downstream_subject_seed.to_csv(
        output_dir / "downstream_subject_seed_units.csv", index=False
    )
    downstream_inference = subject_seed_inference(
        downstream_subject_seed,
        group_columns=["model", "policy"],
        endpoints=downstream_endpoints,
        reps=args.bootstrap_reps,
        seed=args.bootstrap_seed + 30000,
    )
    downstream_inference.to_csv(output_dir / "downstream_inference.csv", index=False)

    decision = decision_table(
        residual_inference,
        matched_inference,
        matched_units,
        residual_units,
    )
    decision.to_csv(output_dir / "claim_decision.csv", index=False)
    write_json(
        output_dir / "analysis_manifest.json",
        {
            "input_dir": str(input_dir),
            "bootstrap_reps": int(args.bootstrap_reps),
            "bootstrap_seed": int(args.bootstrap_seed),
            "mae_match_caliper_sd": float(args.match_caliper_sd),
            "inference_unit": "participant after averaging model seeds and conditions",
            "crossed_bootstrap_factors": ["participant", "model_training_seed"],
            "wilcoxon_alternative": "two-sided",
            "multiplicity": "Benjamini-Hochberg within endpoint and comparator family",
            "stop_rule": "No model or seed extension regardless of result.",
        },
    )
    print(f"wrote final true-target statistics: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
