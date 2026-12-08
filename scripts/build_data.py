#!/usr/bin/env python3
"""Generate no-retraining TNSRE reporting tables from locked V4 artifacts."""

from __future__ import annotations

import argparse
import gc
import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd

from pnp.covariance_geometry import (
    covariance_conditioning,
    regularized_covariances,
)
from pnp.datasets.npz import load_npz_trials


ROOT = Path(__file__).resolve().parents[1]
V4 = ROOT / "outputs" / "pnp_channel_benchmark"
DEFAULT_OUTPUT = V4 / "tnsre_augmentation"
ENDPOINTS = ("mae_miss", "rmse_miss", "oas_frobenius_error")
LOCAL_MODELS = ("ddpm_hdc", "mcfm_hdc", "saits")
SEVERITIES = ("moderate", "severe")


def percentile_interval(
    values: np.ndarray,
    *,
    rng: np.random.Generator,
    replicates: int,
) -> tuple[float, float]:
    data = np.asarray(values, dtype=np.float64)
    if data.ndim != 1 or not len(data):
        raise ValueError("bootstrap values must be a nonempty vector")
    draws = rng.integers(0, len(data), size=(replicates, len(data)))
    means = data[draws].mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def selected_absolute_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    bci = frame.loc[
        frame["dataset"].eq("bci")
        & frame["evaluation_scope"].eq("full_cohort")
        & (
            frame["training_contract"].eq("channel_mask")
            | frame["model"].eq("spherical_spline")
            | frame["model"].eq("zuna_1_1")
        )
    ].copy()
    physionet = frame.loc[
        frame["dataset"].eq("physionet")
        & (
            (
                frame["evaluation_scope"].eq("independent_participant_holdout")
                & frame["training_contract"].eq("channel_mask")
            )
            | frame["model"].eq("spherical_spline")
        )
    ].copy()
    physionet["evaluation_scope"] = "independent_participant_holdout"
    return pd.concat([bci, physionet], ignore_index=True)


def write_absolute_tables(output: Path, *, replicates: int) -> None:
    frame = pd.read_csv(V4 / "statistics" / "all_trial_metrics.csv")
    selected = selected_absolute_metrics(frame)
    units = (
        selected.groupby(
            [
                "dataset",
                "evaluation_scope",
                "model",
                "seed",
                "subject",
                "severity",
            ],
            observed=True,
            as_index=False,
        )[list(ENDPOINTS)]
        .mean()
        .groupby(
            ["dataset", "evaluation_scope", "model", "subject", "severity"],
            observed=True,
            as_index=False,
        )[list(ENDPOINTS)]
        .mean()
    )
    units.to_csv(output / "absolute_endpoint_participant_units.csv", index=False)

    rng = np.random.default_rng(20260811)
    rows: list[dict[str, object]] = []
    for keys, group in units.groupby(
        ["dataset", "evaluation_scope", "model", "severity"],
        observed=True,
        sort=True,
    ):
        dataset, scope, model, severity = keys
        for endpoint in ENDPOINTS:
            values = group[endpoint].to_numpy(dtype=np.float64)
            low, high = percentile_interval(values, rng=rng, replicates=replicates)
            rows.append(
                {
                    "dataset": dataset,
                    "evaluation_scope": scope,
                    "model": model,
                    "severity": severity,
                    "endpoint": endpoint,
                    "participant_mean": values.mean(),
                    "participant_ci95_low": low,
                    "participant_ci95_high": high,
                    "n_participants": len(values),
                }
            )
    summary = pd.DataFrame(rows)
    baseline = summary.loc[summary["model"].eq("spherical_spline")][
        [
            "dataset",
            "evaluation_scope",
            "severity",
            "endpoint",
            "participant_mean",
        ]
    ].rename(columns={"participant_mean": "spherical_mean"})
    summary = summary.merge(
        baseline,
        on=["dataset", "evaluation_scope", "severity", "endpoint"],
        how="left",
        validate="many_to_one",
    )
    summary["relative_change_vs_spherical_pct"] = 100.0 * (
        summary["participant_mean"] / summary["spherical_mean"] - 1.0
    )
    summary.to_csv(output / "absolute_endpoint_summary.csv", index=False)


def mask_digest(mask: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(mask, dtype=np.uint8)).hexdigest()


def write_mask_audit(output: Path) -> None:
    summaries: list[dict[str, object]] = []
    frequencies: list[dict[str, object]] = []
    dataset_paths = {
        "bci": ROOT / "data" / "processed" / "bci_iv_2a" / "trials.npz",
        "physionet": ROOT / "data" / "processed" / "physionet_eegmmi" / "trials.npz",
    }
    for dataset, trials_path in dataset_paths.items():
        batch = load_npz_trials(trials_path)
        bundle_path = V4 / "prepared" / dataset / "bundle.npz"
        with np.load(bundle_path, allow_pickle=False) as bundle:
            trial_indices = np.asarray(bundle["score_indices"], dtype=int)
            for severity in SEVERITIES:
                mask = np.asarray(
                    bundle[f"mask__channel_dropout_{severity}"], dtype=bool
                )
                dropped = ~mask[:, :, 0]
                if not np.all(mask == mask[:, :, :1]):
                    raise AssertionError("channel mask changed within a trial")
                distinct = np.unique(np.packbits(dropped, axis=1), axis=0).shape[0]
                count = dropped.sum(axis=0)
                n_drop = int(dropped.sum(axis=1)[0])
                if not np.all(dropped.sum(axis=1) == n_drop):
                    raise AssertionError("dropout count varies within a severity")
                expected = len(dropped) * n_drop / dropped.shape[1]
                summaries.append(
                    {
                        "dataset": dataset,
                        "severity": severity,
                        "mask_seed": 20260719,
                        "n_trials": len(dropped),
                        "n_channels": dropped.shape[1],
                        "drop_channels": n_drop,
                        "possible_channel_subsets": math.comb(dropped.shape[1], n_drop),
                        "distinct_channel_subsets": distinct,
                        "minimum_channel_exposures": int(count.min()),
                        "maximum_channel_exposures": int(count.max()),
                        "expected_channel_exposures": expected,
                        "exposure_coefficient_of_variation": float(
                            count.std(ddof=0) / count.mean()
                        ),
                        "mask_sha256": mask_digest(mask),
                    }
                )
                for channel_index, (channel, exposure) in enumerate(
                    zip(batch.channels, count, strict=True)
                ):
                    frequencies.append(
                        {
                            "dataset": dataset,
                            "severity": severity,
                            "channel_index": channel_index,
                            "channel": channel,
                            "missing_exposures": int(exposure),
                            "missing_fraction": float(exposure / len(dropped)),
                        }
                    )
                if len(trial_indices) != len(dropped):
                    raise AssertionError("trial and mask counts differ")
    pd.DataFrame(summaries).to_csv(output / "mask_sampling_summary.csv", index=False)
    pd.DataFrame(frequencies).to_csv(
        output / "mask_channel_frequencies.csv", index=False
    )


def last_window_slope(frame: pd.DataFrame, window: int = 10) -> float:
    values = frame.tail(window)
    x = values["epoch"].to_numpy(dtype=np.float64)
    y = values["loss"].to_numpy(dtype=np.float64)
    centered = x - x.mean()
    denominator = np.sum(centered * centered)
    return float(np.sum(centered * (y - y.mean())) / denominator)


def write_training_history(output: Path) -> None:
    root = V4 / "runs" / "bci" / "full_cohort"
    curves: list[pd.DataFrame] = []
    summaries: list[dict[str, object]] = []
    for path in sorted(root.glob("*_mask_seed_*/fit_history.csv")):
        name = path.parent.name
        if name.startswith("ddpm_hdc_"):
            model = "ddpm_hdc"
        elif name.startswith("mcfm_hdc_"):
            model = "mcfm_hdc"
        elif name.startswith("saits_"):
            model = "saits"
        else:
            continue
        contract = "channel_mask" if "_channel_mask_" in name else "point_mask"
        seed = int(name.rsplit("_", 1)[1])
        frame = pd.read_csv(path)
        frame = frame.loc[frame["phase"].eq("target")].copy()
        frame["model"] = model
        frame["training_contract"] = contract
        frame["seed"] = seed
        frame["normalized_loss"] = frame["loss"] / frame["loss"].iloc[0]
        curves.append(frame)
        summaries.append(
            {
                "model": model,
                "training_contract": contract,
                "seed": seed,
                "epochs": len(frame),
                "initial_training_loss": frame["loss"].iloc[0],
                "final_training_loss": frame["loss"].iloc[-1],
                "minimum_training_loss": frame["loss"].min(),
                "minimum_loss_epoch": int(frame.loc[frame["loss"].idxmin(), "epoch"]),
                "final_to_initial_ratio": (
                    frame["loss"].iloc[-1] / frame["loss"].iloc[0]
                ),
                "last_10_epoch_slope": last_window_slope(frame),
            }
        )
    pd.concat(curves, ignore_index=True).to_csv(
        output / "training_loss_curves.csv", index=False
    )
    pd.DataFrame(summaries).to_csv(
        output / "training_convergence_summary.csv", index=False
    )


def covariance_diagnostics(signals: np.ndarray, estimator: str) -> dict[str, np.ndarray]:
    diagnostics = {
        "minimum_eigenvalue": [],
        "condition_number": [],
        "numerical_rank": [],
    }
    for start in range(0, len(signals), 128):
        covariance = regularized_covariances(
            signals[start : start + 128], estimator=estimator
        )
        current = covariance_conditioning(covariance)
        for key in diagnostics:
            diagnostics[key].append(current[key])
    return {key: np.concatenate(parts) for key, parts in diagnostics.items()}


def conditioning_run_paths() -> dict[str, list[Path]]:
    full = V4 / "runs" / "bci" / "full_cohort"
    paths = {
        "spherical_spline": [
            V4 / "runs" / "bci" / "baseline_spherical_spline" / "restored_arrays.npz"
        ],
        "zuna_1_1": [
            full / "zuna_1_1_released_channel_aware_seed_333" / "restored_arrays.npz"
        ],
    }
    for model in LOCAL_MODELS:
        paths[model] = [
            full / f"{model}_channel_mask_seed_{seed}" / "restored_arrays.npz"
            for seed in (20260512, 20260522, 20260601)
        ]
    return paths


def write_conditioning_audit(output: Path) -> None:
    bundle_path = V4 / "prepared" / "bci" / "bundle.npz"
    with np.load(bundle_path, allow_pickle=False) as bundle:
        trial_indices = np.asarray(bundle["score_indices"], dtype=int)
        subjects = np.asarray(bundle["score_subjects"], dtype=int)
        target = {
            "oas": np.asarray(bundle["target_oas"]),
            "ledoit_wolf": np.asarray(bundle["target_ledoit_wolf"]),
        }

    rows: list[pd.DataFrame] = []
    for estimator, covariance in target.items():
        diagnostics = covariance_conditioning(covariance)
        rows.append(
            pd.DataFrame(
                {
                    "trial_index": trial_indices,
                    "subject": subjects,
                    "model": "target",
                    "severity": "target",
                    "estimator": estimator,
                    **diagnostics,
                }
            )
        )

    for model, paths in conditioning_run_paths().items():
        by_severity: dict[str, dict[str, list[dict[str, np.ndarray]]]] = {
            severity: {"oas": [], "ledoit_wolf": []} for severity in SEVERITIES
        }
        for path in paths:
            print(f"conditioning: {path.relative_to(ROOT)}", flush=True)
            with np.load(path, allow_pickle=False) as archive:
                for severity in SEVERITIES:
                    signals = np.asarray(
                        archive[f"restored__channel_dropout_{severity}"]
                    )
                    for estimator in ("oas", "ledoit_wolf"):
                        by_severity[severity][estimator].append(
                            covariance_diagnostics(signals, estimator)
                        )
                    del signals
            gc.collect()
        for severity in SEVERITIES:
            for estimator in ("oas", "ledoit_wolf"):
                diagnostics = {
                    key: np.mean(
                        np.stack(
                            [item[key] for item in by_severity[severity][estimator]],
                            axis=0,
                        ),
                        axis=0,
                    )
                    for key in (
                        "minimum_eigenvalue",
                        "condition_number",
                        "numerical_rank",
                    )
                }
                rows.append(
                    pd.DataFrame(
                        {
                            "trial_index": trial_indices,
                            "subject": subjects,
                            "model": model,
                            "severity": severity,
                            "estimator": estimator,
                            **diagnostics,
                        }
                    )
                )

    trial = pd.concat(rows, ignore_index=True)
    trial.to_csv(output / "covariance_conditioning_trials.csv", index=False)
    summary_rows: list[dict[str, object]] = []
    for keys, group in trial.groupby(
        ["model", "severity", "estimator"], observed=True, sort=True
    ):
        model, severity, estimator = keys
        minimum = group["minimum_eigenvalue"].to_numpy(dtype=np.float64)
        condition = group["condition_number"].to_numpy(dtype=np.float64)
        rank = group["numerical_rank"].to_numpy(dtype=np.float64)
        expected_rank = 22
        summary_rows.append(
            {
                "model": model,
                "severity": severity,
                "estimator": estimator,
                "n_trials": len(group),
                "minimum_eigenvalue_median": np.median(minimum),
                "minimum_eigenvalue_q25": np.quantile(minimum, 0.25),
                "minimum_eigenvalue_q75": np.quantile(minimum, 0.75),
                "condition_number_median": np.median(condition),
                "condition_number_q25": np.quantile(condition, 0.25),
                "condition_number_q75": np.quantile(condition, 0.75),
                "finite_condition_fraction": np.isfinite(condition).mean(),
                "full_rank_fraction": np.mean(rank >= expected_rank),
            }
        )
    pd.DataFrame(summary_rows).to_csv(
        output / "covariance_conditioning_summary.csv", index=False
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bootstrap-replicates", type=int, default=10_000)
    parser.add_argument("--skip-conditioning", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_absolute_tables(output, replicates=args.bootstrap_replicates)
    write_mask_audit(output)
    write_training_history(output)
    if not args.skip_conditioning:
        write_conditioning_audit(output)
    print(f"wrote TNSRE augmentation tables: {output}")


if __name__ == "__main__":
    main()
