#!/usr/bin/env python3
"""Summarize ZUNA inference-seed and PhysioNet reviewer sensitivities."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_stats import (
    bh_adjust,
    bootstrap_mean,
    crossed_bootstrap,
    signed_rank,
)


DEFAULT_BENCHMARK = Path("outputs/pnp_channel_benchmark")
DEFAULT_OUTPUT = Path("outputs/pnp_tnsre_zuna_stats_v1")
EXPECTED_BCI_SEEDS = (333, 444, 555)
ENDPOINTS = (
    "mae_miss",
    "rmse_miss",
    "oas_frobenius_error",
    "oas_log_euclidean_error",
    "oas_airm_error",
    "ledoit_wolf_frobenius_error",
    "ledoit_wolf_log_euclidean_error",
    "ledoit_wolf_airm_error",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", default=str(DEFAULT_BENCHMARK))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--bootstrap-reps", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260816)
    parser.add_argument("--allow-incomplete", action="store_true")
    return parser


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def load_trial_metrics(benchmark: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    paths = [
        benchmark / "runs" / "bci" / "baseline_spherical_spline" / "trial_metrics.csv",
        benchmark
        / "runs"
        / "physionet"
        / "baseline_spherical_spline"
        / "trial_metrics.csv",
    ]
    paths.extend(
        sorted(
            (
                benchmark
                / "runs"
                / "bci"
                / "full_cohort"
            ).glob("zuna_1_1_released_channel_aware_seed_*/trial_metrics.csv")
        )
    )
    paths.extend(
        sorted(
            (
                benchmark
                / "runs"
                / "bci"
                / "full_cohort"
            ).glob("zuna_1_1_isotropic_fit_seed_*/trial_metrics.csv")
        )
    )
    paths.extend(
        sorted(
            (
                benchmark
                / "runs"
                / "physionet"
                / "independent_participant_holdout"
            ).glob("zuna_1_1_released_channel_aware_seed_*/trial_metrics.csv")
        )
    )
    for path in paths:
        if not path.is_file():
            continue
        frame = pd.read_csv(path)
        if "dataset" not in frame:
            frame["dataset"] = "physionet" if "physionet" in path.parts else "bci"
        frames.append(frame)
    if not frames:
        raise FileNotFoundError("no spherical or ZUNA trial metrics found")
    return pd.concat(frames, ignore_index=True)


def participant_units(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame.groupby(
            ["dataset", "model", "seed", "subject", "severity"],
            observed=True,
            as_index=False,
        )[list(ENDPOINTS)]
        .mean()
        .sort_values(["dataset", "model", "seed", "subject", "severity"])
    )


def contrasts(units: pd.DataFrame) -> pd.DataFrame:
    baseline = units.loc[units["model"].eq("spherical_spline")].drop(
        columns=["model", "seed"]
    )
    learned = units.loc[units["model"].eq("zuna_1_1")].copy()
    merged = learned.merge(
        baseline,
        on=["dataset", "subject", "severity"],
        suffixes=("_zuna", "_spherical"),
        validate="many_to_one",
    )
    for endpoint in ENDPOINTS:
        merged[f"delta_{endpoint}"] = (
            merged[f"{endpoint}_zuna"] - merged[f"{endpoint}_spherical"]
        )
    return merged


def inference(
    frame: pd.DataFrame,
    *,
    reps: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    delta_endpoints = tuple(f"delta_{endpoint}" for endpoint in ENDPOINTS)
    for (dataset, severity), group in frame.groupby(
        ["dataset", "severity"], observed=True, sort=True
    ):
        seeds = sorted(group["seed"].unique().tolist())
        for endpoint in delta_endpoints:
            subject_values = group.groupby("subject", observed=True)[endpoint].mean()
            mean, low, high = bootstrap_mean(
                subject_values.to_numpy(float), reps=reps, rng=rng
            )
            if len(seeds) > 1:
                crossed_mean, crossed_low, crossed_high = crossed_bootstrap(
                    group[["subject", "seed", endpoint]],
                    endpoint,
                    reps=reps,
                    rng=rng,
                )
            else:
                crossed_mean, crossed_low, crossed_high = mean, low, high
            rows.append(
                {
                    "dataset": dataset,
                    "severity": severity,
                    "endpoint": endpoint.removeprefix("delta_"),
                    "contrast": "zuna_1_1_minus_spherical_spline",
                    "participant_mean": mean,
                    "participant_ci95_low": low,
                    "participant_ci95_high": high,
                    "crossed_mean": crossed_mean,
                    "crossed_ci95_low": crossed_low,
                    "crossed_ci95_high": crossed_high,
                    "n_participants": int(subject_values.size),
                    "n_seeds": len(seeds),
                    "positive_participants": int((subject_values > 0).sum()),
                    "negative_participants": int((subject_values < 0).sum()),
                    "wilcoxon_p_two_sided": signed_rank(subject_values.to_numpy(float)),
                }
            )
    result = pd.DataFrame(rows)
    result["wilcoxon_q_bh"] = np.nan
    for dataset, indices in result.groupby("dataset", observed=True).groups.items():
        del dataset
        result.loc[indices, "wilcoxon_q_bh"] = bh_adjust(
            result.loc[indices, "wilcoxon_p_two_sided"]
        )
    return result


def seed_inference(
    frame: pd.DataFrame,
    *,
    reps: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    bci = frame.loc[frame["dataset"].eq("bci")]
    for (seed, severity), group in bci.groupby(
        ["seed", "severity"], observed=True, sort=True
    ):
        for endpoint in ENDPOINTS:
            values = group[f"delta_{endpoint}"].to_numpy(float)
            mean, low, high = bootstrap_mean(values, reps=reps, rng=rng)
            rows.append(
                {
                    "seed": int(seed),
                    "severity": severity,
                    "endpoint": endpoint,
                    "participant_mean": mean,
                    "participant_ci95_low": low,
                    "participant_ci95_high": high,
                    "n_participants": len(values),
                    "positive_participants": int((values > 0).sum()),
                    "negative_participants": int((values < 0).sum()),
                    "wilcoxon_p_two_sided": signed_rank(values),
                }
            )
    return pd.DataFrame(rows)


def position_contrasts(units: pd.DataFrame) -> pd.DataFrame:
    keys = ["dataset", "subject", "severity"]
    bci = units.loc[units["dataset"].eq("bci")]
    spherical = bci.loc[bci["model"].eq("spherical_spline")].drop(
        columns=["model", "seed"]
    )
    released = bci.loc[
        bci["model"].eq("zuna_1_1") & bci["seed"].eq(333)
    ].drop(columns=["model", "seed"])
    scaled = bci.loc[bci["model"].eq("zuna_1_1_isotropic_fit")].copy()
    if scaled.empty:
        return pd.DataFrame()
    merged = scaled.merge(
        released,
        on=keys,
        suffixes=("_isotropic", "_released"),
        validate="one_to_one",
    ).merge(
        spherical,
        on=keys,
        validate="one_to_one",
    )
    for endpoint in ENDPOINTS:
        merged[f"delta_isotropic_minus_released_{endpoint}"] = (
            merged[f"{endpoint}_isotropic"] - merged[f"{endpoint}_released"]
        )
        merged[f"delta_isotropic_minus_spherical_{endpoint}"] = (
            merged[f"{endpoint}_isotropic"] - merged[endpoint]
        )
    return merged


def position_inference(
    frame: pd.DataFrame,
    *,
    reps: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    if frame.empty:
        return pd.DataFrame()
    for severity, group in frame.groupby("severity", observed=True, sort=True):
        for comparison in ("isotropic_minus_released", "isotropic_minus_spherical"):
            for endpoint in ENDPOINTS:
                values = group[f"delta_{comparison}_{endpoint}"].to_numpy(float)
                mean, low, high = bootstrap_mean(values, reps=reps, rng=rng)
                rows.append(
                    {
                        "severity": severity,
                        "comparison": comparison,
                        "endpoint": endpoint,
                        "participant_mean": mean,
                        "participant_ci95_low": low,
                        "participant_ci95_high": high,
                        "n_participants": len(values),
                        "positive_participants": int((values > 0).sum()),
                        "negative_participants": int((values < 0).sum()),
                        "wilcoxon_p_two_sided": signed_rank(values),
                    }
                )
    result = pd.DataFrame(rows)
    result["wilcoxon_q_bh"] = bh_adjust(result["wilcoxon_p_two_sided"])
    return result


def main() -> int:
    args = build_parser().parse_args()
    benchmark = Path(args.benchmark_dir)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    trials = load_trial_metrics(benchmark)
    units = participant_units(trials)
    paired = contrasts(units)
    observed_bci_seeds = sorted(
        paired.loc[paired["dataset"].eq("bci"), "seed"].unique().astype(int).tolist()
    )
    has_physionet = bool(paired["dataset"].eq("physionet").any())
    if not args.allow_incomplete:
        if observed_bci_seeds != list(EXPECTED_BCI_SEEDS):
            raise RuntimeError(
                f"expected BCI ZUNA seeds {EXPECTED_BCI_SEEDS}, observed {observed_bci_seeds}"
            )
        if not has_physionet:
            raise RuntimeError("PhysioNet ZUNA result is missing")
    rng = np.random.default_rng(args.bootstrap_seed)
    summary = inference(paired, reps=args.bootstrap_reps, rng=rng)
    by_seed = seed_inference(paired, reps=args.bootstrap_reps, rng=rng)
    position_units = position_contrasts(units)
    if not args.allow_incomplete and position_units.empty:
        raise RuntimeError("isotropic-fit ZUNA sensitivity is missing")
    position_summary = position_inference(
        position_units, reps=args.bootstrap_reps, rng=rng
    )
    units.to_csv(output / "zuna_participant_seed_units.csv", index=False)
    paired.to_csv(output / "zuna_contrast_participant_seed_units.csv", index=False)
    summary.to_csv(output / "zuna_inference.csv", index=False)
    by_seed.to_csv(output / "zuna_seed_inference.csv", index=False)
    position_units.to_csv(output / "zuna_position_participant_units.csv", index=False)
    position_summary.to_csv(output / "zuna_position_inference.csv", index=False)
    write_json(
        output / "DONE.json",
        {
            "completed_at_utc": utc_now(),
            "status": "complete" if observed_bci_seeds == list(EXPECTED_BCI_SEEDS) and has_physionet else "incomplete",
            "bci_seeds": observed_bci_seeds,
            "has_physionet": has_physionet,
            "has_isotropic_fit": not position_units.empty,
            "bootstrap_reps": args.bootstrap_reps,
            "bootstrap_seed": args.bootstrap_seed,
            "n_participant_seed_contrasts": len(paired),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
