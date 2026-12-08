"""Describe selection margins and held-out ranks without refitting or new tests."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def fold_diagnostic(grid, subject, selected):
    if grid.index.has_duplicates or grid.columns.has_duplicates:
        raise ValueError("Duplicate participant or method")
    values = grid.to_numpy(float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Expected complete finite prediction-change proportions")
    if len(grid) < 3 or grid.shape[1] < 2:
        raise ValueError("Need selection participants and multiple methods")
    means = grid.drop(index=subject).mean().sort_values()
    if not np.isclose(means[selected], means.iloc[0], rtol=0, atol=1e-12):
        raise ValueError("Recorded selection is not a minimum on selection participants")
    heldout = grid.loc[subject]
    return {
        "selection_gap_pp": 100 * float(means.iloc[1] - means.iloc[0]),
        "selection_mean_pp": 100 * float(means[selected]),
        "heldout_rate_pp": 100 * float(heldout[selected]),
        "heldout_rank": int(heldout.round(12).rank(method="min")[selected]),
        "heldout_rank_max": int(heldout.round(12).rank(method="max")[selected]),
    }


def diagnose(root):
    rows, cohort = [], []
    for dataset in ("bci", "physionet"):
        base = root / f"pnp_tnsre_{dataset}_selection_v1" / "statistics"
        selections = pd.read_csv(base / "selection_units.csv")
        selections = selections.loc[selections.selection_criterion.eq("prediction_change")]
        if dataset == "bci":
            local = pd.read_csv(base / "participant_seed_units.csv").groupby(
                ["outer_heldout_subject", "model", "subject", "severity"], as_index=False
            ).prediction_flip_rate.mean()
            fixed = pd.read_csv(base / "fixed_comparator_units.csv")
        else:
            frame = pd.read_csv(base / "participant_units.csv")
            for (severity, model), group in frame.groupby(["severity", "model"]):
                cohort.append(dict(dataset=dataset, severity=severity, model=model,
                    cohort_mean_pp=100 * group.prediction_flip_rate.mean()))
        for row in selections.itertuples():
            if dataset == "bci":
                frame = pd.concat([
                    local.loc[local.outer_heldout_subject.eq(row.outer_heldout_subject)], fixed
                ], ignore_index=True)
            grid = frame.loc[frame.severity.eq(row.severity)].pivot(
                index="subject", columns="model", values="prediction_flip_rate")
            expected_n = 9 if dataset == "bci" else 30
            assert grid.shape == (expected_n, 5)
            result = fold_diagnostic(grid, row.outer_heldout_subject, row.selected_model)
            np.testing.assert_allclose(result["heldout_rate_pp"],
                100 * row.heldout_prediction_flip_rate, rtol=0, atol=1e-10)
            np.testing.assert_allclose(result["selection_mean_pp"],
                100 * row.selection_mean, rtol=0, atol=1e-10)
            rows.append(dict(dataset=dataset, severity=row.severity,
                subject=row.outer_heldout_subject, selected_model=row.selected_model, **result))
    units = pd.DataFrame(rows)
    assert not units.duplicated(["dataset", "severity", "subject"]).any()
    summary = []
    for (dataset, severity), group in units.groupby(["dataset", "severity"], sort=False):
        summary.append(dict(dataset=dataset, severity=severity, participants=len(group),
            median_gap_pp=group.selection_gap_pp.median(),
            min_gap_pp=group.selection_gap_pp.min(), max_gap_pp=group.selection_gap_pp.max(),
            policy_mean_pp=group.heldout_rate_pp.mean(),
            tied_rank_count=int(group.heldout_rank.ne(group.heldout_rank_max).sum()),
            **{f"rank_{rank}_count": int(group.heldout_rank.eq(rank).sum()) for rank in range(1, 6)}))
    return units, pd.DataFrame(summary), pd.DataFrame(cohort)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, frame in zip(("units", "summary", "cohort"), diagnose(args.root)):
        frame.to_csv(args.output / f"selection_{name}.csv", index=False)
        if name == "summary":
            print(frame.to_string(index=False))
