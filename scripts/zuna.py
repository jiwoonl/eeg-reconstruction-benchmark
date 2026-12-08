#!/usr/bin/env python3
"""Run bounded ZUNA 1.1 seed and PhysioNet sensitivities."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter
from typing import Any

import mne
import numpy as np
import pandas as pd

from benchmark import (
    DEFAULT_OUTPUT_DIR,
    PHYSIONET_HELDOUT,
    metric_frame,
)
from zuna_inference import (
    ZUNA_CONFIG,
    ZUNA_MODEL_REVISION,
    ZUNA_PROTOCOL_SHA256,
    ZUNA_REPO_ID,
    ZUNA_SOURCE_REVISION,
    ZUNA_WEIGHT,
    _position_provenance,
    _read_and_resample,
    load_bundle,
    sha256,
    verify_zuna_source,
    write_json,
)
from pnp.data import BCI_IV_2A_EEG_CHANNELS
from pnp.datasets.npz import load_npz_trials
from zuna_observed import PROTOCOL, sanitize


SEVERITIES = ("moderate", "severe")
SEEDS = (333, 444, 555)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "run", "collect"), required=True)
    parser.add_argument("--dataset", choices=("bci", "physionet"), required=True)
    parser.add_argument("--seed", type=int, default=333)
    parser.add_argument("--subjects", default="")
    parser.add_argument("--max-trials-per-subject", type=int)
    parser.add_argument("--benchmark-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--prepared-dir")
    parser.add_argument("--work-dir")
    parser.add_argument("--gpu-device", default="1")
    parser.add_argument(
        "--position-mode",
        choices=("released", "isotropic_fit"),
        default="released",
        help=(
            "Use released coordinate clamping or isotropically scale the "
            "montage into ZUNA's configured coordinate range"
        ),
    )
    parser.add_argument(
        "--zuna-python",
        default="external/ZUNA/.venv/bin/python",
        help="Python executable from the pinned ZUNA environment",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def dataset_resources(dataset: str) -> tuple[Path, Path, str, tuple[str, ...]]:
    if dataset == "bci":
        return (
            Path("data/processed/bci_iv_2a/trials.npz"),
            Path("data/processed/bci_iv_2a/trials.csv"),
            "full_cohort",
            tuple(BCI_IV_2A_EEG_CHANNELS),
        )
    batch = load_npz_trials("data/processed/physionet_eegmmi/trials.npz")
    return (
        Path("data/processed/physionet_eegmmi/trials.npz"),
        Path("data/processed/physionet_eegmmi/trials.csv"),
        "independent_participant_holdout",
        tuple(batch.channels),
    )


def parse_subjects(text: str, dataset: str) -> tuple[int, ...]:
    if text.strip():
        values = tuple(int(value.strip()) for value in text.split(",") if value.strip())
    elif dataset == "bci":
        values = tuple(range(1, 10))
    else:
        values = tuple(int(value) for value in PHYSIONET_HELDOUT)
    if not values:
        raise ValueError("at least one subject is required")
    return values


def default_prepared_dir(dataset: str) -> Path:
    return Path(f"outputs/zuna_observed_v2/{dataset}/prepared")


def default_work_dir(dataset: str, seed: int) -> Path:
    return Path(f"outputs/zuna_observed_v2/{dataset}/seed_{seed}")


def subject_positions(bundle: dict[str, np.ndarray], subject: int) -> np.ndarray:
    return np.flatnonzero(bundle["score_subjects"].astype(int) == subject)


def reconstruction_path(
    work_dir: Path,
    *,
    dataset: str,
    severity: str,
    subject: int,
) -> Path:
    reconstruction_dir = (
        work_dir / "runs" / severity / "fif" / "full_reconstruction"
    )
    candidates = tuple(
        reconstruction_dir / f"{dataset}_subject_{subject:0{width}d}_raw.fif"
        for width in (3, 2)
    )
    model_path = next((path for path in candidates if path.is_file()), None)
    if model_path is None:
        tried = ", ".join(str(path) for path in candidates)
        raise FileNotFoundError(
            f"ZUNA reconstruction for subject {subject} was not found; tried {tried}"
        )
    return model_path


def zuna_montage(
    channel_names: tuple[str, ...],
    position_mode: str,
) -> tuple[mne.channels.DigMontage, float]:
    montage = mne.channels.make_standard_montage("standard_1020")
    if position_mode == "released":
        return montage, 1.0
    info = mne.create_info(channel_names, sfreq=250.0, ch_types="eeg")
    info.set_montage(montage, on_missing="raise", verbose="ERROR")
    selected = np.asarray([channel["loc"][:3] for channel in info["chs"]])
    configured_extreme = 0.12
    scale = (configured_extreme - 1.0e-6) / float(np.abs(selected).max())
    scaled = {
        name: np.asarray(position, dtype=np.float64) * scale
        for name, position in zip(channel_names, selected, strict=True)
    }
    return mne.channels.make_dig_montage(ch_pos=scaled, coord_frame="head"), scale


def prepare(
    *,
    dataset: str,
    benchmark_dir: Path,
    prepared_dir: Path,
    subjects: tuple[int, ...],
    max_trials_per_subject: int | None,
    position_mode: str,
    overwrite: bool,
) -> None:
    marker = prepared_dir / "PREPARED.json"
    if marker.is_file() and json.loads(marker.read_text()).get("protocol") != PROTOCOL:
        raise RuntimeError("Refusing to reuse or overwrite legacy target-dependent inputs")
    trials_path, _, _, channel_names = dataset_resources(dataset)
    bundle_path = benchmark_dir / "prepared" / dataset / "bundle.npz"
    identity = {"dataset": dataset, "subjects": list(subjects),
                "max_trials_per_subject": max_trials_per_subject,
                "bundle_sha256": sha256(bundle_path), "trials_sha256": sha256(trials_path)}
    if marker.is_file() and not overwrite:
        existing = json.loads(marker.read_text(encoding="utf-8"))
        existing_mode = existing.get("position_mode", "released")
        if existing_mode != position_mode:
            raise RuntimeError(
                f"prepared montage uses {existing_mode}, requested {position_mode}"
            )
        if any(existing.get(key) != value for key, value in identity.items()):
            raise RuntimeError("Prepared trial identities or masks changed; use a fresh directory")
        print(marker.read_text(encoding="utf-8"))
        return
    batch = load_npz_trials(trials_path)
    bundle = load_bundle(benchmark_dir / "prepared" / dataset / "bundle.npz")
    if len(channel_names) != batch.n_channels:
        raise RuntimeError("channel-name mapping does not match stored signals")
    montage, position_scale = zuna_montage(channel_names, position_mode)
    info_check = mne.create_info(channel_names, batch.sampling_rate, "eeg")
    info_check.set_montage(montage, on_missing="raise", verbose="ERROR")
    position_provenance = _position_provenance(channel_names, montage)
    position_provenance["position_mode"] = position_mode
    position_provenance["isotropic_scale_factor"] = position_scale
    if position_mode == "isotropic_fit":
        position_provenance["released_behavior"] = (
            "Sensitivity analysis only: all montage coordinates were scaled "
            "isotropically to fit the configured range before released ZUNA inference."
        )
    records: list[dict[str, object]] = []
    for severity in SEVERITIES:
        input_dir = prepared_dir / severity / "input"
        mask_dir = prepared_dir / severity / "masks"
        input_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)
        condition = f"channel_dropout_{severity}"
        for subject in subjects:
            positions = subject_positions(bundle, subject)
            if max_trials_per_subject is not None:
                positions = positions[:max_trials_per_subject]
            if positions.size == 0:
                raise RuntimeError(f"subject {subject} has no score trials")
            indices = bundle["score_indices"][positions].astype(int)
            signals = batch.signals[indices]
            mask = bundle[f"mask__{condition}"][positions].astype(bool)
            signals = sanitize(signals, mask)
            continuous = signals.transpose(1, 0, 2).reshape(batch.n_channels, -1)
            info = mne.create_info(channel_names, batch.sampling_rate, "eeg")
            raw = mne.io.RawArray(continuous / 1.0e6, info, verbose="ERROR")
            raw.set_montage(montage, on_missing="raise", verbose="ERROR")
            base = f"{dataset}_subject_{subject:03d}"
            fif_path = input_dir / f"{base}_raw.fif"
            raw.save(fif_path, overwrite=True, verbose="ERROR")
            bad_samples = (~mask).transpose(1, 0, 2).reshape(batch.n_channels, -1)
            mask_path = mask_dir / f"{base}_mask.npz"
            np.savez_compressed(
                mask_path,
                mask=bad_samples,
                ch_names=np.asarray(channel_names),
                sfreq=np.asarray(batch.sampling_rate, dtype=np.float32),
                n_times=np.asarray(bad_samples.shape[1], dtype=np.int64),
            )
            records.append(
                {
                    "dataset": dataset,
                    "subject": subject,
                    "severity": severity,
                    "condition": condition,
                    "fif_path": str(fif_path),
                    "mask_path": str(mask_path),
                    "input_sha256": sha256(fif_path),
                    "mask_sha256": sha256(mask_path),
                    "n_trials": len(indices),
                    "n_times": bad_samples.shape[1],
                    "first_trial_index": int(indices[0]),
                    "last_trial_index": int(indices[-1]),
                }
            )
    pd.DataFrame(records).to_csv(prepared_dir / "manifest.csv", index=False)
    write_json(
        marker,
        {
            "created_at_utc": utc_now(),
            "protocol": PROTOCOL,
            **identity,
            "plan_sha256": ZUNA_PROTOCOL_SHA256,
            "dataset": dataset,
            "subjects": list(subjects),
            "max_trials_per_subject": max_trials_per_subject,
            "source_revision": ZUNA_SOURCE_REVISION,
            "model_revision": ZUNA_MODEL_REVISION,
            "sample_steps": 50,
            "segment_seconds": 4.0,
            "highpass_hz": 0.5,
            "position_mode": position_mode,
            "input_sampling_rate": batch.sampling_rate,
            "model_sampling_rate": 256,
            "position_provenance": position_provenance,
        },
    )


def inference_command(
    *,
    prepared_dir: Path,
    output_dir: Path,
    severity: str,
    seed: int,
    gpu_device: str,
    zuna_python: Path,
) -> tuple[list[str], dict[str, str]]:
    repo = Path("external/ZUNA")
    app_dir = (
        repo
        / "src"
        / "zuna"
        / "inference"
        / "AY2l"
        / "lingua"
        / "apps"
        / "AY2latent_bci"
    )
    eeg_eval = app_dir / "eeg_eval.py"
    config = app_dir / "configs" / "config_infer_fif.yaml"
    lingua_root = app_dir.parent.parent
    source = prepared_dir / severity
    target = output_dir / severity
    target.mkdir(parents=True, exist_ok=True)
    tmp = target / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    overrides: dict[str, Any] = {
        "config": config,
        "seed": seed,
        "dump_dir": tmp.absolute(),
        "inference_figures_dir": tmp.absolute(),
        "data.data_dir": (source / "input").absolute(),
        "data.v4_recon_save_fif": "true",
        "data.v4_recon_out_dir": (target / "fif").absolute(),
        "data.v4_segment_sec": 4.0,
        "data.v4_observed_only": "true",
        "data.v4_highpass_hz": 0.5,
        "data.v4_recon_seam_correct": "false",
        "data.v4_montage": "standard_1020",
        "data.v4_use_fif_annotations": "false",
        "data.v4_recon_annotate_infill": "false",
        "data.v4_recon_save_preprocessed": "true",
        "data.v4_bad_token_overlap": 0.0,
        "data.v4_mask_dir": (source / "masks").absolute(),
        "diffusion_cfg": 1.0,
        "diffusion_sample_steps": 50,
    }
    if not zuna_python.is_file():
        raise FileNotFoundError(zuna_python)
    # Preserve the virtual-environment launcher path; resolving its symlink
    # would bypass pyvenv.cfg and silently use the parent conda environment.
    command = [str(zuna_python.absolute()), str(eeg_eval)] + [
        f"{key}={value}" for key, value in overrides.items()
    ]
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(gpu_device)
    environment["WANDB_MODE"] = "disabled"
    environment["ZUNA_HF_REVISION"] = ZUNA_MODEL_REVISION
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(lingua_root), str(app_dir), str(Path("scripts").absolute()), environment.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    for key in [key for key in environment if key.startswith("SLURM_")]:
        del environment[key]
    return command, environment


def run(
    *,
    dataset: str,
    prepared_dir: Path,
    work_dir: Path,
    seed: int,
    subjects: tuple[int, ...],
    gpu_device: str,
    zuna_python: Path,
    overwrite: bool,
) -> None:
    done = work_dir / "runs" / "DONE.json"
    prepared = json.loads((prepared_dir / "PREPARED.json").read_text())
    if (prepared.get("protocol") != PROTOCOL or prepared["subjects"] != list(subjects)
            or prepared["dataset"] != dataset):
        raise RuntimeError("Corrected inference requires matching observed-only inputs")
    if done.is_file() and json.loads(done.read_text()).get("protocol") != PROTOCOL:
        raise RuntimeError("Refusing to reuse legacy inference")
    source_provenance = verify_zuna_source(Path("external/ZUNA"))
    config = {
        "protocol": PROTOCOL, "dataset": dataset, "seed": seed, "subjects": list(subjects),
        "prepared_sha256": sha256(prepared_dir / "PREPARED.json"),
        "manifest_sha256": sha256(prepared_dir / "manifest.csv"),
        "runner_sha256": sha256(Path(__file__)),
        **source_provenance,
    }
    config_path = work_dir / "runs" / "RUN_CONFIG.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise RuntimeError("Inference configuration changed; use a fresh work directory")
    if (done.exists() or any((work_dir / "runs").glob("*/fif/full_reconstruction/*.fif"))) and not config_path.exists():
        raise RuntimeError("Existing inference lacks corrected run configuration")
    write_json(config_path, config)
    for row in pd.read_csv(prepared_dir / "manifest.csv").itertuples():
        if sha256(Path(row.fif_path)) != row.input_sha256 or sha256(Path(row.mask_path)) != row.mask_sha256:
            raise RuntimeError("Prepared input or mask changed after recording")
    if done.is_file() and not overwrite:
        print(done.read_text(encoding="utf-8"))
        return
    started = perf_counter()
    for severity in SEVERITIES:
        output_dir = work_dir / "runs" / severity / "fif" / "full_reconstruction"
        prefix = "bci_subject" if dataset == "bci" else "physionet_subject"
        condition_complete = all(
            any(
                (output_dir / f"{prefix}_{token}_raw.fif").is_file()
                for token in (f"{subject:03d}", f"{subject:02d}")
            )
            for subject in subjects
        )
        if condition_complete and not overwrite:
            print(f"Skipping completed ZUNA condition: {severity}", flush=True)
            continue
        command, environment = inference_command(
            prepared_dir=prepared_dir,
            output_dir=work_dir / "runs",
            severity=severity,
            seed=seed,
            gpu_device=gpu_device,
            zuna_python=zuna_python,
        )
        subprocess.run(command, env=environment, check=True)
    reconstruction_hashes = {}
    for row in pd.read_csv(prepared_dir / "manifest.csv").itertuples():
        output = reconstruction_path(work_dir, dataset=dataset, severity=row.severity, subject=int(row.subject))
        raw = mne.io.read_raw_fif(output, preload=False, verbose="ERROR")
        if raw.info["sfreq"] != 256 or raw.n_times != int(row.n_trials) * 1024:
            raise RuntimeError(f"Incomplete ZUNA inference: {output}")
        reconstruction_hashes[str(output.relative_to(work_dir))] = sha256(output)
    if verify_zuna_source(Path("external/ZUNA")) != source_provenance or sha256(Path(__file__)) != config["runner_sha256"]:
        raise RuntimeError("Inference software changed while the model was running")
    write_json(
        done,
        {
            "completed_at_utc": utc_now(),
            **config,
            "protocol": PROTOCOL,
            "prepared_sha256": sha256(prepared_dir / "PREPARED.json"),
            "subjects": list(subjects),
            **source_provenance,
            "model_revision": ZUNA_MODEL_REVISION,
            "seed": seed,
            "sample_steps": 50,
            "zuna_python": str(zuna_python.absolute()),
            "total_seconds": perf_counter() - started,
            "reconstruction_sha256": reconstruction_hashes,
        },
    )


def collect(
    *,
    dataset: str,
    benchmark_dir: Path,
    prepared_dir: Path,
    work_dir: Path,
    seed: int,
    subjects: tuple[int, ...],
) -> None:
    source_provenance = verify_zuna_source(Path("external/ZUNA"))
    prepared_marker = prepared_dir / "PREPARED.json"
    prepared = json.loads(prepared_marker.read_text(encoding="utf-8"))
    run_marker = work_dir / "runs" / "DONE.json"
    run_done = json.loads(run_marker.read_text())
    if (prepared.get("protocol") != PROTOCOL or run_done.get("protocol") != PROTOCOL
            or run_done.get("prepared_sha256") != sha256(prepared_marker)):
        raise RuntimeError("Refusing to collect unverified or legacy ZUNA inference")
    if any(run_done.get(key) != value for key, value in source_provenance.items()):
        raise RuntimeError("Inference software changed before collection")
    config = json.loads((work_dir / "runs/RUN_CONFIG.json").read_text())
    if (any(run_done.get(key) != value for key, value in config.items())
            or config.get("seed") != seed or config.get("dataset") != dataset
            or config.get("subjects") != list(subjects)
            or config.get("manifest_sha256") != sha256(prepared_dir / "manifest.csv")):
        raise RuntimeError("Requested collection does not match the recorded inference")
    if benchmark_dir.resolve() == DEFAULT_OUTPUT_DIR.resolve():
        raise RuntimeError("Use a separate corrected benchmark directory; preserve legacy results")
    position_mode = str(prepared.get("position_mode", "released"))
    if position_mode == "released":
        model_name = "zuna_1_1"
        training_contract = "released_channel_aware"
        run_name = f"zuna_1_1_released_channel_aware_seed_{seed}"
    else:
        model_name = "zuna_1_1_isotropic_fit"
        training_contract = "released_channel_aware_isotropic_fit"
        run_name = f"zuna_1_1_isotropic_fit_seed_{seed}"
    trials_path, _, evaluation_scope, _ = dataset_resources(dataset)
    if (prepared.get("bundle_sha256") != sha256(benchmark_dir / "prepared" / dataset / "bundle.npz")
            or prepared.get("trials_sha256") != sha256(trials_path)):
        raise RuntimeError("Collection trial identities or masks differ from inference inputs")
    batch = load_npz_trials(trials_path)
    bundle = load_bundle(benchmark_dir / "prepared" / dataset / "bundle.npz")
    frames: list[pd.DataFrame] = []
    arrays: dict[str, np.ndarray] = {}
    for severity in SEVERITIES:
        condition = f"channel_dropout_{severity}"
        restored_all = np.empty(
            (bundle["score_indices"].size, batch.n_channels, batch.n_samples),
            dtype=np.float32,
        )
        included = np.zeros(bundle["score_indices"].size, dtype=bool)
        for subject in subjects:
            positions = subject_positions(bundle, subject)
            model_path = reconstruction_path(
                work_dir,
                dataset=dataset,
                severity=severity,
                subject=subject,
            )
            if run_done.get("reconstruction_sha256", {}).get(str(model_path.relative_to(work_dir))) != sha256(model_path):
                raise RuntimeError("Reconstruction file changed after inference completion")
            values = _read_and_resample(model_path, batch.sampling_rate)
            expected = positions.size * batch.n_samples
            if values.shape != (batch.n_channels, expected) or not np.isfinite(values).all():
                raise RuntimeError(f"Incomplete/nonfinite corrected reconstruction: {model_path}, {values.shape}")
            reconstructed = values.reshape(
                batch.n_channels, positions.size, batch.n_samples
            ).transpose(1, 0, 2)
            target = batch.signals[bundle["score_indices"][positions]]
            mask = bundle[f"mask__{condition}"][positions].astype(bool)
            restored_all[positions] = np.where(mask, target, reconstructed).astype(
                np.float32
            )
            included[positions] = True
        if not included.all():
            missing = np.unique(bundle["score_subjects"][~included]).tolist()
            raise RuntimeError(f"ZUNA output is missing subjects: {missing}")
        target = batch.signals[bundle["score_indices"]]
        mask = bundle[f"mask__{condition}"].astype(bool)
        corrupted = np.where(mask, target, 0.0)
        frame = metric_frame(
            restored=restored_all,
            corrupted=corrupted,
            target=target,
            mask=mask,
            bundle=bundle,
            trial_indices=bundle["score_indices"].astype(int),
            subjects=bundle["score_subjects"].astype(int),
            labels=bundle["score_labels"].astype(int),
            model=model_name,
            seed=seed,
            condition=condition,
            severity=severity,
            training_contract=training_contract,
            evaluation_scope=evaluation_scope,
            corrupted_oas=bundle[f"corrupted_oas__{condition}"],
            artifact_marked=(
                bundle["score_artifact_marked"].astype(bool)
                if "score_artifact_marked" in bundle
                else None
            ),
        )
        if float(frame["dce"].max()) != 0.0:
            raise RuntimeError("ZUNA collection failed hard data consistency")
        frames.append(frame)
        arrays[f"restored__{condition}"] = restored_all
    scope_dir = "full_cohort" if dataset == "bci" else evaluation_scope
    run_dir = (
        benchmark_dir
        / "runs"
        / dataset
        / scope_dir
        / run_name
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(run_dir / "trial_metrics.csv", index=False)
    np.savez_compressed(run_dir / "restored_arrays.npz", **arrays)
    from huggingface_hub import hf_hub_download

    config = Path(
        hf_hub_download(
            repo_id=ZUNA_REPO_ID,
            filename=ZUNA_CONFIG,
            revision=ZUNA_MODEL_REVISION,
        )
    )
    weights = Path(
        hf_hub_download(
            repo_id=ZUNA_REPO_ID,
            filename=ZUNA_WEIGHT,
            revision=ZUNA_MODEL_REVISION,
        )
    )
    run_marker = work_dir / "runs" / "DONE.json"
    run_done = json.loads(run_marker.read_text(encoding="utf-8"))
    provenance = {
        "completed_at_utc": utc_now(),
        "protocol": PROTOCOL,
        "plan_sha256": prepared["plan_sha256"],
        "dataset": dataset,
        "scope": evaluation_scope,
        "model": model_name,
        "training_contract": training_contract,
        "position_mode": position_mode,
        **source_provenance,
        "model_revision": ZUNA_MODEL_REVISION,
        "seed": seed,
        "sample_steps": 50,
        "subjects": list(subjects),
        "n_score_trials": int(bundle["score_indices"].size),
        "prepared_manifest_sha256": sha256(prepared_marker),
        "inference_done_sha256": sha256(run_marker),
        "inference_total_seconds": run_done["total_seconds"],
        "position_provenance": prepared["position_provenance"],
        "config_sha256": sha256(config),
        "weights_sha256": sha256(weights),
        "hard_data_consistency_applied_after_resampling": True,
        "zuna_hybrid_seam_correction_used": False,
    }
    write_json(run_dir / "provenance.json", provenance)
    write_json(run_dir / "DONE.json", {"status": "complete", **provenance})


def main() -> int:
    args = build_parser().parse_args()
    if args.seed not in SEEDS:
        raise ValueError(f"seed must be one of {SEEDS}")
    benchmark_dir = Path(args.benchmark_dir)
    prepared_dir = (
        Path(args.prepared_dir)
        if args.prepared_dir
        else default_prepared_dir(args.dataset)
    )
    work_dir = (
        Path(args.work_dir)
        if args.work_dir
        else default_work_dir(args.dataset, args.seed)
    )
    subjects = parse_subjects(args.subjects, args.dataset)
    if args.stage == "prepare":
        prepare(
            dataset=args.dataset,
            benchmark_dir=benchmark_dir,
            prepared_dir=prepared_dir,
            subjects=subjects,
            max_trials_per_subject=args.max_trials_per_subject,
            position_mode=str(args.position_mode),
            overwrite=bool(args.overwrite),
        )
    elif args.stage == "run":
        run(
            dataset=args.dataset,
            prepared_dir=prepared_dir,
            work_dir=work_dir,
            seed=int(args.seed),
            subjects=subjects,
            gpu_device=str(args.gpu_device),
            zuna_python=Path(args.zuna_python),
            overwrite=bool(args.overwrite),
        )
    else:
        collect(
            dataset=args.dataset,
            benchmark_dir=benchmark_dir,
            prepared_dir=prepared_dir,
            work_dir=work_dir,
            seed=int(args.seed),
            subjects=subjects,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
