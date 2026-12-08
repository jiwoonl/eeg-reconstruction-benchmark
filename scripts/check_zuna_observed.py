"""Check the actual ZUNA loader and GPU outputs under hidden-target changes."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import mne
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "external/ZUNA/src/zuna/inference/AY2l/lingua/apps/AY2latent_bci"


def equal_finite(actual, expected):
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise AssertionError("Nonfinite regression output cannot pass invariance")
    np.testing.assert_array_equal(actual, expected)


def loader_check(source, destination):
    sys.path[:0] = [str(APP), str(APP.parent.parent)]
    from eeg_data import BCIDatasetArgs, EEGDataset_v4
    from omegaconf import OmegaConf

    config = OmegaConf.merge(OmegaConf.structured(BCIDatasetArgs),
                             OmegaConf.load(APP / "configs/config_infer_fif.yaml").data)
    config.data_dir = str(source / "input")
    config.v4_mask_dir = str(source / "masks")
    config.v4_observed_only = True
    config.v4_segment_sec = 4.0
    config.v4_use_fif_annotations = False
    config.v4_highpass_hz = 0.5
    config.v4_recon_save_preprocessed = False
    values = {}
    n = 0
    for batch in EEGDataset_v4(OmegaConf.to_object(config)):
        for segment in batch:
            for key in ("eeg_signal", "seg_mean", "seg_std", "avg_ref_offset", "token_dropout"):
                values[f"{n}_{key}"] = segment[key].numpy()
            n += 1
    if n != 2:
        raise RuntimeError(f"Expected two full trials, got {n}")
    np.savez_compressed(destination, **values)


def check(root, gpu):
    from zuna import prepare, inference_command
    from zuna_inference import ZUNA_PROTOCOL_SHA256, verify_zuna_source, sha256, write_json
    from zuna_observed import PROTOCOL

    provenance = verify_zuna_source(ROOT / "external/ZUNA")
    records = []
    for dataset, subject in (("bci", 1), ("physionet", 2)):
        base = root / dataset / "zero"
        prepare(dataset=dataset, benchmark_dir=ROOT / "outputs/pnp_channel_benchmark",
                prepared_dir=base, subjects=(subject,), max_trials_per_subject=2,
                position_mode="released", overwrite=False)
        rng = np.random.default_rng(20260904)
        for variant in ("random", "nonfinite"):
            destination = root / dataset / variant
            if destination.exists():
                raise FileExistsError(f"Use a fresh check directory: {destination}")
            shutil.copytree(base, destination)
            for severity in ("moderate", "severe"):
                for path in (destination / severity / "input").glob("*.fif"):
                    raw = mne.io.read_raw_fif(path, preload=True, verbose="ERROR")
                    name = path.stem.replace("_raw", "")
                    with np.load(destination / severity / "masks" / f"{name}_mask.npz") as z:
                        hidden = z["mask"]
                    midpoint = raw.n_times // 2
                    if np.array_equal(hidden[:, :midpoint], hidden[:, midpoint:]):
                        raise AssertionError("Regression trials must have different channel masks")
                    original_observed = raw.get_data()[~hidden].copy()
                    raw._data[hidden] = (rng.normal(0, 1e6, hidden.sum())
                                         if variant == "random" else np.nan)
                    equal_finite(raw.get_data()[~hidden], original_observed)
                    raw.save(path, overwrite=True, verbose="ERROR")
        for severity in ("moderate", "severe"):
            arrays = []
            for variant in ("zero", "random", "nonfinite"):
                source = root / dataset / variant
                target = source / severity / "loader.npz"
                command, env = inference_command(prepared_dir=source,
                    output_dir=source / "gpu", severity=severity, seed=333,
                    gpu_device=gpu, zuna_python=ROOT / "external/ZUNA/.venv/bin/python")
                with (source / severity / "loader.log").open("w") as log:
                    subprocess.run([command[0], str(Path(__file__).resolve()), "--loader",
                                    str(source / severity), str(target)],
                                   env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
                with np.load(target) as z:
                    arrays.append({k: z[k] for k in z.files})
            for changed in arrays[1:]:
                assert changed.keys() == arrays[0].keys()
                for key in changed:
                    equal_finite(changed[key], arrays[0][key])
            outputs = []
            for variant in ("zero", "random", "nonfinite"):
                source = root / dataset / variant
                command, env = inference_command(prepared_dir=source,
                    output_dir=source / "gpu", severity=severity, seed=333,
                    gpu_device=gpu, zuna_python=ROOT / "external/ZUNA/.venv/bin/python")
                with (source / severity / "gpu.log").open("w") as log:
                    subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
                paths = list((source / "gpu" / severity / "fif/full_reconstruction").glob("*.fif"))
                if len(paths) != 1:
                    raise RuntimeError("GPU run did not produce exactly one complete file")
                raw = mne.io.read_raw_fif(paths[0], preload=True, verbose="ERROR")
                if raw.n_times != 2048:
                    raise RuntimeError("GPU output does not contain both complete trials")
                original_path = next((base / severity / "input").glob("*.fif"))
                original_raw = mne.io.read_raw_fif(original_path, preload=True, verbose="ERROR")
                raw.resample(original_raw.info["sfreq"], verbose="ERROR")
                values = raw.get_data()
                if not np.isfinite(values).all():
                    raise AssertionError("Nonfinite GPU reconstruction")
                original = original_raw.get_data()
                mask_path = next((base / severity / "masks").glob("*.npz"))
                with np.load(mask_path) as z:
                    hidden = z["mask"]
                restored = np.where(hidden, values, original)
                equal_finite(restored[~hidden], original[~hidden])
                outputs.append(restored)
            for changed in outputs[1:]:
                equal_finite(changed, outputs[0])
            records.append({"dataset": dataset, "severity": severity,
                            "trials": 2, "loader_exact": True, "gpu_exact": True,
                            "random_and_nonfinite_gpu": True, "observed_projection_exact": True,
                            "max_output_difference_v": float(np.abs(outputs[0] - outputs[1]).max())})
            print(json.dumps(records[-1]), flush=True)
    write_json(root / "PASS.json", {"protocol": PROTOCOL, **provenance,
               "plan_sha256": ZUNA_PROTOCOL_SHA256,
               "check_script_sha256": sha256(Path(__file__)),
               "cases": records})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loader", nargs=2, type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/zuna_observed_v2/check"))
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()
    if args.loader:
        loader_check(*args.loader)
    else:
        check(args.output.resolve(), args.gpu)
