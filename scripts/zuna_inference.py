"""Pinned ZUNA metadata and helpers for observed-only inference."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

import mne
import numpy as np


ZUNA_PROTOCOL_SHA256 = "f2dddc9716dbe4c72296a776b3deb89fb71243f2ec1a3a414f3647b9b0289e1c"
ZUNA_SOURCE_REVISION = "e34f310c5fe6526b4e9f528d5a17bfe0384abc53"
ZUNA_MODEL_REVISION = "f90ed245d8ba8b678174d26b8a17b9566b07311f"
ZUNA_REPO_ID = "Zyphra/ZUNA1.1"
ZUNA_WEIGHT = "model-00001-of-00001.safetensors"
ZUNA_CONFIG = "config.json"
ZUNA_POSITION_EXTREME_METERS = 0.12
ZUNA_PATCH_PATH = Path("third_party/patches/zuna_hf_revision.patch")
ZUNA_OBSERVED_PATCH = Path("third_party/patches/zuna_observed.patch")


def write_json(path: Path, payload: Any) -> None:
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


def verify_zuna_source(repo: Path) -> dict[str, str]:
    actual_revision = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if actual_revision != ZUNA_SOURCE_REVISION:
        raise RuntimeError(
            f"ZUNA source revision mismatch: {actual_revision}"
        )
    expected_patch = ZUNA_PATCH_PATH.read_bytes()
    actual_patch = subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "diff",
            "--",
            "src/zuna/inference/AY2l/lingua/apps/AY2latent_bci/eeg_eval.py",
        ],
        check=True,
        capture_output=True,
    ).stdout
    if actual_patch != expected_patch:
        raise RuntimeError("ZUNA local patch does not match the pinned patch")
    observed_patch = subprocess.check_output([
        "git", "-C", str(repo), "diff", "--",
        "src/zuna/inference/AY2l/lingua/apps/AY2latent_bci/eeg_data.py",
    ])
    if observed_patch != ZUNA_OBSERVED_PATCH.read_bytes():
        raise RuntimeError("ZUNA observed-only patch does not match the pinned patch")
    return {
        "source_revision": actual_revision,
        "source_patch": str(ZUNA_PATCH_PATH),
        "source_patch_sha256": sha256(ZUNA_PATCH_PATH),
        "observed_patch_sha256": sha256(ZUNA_OBSERVED_PATCH),
        "observed_helper_sha256": sha256(Path("scripts/zuna_observed.py")),
    }


def load_bundle(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {key: np.asarray(archive[key]) for key in archive.files}


def _position_provenance(
    channel_names: tuple[str, ...],
    montage: mne.channels.DigMontage,
) -> dict[str, Any]:
    info = mne.create_info(list(channel_names), sfreq=250.0, ch_types="eeg")
    info.set_montage(montage, on_missing="raise", verbose="ERROR")
    coordinates = np.asarray([channel["loc"][:3] for channel in info["chs"]])
    outside = np.abs(coordinates) > ZUNA_POSITION_EXTREME_METERS
    affected = [
        name
        for name, row in zip(channel_names, outside, strict=True)
        if bool(row.any())
    ]
    return {
        "configured_xyz_extreme_m": ZUNA_POSITION_EXTREME_METERS,
        "coordinate_min_m": coordinates.min(axis=0).tolist(),
        "coordinate_max_m": coordinates.max(axis=0).tolist(),
        "n_coordinate_elements_outside_configured_range": int(outside.sum()),
        "n_channels_outside_configured_range": len(affected),
        "channels_outside_configured_range": affected,
        "released_behavior": (
            "ZUNA warns and clamps discretized coordinates to the valid "
            "0-to-99 bin range; the comparator was not modified."
        ),
    }


def _read_and_resample(path: Path, target_sfreq: float) -> np.ndarray:
    raw = mne.io.read_raw_fif(path, preload=True, verbose="ERROR")
    if not np.isclose(float(raw.info["sfreq"]), target_sfreq):
        raw.resample(target_sfreq, verbose="ERROR")
    return raw.get_data() * 1.0e6
