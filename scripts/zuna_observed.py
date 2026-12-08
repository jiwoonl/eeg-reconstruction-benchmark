"""Observed-only normalization for the corrected, pinned ZUNA comparator."""

import numpy as np
from pathlib import Path

PROTOCOL = "observed_median_scale_v2"


def sanitize_raw(raw, fif_path, mask_dir):
    """Remove targets before the pinned loader resamples or filters a FIF file."""
    if not mask_dir:
        raise ValueError("observed-only inference requires a mask directory")
    base = Path(fif_path).stem.replace("_raw", "")
    with np.load(Path(mask_dir) / f"{base}_mask.npz", allow_pickle=False) as archive:
        hidden = archive["mask"]
        if (hidden.dtype != np.bool_ or hidden.shape != (len(raw.ch_names), raw.n_times)
                or list(archive["ch_names"].astype(str)) != raw.ch_names
                or float(archive["sfreq"]) != raw.info["sfreq"]):
            raise ValueError("mask must match raw channels, sampling rate and samples exactly")
    values = raw.get_data()
    if not np.isfinite(values[~hidden]).all():
        raise ValueError("nonfinite observed input")
    raw._data[:] = np.where(hidden, 0, values)


def sanitize(signals: np.ndarray, observed: np.ndarray) -> np.ndarray:
    signals = np.asarray(signals)
    observed = np.asarray(observed)
    if observed.dtype != np.bool_ or signals.shape != observed.shape:
        raise ValueError("signals and boolean observation mask must have equal shapes")
    if not np.array_equal(observed, np.broadcast_to(observed[..., :1], observed.shape)):
        raise ValueError("only complete-channel trial masks are supported")
    if np.any(observed[..., 0].sum(axis=-1) < 2):
        raise ValueError("at least two observed channels are required")
    if not np.isfinite(signals[observed]).all():
        raise ValueError("observed samples must be finite")
    return np.where(observed, signals, 0)


def normalize_segment(data: np.ndarray, bad_tokens: np.ndarray):
    """Return normalized C x T input, C x 1 means/scales and T reference in V."""
    data = np.asarray(data, dtype=np.float32)
    bad_tokens = np.asarray(bad_tokens, dtype=bool)
    if data.ndim != 2 or bad_tokens.ndim != 2 or len(data) != len(bad_tokens):
        raise ValueError("invalid segment or mask shape")
    if not np.array_equal(bad_tokens, np.broadcast_to(bad_tokens[:, :1], bad_tokens.shape)):
        raise ValueError("partial-channel segment masks are unsupported")
    good = ~bad_tokens[:, 0]
    observed = np.broadcast_to(good[:, None], data.shape)
    safe = sanitize(data, observed)
    reference = safe[good].mean(axis=0)
    centered = safe[good] - reference[None, :]
    good_mean = centered.mean(axis=1, keepdims=True)
    good_scale = centered.std(axis=1, keepdims=True) + np.float32(1e-6)
    means = np.zeros((len(data), 1), dtype=np.float32)
    scales = np.full_like(means, np.median(good_scale))
    means[good], scales[good] = good_mean, good_scale
    normalized = np.zeros_like(data)
    normalized[good] = (centered - good_mean) / good_scale
    return normalized, means, scales, reference
