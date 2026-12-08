"""Covariance geometry utilities for true-target EEG validation."""

from __future__ import annotations

import numpy as np

def normalized_covariances(signals: np.ndarray, shrinkage: float = 0.0) -> np.ndarray:
    shrinkage = float(np.clip(shrinkage, 0.0, 1.0))
    covs = np.empty((signals.shape[0], signals.shape[1], signals.shape[1]), dtype=np.float64)
    for i, trial in enumerate(signals):
        centered = trial - trial.mean(axis=-1, keepdims=True)
        cov = centered @ centered.T / max(1, trial.shape[-1] - 1)
        cov += 1e-6 * np.eye(trial.shape[0])
        if shrinkage > 0.0:
            target = np.trace(cov) / max(1, trial.shape[0])
            cov = (1.0 - shrinkage) * cov + shrinkage * target * np.eye(trial.shape[0])
        trace = np.trace(cov)
        covs[i] = cov / trace if trace > 0 else cov
    return covs


def _as_batch(matrices: np.ndarray) -> tuple[np.ndarray, bool]:
    values = np.asarray(matrices, dtype=np.float64)
    if values.ndim == 2:
        return values[None, :, :], True
    if values.ndim != 3 or values.shape[1] != values.shape[2]:
        raise ValueError("matrices must have shape (channels, channels) or (trials, channels, channels)")
    return values, False


def _symmetrize(matrices: np.ndarray) -> np.ndarray:
    return 0.5 * (matrices + np.swapaxes(matrices, -1, -2))


def spd_matrix_function(
    matrices: np.ndarray,
    function,
    *,
    eigenvalue_floor: float = 1.0e-12,
) -> np.ndarray:
    """Apply a scalar function to eigenvalues of symmetric positive-definite matrices."""

    batch, squeezed = _as_batch(matrices)
    eigenvalues, eigenvectors = np.linalg.eigh(_symmetrize(batch))
    eigenvalues = np.maximum(eigenvalues, float(eigenvalue_floor))
    transformed = function(eigenvalues)
    result = np.einsum("nij,nj,nkj->nik", eigenvectors, transformed, eigenvectors)
    result = _symmetrize(result)
    return result[0] if squeezed else result


def matrix_log(matrices: np.ndarray) -> np.ndarray:
    return spd_matrix_function(matrices, np.log)


def matrix_exp(matrices: np.ndarray) -> np.ndarray:
    batch, squeezed = _as_batch(matrices)
    eigenvalues, eigenvectors = np.linalg.eigh(_symmetrize(batch))
    transformed = np.exp(eigenvalues)
    result = np.einsum("nij,nj,nkj->nik", eigenvectors, transformed, eigenvectors)
    result = _symmetrize(result)
    return result[0] if squeezed else result


def matrix_sqrt(matrices: np.ndarray) -> np.ndarray:
    return spd_matrix_function(matrices, np.sqrt)


def matrix_inverse_sqrt(matrices: np.ndarray) -> np.ndarray:
    return spd_matrix_function(matrices, lambda values: 1.0 / np.sqrt(values))


def covariance_matrices(signals: np.ndarray, *, shrinkage: float = 0.0) -> np.ndarray:
    """Return regularized, trace-normalized covariance matrices."""

    return normalized_covariances(np.asarray(signals), shrinkage=shrinkage)


def sample_covariances(
    signals: np.ndarray,
    *,
    batch_size: int = 64,
) -> np.ndarray:
    """Return unregularized sample covariances without trace normalization."""

    values = np.asarray(signals)
    if values.ndim != 3:
        raise ValueError("signals must have shape (trials, channels, samples)")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    result = np.empty(
        (values.shape[0], values.shape[1], values.shape[1]), dtype=np.float64
    )
    denominator = max(1, values.shape[-1] - 1)
    for start in range(0, values.shape[0], batch_size):
        stop = min(start + batch_size, values.shape[0])
        chunk = np.asarray(values[start:stop], dtype=np.float64)
        chunk -= chunk.mean(axis=-1, keepdims=True)
        result[start:stop] = np.einsum(
            "nct,ndt->ncd", chunk, chunk, optimize=True
        ) / denominator
    return _symmetrize(result)


def regularize_sample_covariances(
    sample_covariances: np.ndarray,
    *,
    estimator: str,
    ridge: float = 1.0e-6,
    fixed_shrinkage: float = 0.20,
) -> np.ndarray:
    """Regularize and trace-normalize precomputed sample covariances."""

    samples, _ = _as_batch(sample_covariances)
    if estimator not in {
        "empirical",
        "absolute_ridge",
        "relative_ridge",
        "fixed_shrinkage",
    }:
        raise ValueError(f"unsupported sample-covariance estimator: {estimator}")
    identity = np.eye(samples.shape[1], dtype=np.float64)[None, :, :]
    scale = np.trace(samples, axis1=1, axis2=2) / max(1, samples.shape[1])
    scale = np.maximum(scale, 1.0e-15)
    if estimator == "empirical":
        covariances = samples.copy()
    elif estimator == "absolute_ridge":
        covariances = samples + float(ridge) * identity
    elif estimator == "relative_ridge":
        covariances = samples + float(ridge) * scale[:, None, None] * identity
    else:
        alpha = float(np.clip(fixed_shrinkage, 0.0, 1.0))
        covariances = (
            (1.0 - alpha) * samples
            + alpha * scale[:, None, None] * identity
        )
    covariances = _symmetrize(covariances)
    traces = np.trace(covariances, axis1=1, axis2=2)
    valid = traces > 0.0
    covariances[valid] /= traces[valid, None, None]
    return covariances


def regularized_covariances(
    signals: np.ndarray,
    *,
    estimator: str,
    relative_ridge: float = 1.0e-6,
    fixed_shrinkage: float = 0.20,
) -> np.ndarray:
    """Estimate trace-normalized covariances with a fixed named estimator."""

    values = np.asarray(signals, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError("signals must have shape (trials, channels, samples)")
    if estimator not in {
        "empirical",
        "absolute_ridge",
        "relative_ridge",
        "fixed_shrinkage",
        "oas",
        "ledoit_wolf",
    }:
        raise ValueError(f"unknown covariance estimator: {estimator}")

    if estimator in {
        "empirical",
        "absolute_ridge",
        "relative_ridge",
        "fixed_shrinkage",
    }:
        return regularize_sample_covariances(
            sample_covariances(values),
            estimator=estimator,
            ridge=relative_ridge,
            fixed_shrinkage=fixed_shrinkage,
        )

    covariances = np.empty(
        (values.shape[0], values.shape[1], values.shape[1]), dtype=np.float64
    )
    identity = np.eye(values.shape[1], dtype=np.float64)[None, :, :]
    n_samples = values.shape[-1]
    n_features = values.shape[1]
    for start in range(0, values.shape[0], 64):
        stop = min(start + 64, values.shape[0])
        centered = values[start:stop] - values[start:stop].mean(
            axis=-1, keepdims=True
        )
        empirical = np.einsum(
            "nct,ndt->ncd", centered, centered, optimize=True
        ) / n_samples
        diagonal = np.diagonal(empirical, axis1=1, axis2=2)
        mu = diagonal.sum(axis=1) / n_features

        if estimator == "oas":
            alpha = np.mean(empirical * empirical, axis=(1, 2))
            mu_squared = mu * mu
            numerator = alpha + mu_squared
            denominator = (n_samples + 1) * (
                alpha - mu_squared / n_features
            )
            shrinkage = np.ones_like(denominator)
            nonzero = denominator != 0.0
            shrinkage[nonzero] = np.minimum(
                numerator[nonzero] / denominator[nonzero],
                1.0,
            )
        else:
            squared = centered * centered
            beta_sum = np.sum(np.sum(squared, axis=1) ** 2, axis=1)
            delta_sum = np.sum(empirical * empirical, axis=(1, 2))
            beta = (
                beta_sum / n_samples - delta_sum
            ) / (n_features * n_samples)
            delta = (
                delta_sum - n_features * mu * mu
            ) / n_features
            beta = np.minimum(beta, delta)
            shrinkage = np.zeros_like(delta)
            nonzero = beta != 0.0
            shrinkage[nonzero] = beta[nonzero] / delta[nonzero]

        chunk = (
            (1.0 - shrinkage[:, None, None]) * empirical
            + shrinkage[:, None, None] * mu[:, None, None] * identity
        )
        chunk = _symmetrize(chunk)
        traces = np.trace(chunk, axis1=1, axis2=2)
        valid = traces > 0.0
        chunk[valid] /= traces[valid, None, None]
        covariances[start:stop] = chunk
    return covariances


def covariance_conditioning(
    covariances: np.ndarray,
    *,
    rank_relative_tolerance: float = 1.0e-10,
) -> dict[str, np.ndarray]:
    """Return eigenvalue, condition-number and numerical-rank diagnostics."""

    batch, _ = _as_batch(covariances)
    eigenvalues = np.linalg.eigvalsh(_symmetrize(batch))
    minimum = eigenvalues[:, 0]
    maximum = eigenvalues[:, -1]
    safe_minimum = np.maximum(minimum, np.finfo(np.float64).tiny)
    threshold = maximum[:, None] * float(rank_relative_tolerance)
    return {
        "minimum_eigenvalue": minimum,
        "maximum_eigenvalue": maximum,
        "condition_number": maximum / safe_minimum,
        "numerical_rank": np.sum(eigenvalues > threshold, axis=1).astype(int),
    }


def _broadcast_pair(
    left: np.ndarray,
    right: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    left_batch, _ = _as_batch(left)
    right_batch, _ = _as_batch(right)
    if left_batch.shape[0] == 1 and right_batch.shape[0] > 1:
        left_batch = np.broadcast_to(left_batch, right_batch.shape)
    if right_batch.shape[0] == 1 and left_batch.shape[0] > 1:
        right_batch = np.broadcast_to(right_batch, left_batch.shape)
    if left_batch.shape != right_batch.shape:
        raise ValueError(f"matrix batches cannot be paired: {left_batch.shape} vs {right_batch.shape}")
    return left_batch, right_batch


def frobenius_distance(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left_batch, right_batch = _broadcast_pair(left, right)
    difference = left_batch - right_batch
    return np.sqrt(np.sum(difference * difference, axis=(1, 2)))


def log_euclidean_distance(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left_batch, right_batch = _broadcast_pair(left, right)
    difference = matrix_log(left_batch) - matrix_log(right_batch)
    return np.sqrt(np.sum(difference * difference, axis=(1, 2)))


def affine_invariant_distance(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Affine-invariant Riemannian distance for paired SPD matrices."""

    left_batch, right_batch = _broadcast_pair(left, right)
    right_inverse_sqrt = matrix_inverse_sqrt(right_batch)
    congruence = np.einsum(
        "nij,njk,nkl->nil",
        right_inverse_sqrt,
        left_batch,
        right_inverse_sqrt,
    )
    eigenvalues = np.linalg.eigvalsh(_symmetrize(congruence))
    eigenvalues = np.maximum(eigenvalues, 1.0e-12)
    return np.sqrt(np.sum(np.log(eigenvalues) ** 2, axis=1))


def arithmetic_mean(matrices: np.ndarray) -> np.ndarray:
    batch, _ = _as_batch(matrices)
    return _symmetrize(batch.mean(axis=0))


def log_euclidean_mean(matrices: np.ndarray) -> np.ndarray:
    batch, _ = _as_batch(matrices)
    mean = matrix_exp(matrix_log(batch).mean(axis=0))
    trace = float(np.trace(mean))
    return mean / trace if trace > 0 else mean


def affine_invariant_mean(
    matrices: np.ndarray,
    *,
    tolerance: float = 1.0e-9,
    max_iterations: int = 50,
) -> np.ndarray:
    """Compute a Karcher mean with the standard affine-invariant update."""

    batch, _ = _as_batch(matrices)
    mean = arithmetic_mean(batch)
    for _ in range(max_iterations):
        root = matrix_sqrt(mean)
        inverse_root = matrix_inverse_sqrt(mean)
        centered = np.einsum("ij,njk,kl->nil", inverse_root, batch, inverse_root)
        tangent = matrix_log(centered).mean(axis=0)
        if float(np.linalg.norm(tangent, ord="fro")) <= tolerance:
            break
        mean = root @ matrix_exp(tangent) @ root
        mean = _symmetrize(mean)
    trace = float(np.trace(mean))
    return mean / trace if trace > 0 else mean


def true_covariance_errors(
    restored_covariances: np.ndarray,
    target_covariances: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return Euclidean, log-Euclidean and affine-invariant true-target errors."""

    return {
        "cov_error_frobenius": frobenius_distance(restored_covariances, target_covariances),
        "cov_error_log_euclidean": log_euclidean_distance(
            restored_covariances, target_covariances
        ),
        "cov_error_airm": affine_invariant_distance(restored_covariances, target_covariances),
    }
