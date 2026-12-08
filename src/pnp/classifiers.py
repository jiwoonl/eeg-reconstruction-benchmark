"""Motor-imagery classifier harness.

The classical defaults follow common motor-imagery BCI practice: common-average
reference, mu/beta bandpass filtering, CSP/FBCSP spatial features, and
LDA/SVM/Riemannian baselines.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import os
import warnings


def _patch_sklearn_intelex() -> bool:
    try:
        from sklearnex import patch_sklearn

        patch_sklearn(verbose=False)
        return True
    except Exception:
        return False


SKLEARNEX_ENABLED = _patch_sklearn_intelex()

import numpy as np
from scipy import linalg, signal
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


DEFAULT_CSP_BAND = (8.0, 30.0)
DEFAULT_FILTER_BANK = (
    (4.0, 8.0),
    (8.0, 12.0),
    (12.0, 16.0),
    (16.0, 20.0),
    (20.0, 24.0),
    (24.0, 28.0),
    (28.0, 32.0),
)


def _common_average_reference(signals: np.ndarray) -> np.ndarray:
    return signals - signals.mean(axis=1, keepdims=True)


def _bandpass(
    signals: np.ndarray,
    sampling_rate: float,
    band: tuple[float, float] | None,
    *,
    order: int = 4,
) -> np.ndarray:
    out = _common_average_reference(np.asarray(signals, dtype=np.float64))
    if band is None:
        return out
    low, high = band
    nyquist = 0.5 * sampling_rate
    high = min(float(high), nyquist - 1e-3)
    low = max(float(low), 0.1)
    if not low < high:
        raise ValueError(f"invalid band {band} for sampling rate {sampling_rate}")
    sos = signal.butter(order, [low, high], btype="bandpass", fs=sampling_rate, output="sos")
    return signal.sosfiltfilt(sos, out, axis=-1)


def _normalized_cov(trial: np.ndarray) -> np.ndarray:
    centered = trial - trial.mean(axis=-1, keepdims=True)
    cov = centered @ centered.T / max(1, trial.shape[-1] - 1)
    cov += 1e-5 * np.eye(trial.shape[0])
    trace = np.trace(cov)
    return cov / trace if trace > 0 else cov


@dataclass
class CspFeatureExtractor:
    sampling_rate: float
    band: tuple[float, float] | None = DEFAULT_CSP_BAND
    n_components_per_class: int = 2
    filters_: np.ndarray | None = None

    def fit(self, signals: np.ndarray, labels: np.ndarray) -> "CspFeatureExtractor":
        filtered = _bandpass(signals, self.sampling_rate, self.band)
        classes = np.unique(labels)
        covs = np.stack([_normalized_cov(trial) for trial in filtered], axis=0)
        filters: list[np.ndarray] = []
        eye = np.eye(filtered.shape[1])
        for cls in classes:
            cov_cls = covs[labels == cls].mean(axis=0)
            cov_rest = covs[labels != cls].mean(axis=0)
            composite = cov_cls + cov_rest + 1e-4 * eye
            values, vectors = linalg.eigh(cov_cls + 1e-4 * eye, composite)
            order = np.argsort(values)
            take = np.concatenate(
                [
                    order[: self.n_components_per_class],
                    order[-self.n_components_per_class :],
                ]
            )
            filters.append(vectors[:, take].T)
        self.filters_ = np.concatenate(filters, axis=0)
        return self

    def transform(self, signals: np.ndarray) -> np.ndarray:
        if self.filters_ is None:
            raise RuntimeError("fit must be called before feature extraction")
        filtered = _bandpass(signals, self.sampling_rate, self.band)
        projected = np.einsum("fc,nct->nft", self.filters_, filtered)
        var = np.var(projected, axis=-1) + 1e-12
        return np.log(var / np.sum(var, axis=1, keepdims=True))


@dataclass
class FilterBankCspFeatureExtractor:
    sampling_rate: float
    bands: tuple[tuple[float, float], ...] = DEFAULT_FILTER_BANK
    n_components_per_class: int = 2
    extractors_: list[CspFeatureExtractor] | None = None

    def fit(self, signals: np.ndarray, labels: np.ndarray) -> "FilterBankCspFeatureExtractor":
        extractors: list[CspFeatureExtractor] = []
        for band in self.bands:
            extractor = CspFeatureExtractor(
                sampling_rate=self.sampling_rate,
                band=band,
                n_components_per_class=self.n_components_per_class,
            ).fit(signals, labels)
            extractors.append(extractor)
        self.extractors_ = extractors
        return self

    def transform(self, signals: np.ndarray) -> np.ndarray:
        if self.extractors_ is None:
            raise RuntimeError("fit must be called before feature extraction")
        return np.concatenate([extractor.transform(signals) for extractor in self.extractors_], axis=1)


@dataclass
class FilterBankCspClassifier:
    sampling_rate: float = 250.0
    estimator: str = "lda"
    n_components_per_class: int = 2
    feature_select_k: int = 40
    extractor_: FilterBankCspFeatureExtractor | None = None
    model_: object | None = None

    def fit(self, signals: np.ndarray, labels: np.ndarray) -> "FilterBankCspClassifier":
        if self.estimator == "svm" and not SKLEARNEX_ENABLED:
            warnings.warn(
                "scikit-learn-intelex is not available; falling back to sklearn SVC",
                RuntimeWarning,
                stacklevel=2,
            )
        self.extractor_ = FilterBankCspFeatureExtractor(
            sampling_rate=self.sampling_rate,
            n_components_per_class=self.n_components_per_class,
        ).fit(signals, labels)
        features = self._features(signals)
        k = min(self.feature_select_k, features.shape[1])
        if self.estimator == "lda":
            estimator = LinearDiscriminantAnalysis()
        elif self.estimator == "svm":
            estimator = SVC(
                C=1.0,
                kernel="linear",
                probability=True,
                decision_function_shape="ovr",
                random_state=17,
            )
        else:
            raise ValueError(f"unknown FBCSP estimator: {self.estimator}")
        self.model_ = make_pipeline(
            StandardScaler(),
            SelectKBest(score_func=partial(mutual_info_classif, random_state=17), k=k),
            estimator,
        )
        self.model_.fit(features, labels)
        return self

    def _features(self, signals: np.ndarray) -> np.ndarray:
        if self.extractor_ is None:
            raise RuntimeError("fit must be called before feature extraction")
        return self.extractor_.transform(signals)

    def predict_proba(self, signals: np.ndarray) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("fit must be called before predict_proba")
        return self.model_.predict_proba(self._features(signals))

    def score(self, signals: np.ndarray, labels: np.ndarray) -> float:
        if self.model_ is None:
            raise RuntimeError("fit must be called before score")
        return float(self.model_.score(self._features(signals), labels))
