"""Adapters for pinned third-party restoration implementations."""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib
import os
from pathlib import Path
import random
import sys
from typing import Any
import warnings

import numpy as np


def _env_int(name: str, default: int | None) -> int | None:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return int(value)


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return float(value)


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    return default if value is None or value == "" else value


def _env_int_tuple(name: str, default: tuple[int, ...]) -> tuple[int, ...]:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    parsed = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    if not parsed or any(item <= 0 for item in parsed):
        raise ValueError(f"{name} must contain positive comma-separated integers")
    return parsed


def _validate_train_mask_kind(kind: str) -> str:
    normalized = str(kind).strip().lower()
    if normalized not in {"random_point", "channel_dropout"}:
        raise ValueError(
            "training mask kind must be 'random_point' or 'channel_dropout'"
        )
    return normalized


def _torch_training_mask(
    clean: Any,
    *,
    kind: str,
    missing_ratio: float,
    drop_channels: tuple[int, ...],
) -> Any:
    import torch

    kind = _validate_train_mask_kind(kind)
    if kind == "random_point":
        return (torch.rand_like(clean) > float(missing_ratio)).float()
    n_trials, n_channels, _ = clean.shape
    if max(drop_channels) >= n_channels:
        raise ValueError("channel-dropout training must retain at least one channel")
    choices = torch.as_tensor(drop_channels, device=clean.device, dtype=torch.long)
    selected = choices[
        torch.randint(0, len(drop_channels), (n_trials,), device=clean.device)
    ]
    # IID continuous scores induce a uniform random channel permutation for
    # every trial while avoiding one GPU randperm launch per mini-batch item.
    ranks = torch.rand(
        (n_trials, n_channels),
        device=clean.device,
    ).argsort(dim=1).argsort(dim=1)
    missing = ranks < selected[:, None]
    return (
        (~missing)
        .to(dtype=clean.dtype)
        .unsqueeze(-1)
        .expand_as(clean)
        .clone()
    )


def _saits_training_mask(
    clean_channel_first: Any,
    *,
    kind: str,
    missing_ratio: float,
    drop_channels: tuple[int, ...],
) -> Any:
    """Create a channel-first mask, then match SAITS time-first layout."""
    return _torch_training_mask(
        clean_channel_first,
        kind=kind,
        missing_ratio=missing_ratio,
        drop_channels=drop_channels,
    ).transpose(1, 2)


def _inverse_standardize_with_float64_fallback(
    values: np.ndarray,
    *,
    mean: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    """Preserve the historical float32 path unless its arithmetic overflows."""
    normalized = np.asarray(values, dtype=np.float32)
    mean32 = np.asarray(mean, dtype=np.float32)
    scale32 = np.asarray(scale, dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        restored32 = normalized * scale32 + mean32
    if np.isfinite(restored32).all():
        return restored32.astype(np.float64)

    nonfinite_normalized = int((~np.isfinite(normalized)).sum())
    if nonfinite_normalized:
        raise FloatingPointError(
            "restoration sampler returned "
            f"{nonfinite_normalized} non-finite normalized values"
        )

    warnings.warn(
        "float64 inverse-standardization fallback activated after float32 overflow",
        RuntimeWarning,
        stacklevel=2,
    )
    restored64 = (
        normalized.astype(np.float64)
        * np.asarray(scale, dtype=np.float64)
        + np.asarray(mean, dtype=np.float64)
    )
    nonfinite_restored = int((~np.isfinite(restored64)).sum())
    if nonfinite_restored:
        raise FloatingPointError(
            "inverse standardization produced "
            f"{nonfinite_restored} non-finite float64 values"
        )
    return restored64


def _numpy_hard_data_consistency(
    restored: np.ndarray,
    corrupted: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Select observed values without evaluating a zero-times-infinity branch."""
    return np.where(np.asarray(mask) > 0.5, corrupted, restored)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _external_repo(name: str) -> Path:
    return _repo_root() / "external" / name


def _prepend_once(path: Path) -> None:
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)


def _import_torchcfm_matcher() -> type:
    repo = _external_repo("conditional-flow-matching")
    if not repo.exists():
        raise RuntimeError(
            "TorchCFM repository is missing. Run ./scripts/fetch_third_party.sh first."
        )
    _prepend_once(repo)
    try:
        module = importlib.import_module("torchcfm")
    except Exception as exc:  # pragma: no cover - exercised only without optional deps
        raise RuntimeError("Failed to import pinned TorchCFM from external/.") from exc
    return module.ConditionalFlowMatcher


def _import_saits_model() -> type:
    repo = _external_repo("SAITS")
    if not repo.exists():
        raise RuntimeError(
            "SAITS repository is missing. Run ./scripts/fetch_third_party.sh first."
        )
    _prepend_once(repo)
    try:
        module = importlib.import_module("modeling.saits")
    except Exception as exc:  # pragma: no cover - exercised only without optional deps
        raise RuntimeError("Failed to import pinned SAITS from external/SAITS.") from exc
    return module.SAITS


def _resolve_device(torch: Any, requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


class _CleanArrayDataset:
    def __init__(self, data: np.ndarray) -> None:
        self.data = np.asarray(data, dtype=np.float32)

    def __len__(self) -> int:
        return int(self.data.shape[0])

    def __getitem__(self, index: int) -> Any:
        import torch

        return torch.from_numpy(self.data[index]).float()


@dataclass
class ExternalSAITSRestorer:
    """Deterministic-inference adapter around the pinned SAITS implementation."""

    name: str = "saits"
    hard_data_consistency: bool = True
    epochs: int = field(default_factory=lambda: _env_int("PNP_SAITS_EPOCHS", 2) or 0)
    pretrain_epochs: int | None = field(
        default_factory=lambda: _env_int("PNP_SAITS_PRETRAIN_EPOCHS", None)
    )
    finetune_epochs: int | None = field(
        default_factory=lambda: _env_int("PNP_SAITS_FINETUNE_EPOCHS", None)
    )
    batch_size: int = field(default_factory=lambda: _env_int("PNP_SAITS_BATCH_SIZE", 8) or 8)
    lr: float = field(default_factory=lambda: _env_float("PNP_SAITS_LR", 1.0e-3))
    d_model: int = field(default_factory=lambda: _env_int("PNP_SAITS_D_MODEL", 64) or 64)
    d_inner: int = field(default_factory=lambda: _env_int("PNP_SAITS_D_INNER", 128) or 128)
    n_heads: int = field(default_factory=lambda: _env_int("PNP_SAITS_N_HEADS", 4) or 4)
    n_groups: int = field(default_factory=lambda: _env_int("PNP_SAITS_N_GROUPS", 2) or 2)
    n_group_inner_layers: int = field(
        default_factory=lambda: _env_int("PNP_SAITS_N_GROUP_INNER_LAYERS", 1) or 1
    )
    dropout: float = field(default_factory=lambda: _env_float("PNP_SAITS_DROPOUT", 0.10))
    train_missing_ratio: float = field(
        default_factory=lambda: _env_float("PNP_SAITS_TRAIN_MISSING_RATIO", 0.50)
    )
    train_mask_kind: str = field(
        default_factory=lambda: _env_str("PNP_SAITS_TRAIN_MASK_KIND", "random_point")
    )
    train_drop_channels: tuple[int, ...] = field(
        default_factory=lambda: _env_int_tuple(
            "PNP_SAITS_TRAIN_DROP_CHANNELS", (3, 6)
        )
    )
    max_train_trials: int | None = field(
        default_factory=lambda: _env_int("PNP_SAITS_MAX_TRAIN_TRIALS", None)
    )
    max_batches_per_epoch: int | None = field(
        default_factory=lambda: _env_int("PNP_SAITS_MAX_BATCHES_PER_EPOCH", None)
    )
    device: str = field(default_factory=lambda: os.getenv("PNP_SAITS_DEVICE", "auto"))
    seed: int = field(default_factory=lambda: _env_int("PNP_SAITS_SEED", 31) or 31)
    model_: Any = field(default=None, init=False, repr=False)
    mean_: np.ndarray | None = field(default=None, init=False, repr=False)
    scale_: np.ndarray | None = field(default=None, init=False, repr=False)
    fit_history_: list[dict[str, object]] = field(default_factory=list, init=False)

    def _standardize_fit(self, clean_train: np.ndarray) -> np.ndarray:
        self.mean_ = clean_train.mean(axis=(0, 2), keepdims=True).astype(np.float32)
        scale = clean_train.std(axis=(0, 2), keepdims=True).astype(np.float32)
        self.scale_ = np.where(scale < 1.0e-6, 1.0, scale).astype(np.float32)
        return ((clean_train.astype(np.float32) - self.mean_) / self.scale_).astype(np.float32)

    def _standardize_apply(self, values: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("fit must be called before restore")
        return ((values.astype(np.float32) - self.mean_) / self.scale_).astype(np.float32)

    def _inverse_standardize(self, values: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("fit must be called before restore")
        return _inverse_standardize_with_float64_fallback(
            values,
            mean=self.mean_,
            scale=self.scale_,
        )

    def _limited_train(self, train: np.ndarray, seed_offset: int = 0) -> np.ndarray:
        if self.max_train_trials is not None and train.shape[0] > self.max_train_trials:
            rng = np.random.default_rng(self.seed + seed_offset)
            selected = rng.choice(train.shape[0], size=self.max_train_trials, replace=False)
            train = train[np.sort(selected)]
        return train

    def _initialize_model(self, n_channels: int, n_samples: int) -> Any:
        import torch

        if self.d_model % self.n_heads != 0:
            raise ValueError("PNP_SAITS_D_MODEL must be divisible by PNP_SAITS_N_HEADS")
        SAITS = _import_saits_model()
        device = _resolve_device(torch, self.device)
        head_dim = self.d_model // self.n_heads
        self.model_ = SAITS(
            n_groups=self.n_groups,
            n_group_inner_layers=self.n_group_inner_layers,
            d_time=n_samples,
            d_feature=n_channels,
            d_model=self.d_model,
            d_inner=self.d_inner,
            n_head=self.n_heads,
            d_k=head_dim,
            d_v=head_dim,
            dropout=self.dropout,
            input_with_mask=True,
            param_sharing_strategy="inner_group",
            MIT=True,
            device=device,
            diagonal_attention_mask=True,
        ).to(device)
        return self.model_

    def _train_epochs(self, train: np.ndarray, epochs: int, phase: str) -> None:
        import torch
        from torch.utils.data import DataLoader

        if self.model_ is None or epochs <= 0:
            return

        loader = DataLoader(_CleanArrayDataset(train), batch_size=self.batch_size, shuffle=True)
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.lr)
        device = next(self.model_.parameters()).device

        self.model_.train()
        for epoch in range(epochs):
            losses: list[float] = []
            for batch_no, clean in enumerate(loader, start=1):
                clean = clean.to(device)
                observed_mask = _saits_training_mask(
                    clean,
                    kind=self.train_mask_kind,
                    missing_ratio=self.train_missing_ratio,
                    drop_channels=self.train_drop_channels,
                )
                clean = clean.transpose(1, 2)
                inputs = {
                    "X": clean * observed_mask,
                    "missing_mask": observed_mask,
                    "X_holdout": clean,
                    "indicating_mask": 1.0 - observed_mask,
                }
                output = self.model_(inputs, "train")
                loss = output["reconstruction_loss"] + output["imputation_loss"]
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach().cpu().item()))
                if self.max_batches_per_epoch is not None and batch_no >= self.max_batches_per_epoch:
                    break
            self.fit_history_.append(
                {
                    "phase": phase,
                    "epoch": float(epoch),
                    "loss": float(np.mean(losses)) if losses else float("nan"),
                }
            )

    def _seed_all(self) -> None:
        import torch

        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def fit(self, clean_train: np.ndarray) -> "ExternalSAITSRestorer":
        self._seed_all()
        train = self._limited_train(self._standardize_fit(np.asarray(clean_train)))
        self._initialize_model(train.shape[1], train.shape[2])
        self.fit_history_ = []
        self._train_epochs(train, self.epochs, "target")
        return self

    def fit_population_then_target(
        self,
        population_train: np.ndarray,
        target_train: np.ndarray,
    ) -> "ExternalSAITSRestorer":
        self._seed_all()
        population = np.asarray(population_train)
        target = np.asarray(target_train)
        if population.size == 0:
            return self.fit(target)

        combined = np.concatenate([population, target], axis=0)
        self._standardize_fit(combined)
        population_std = self._limited_train(self._standardize_apply(population), seed_offset=1000)
        target_std = self._limited_train(self._standardize_apply(target), seed_offset=2000)
        self._initialize_model(target_std.shape[1], target_std.shape[2])
        self.fit_history_ = []
        pretrain_epochs = self.pretrain_epochs if self.pretrain_epochs is not None else self.epochs
        finetune_epochs = self.finetune_epochs if self.finetune_epochs is not None else self.epochs
        self._train_epochs(population_std, pretrain_epochs, "population_pretrain")
        self._train_epochs(target_std, finetune_epochs, "target_finetune")
        return self

    def restore(self, corrupted: np.ndarray, mask: np.ndarray) -> np.ndarray:
        import torch
        from torch.utils.data import DataLoader

        if self.model_ is None:
            raise RuntimeError("fit must be called before restore")

        cond_mask = np.asarray(mask, dtype=np.float32)
        data = self._standardize_apply(np.asarray(corrupted)) * cond_mask
        dataset = _CleanArrayDataset(np.concatenate([data, cond_mask], axis=1))
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)
        device = next(self.model_.parameters()).device

        restored_batches: list[np.ndarray] = []
        self.model_.eval()
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(device)
                n_channels = batch.shape[1] // 2
                observed = batch[:, :n_channels].transpose(1, 2)
                batch_mask = batch[:, n_channels:].transpose(1, 2)
                imputed, _ = self.model_.impute(
                    {"X": observed, "missing_mask": batch_mask}
                )
                restored_batches.append(imputed.transpose(1, 2).detach().cpu().numpy())

        restored_norm = np.concatenate(restored_batches, axis=0)
        restored = self._inverse_standardize(restored_norm)
        return _numpy_hard_data_consistency(restored, corrupted, mask)


@dataclass
class ConditionalDDPMRestorer:
    """Conditional DDPM imputer using the local temporal convolution backbone."""

    name: str = "ddpm"
    hard_data_consistency: bool = False
    epochs: int = field(default_factory=lambda: _env_int("PNP_DDPM_EPOCHS", 2) or 0)
    pretrain_epochs: int | None = field(default_factory=lambda: _env_int("PNP_DDPM_PRETRAIN_EPOCHS", None))
    finetune_epochs: int | None = field(default_factory=lambda: _env_int("PNP_DDPM_FINETUNE_EPOCHS", None))
    batch_size: int = field(default_factory=lambda: _env_int("PNP_DDPM_BATCH_SIZE", 16) or 16)
    lr: float = field(default_factory=lambda: _env_float("PNP_DDPM_LR", 1.0e-3))
    diffusion_steps: int = field(default_factory=lambda: _env_int("PNP_DDPM_STEPS", 10) or 10)
    diffusion_channels: int = field(default_factory=lambda: _env_int("PNP_DDPM_CHANNELS", 32) or 32)
    train_missing_ratio: float = field(
        default_factory=lambda: _env_float("PNP_DDPM_TRAIN_MISSING_RATIO", 0.50)
    )
    train_mask_kind: str = field(
        default_factory=lambda: _env_str("PNP_DDPM_TRAIN_MASK_KIND", "random_point")
    )
    train_drop_channels: tuple[int, ...] = field(
        default_factory=lambda: _env_int_tuple(
            "PNP_DDPM_TRAIN_DROP_CHANNELS", (3, 6)
        )
    )
    beta_start: float = field(default_factory=lambda: _env_float("PNP_DDPM_BETA_START", 1.0e-4))
    beta_end: float = field(default_factory=lambda: _env_float("PNP_DDPM_BETA_END", 2.0e-2))
    max_train_trials: int | None = field(default_factory=lambda: _env_int("PNP_DDPM_MAX_TRAIN_TRIALS", None))
    max_batches_per_epoch: int | None = field(
        default_factory=lambda: _env_int("PNP_DDPM_MAX_BATCHES_PER_EPOCH", None)
    )
    device: str = field(default_factory=lambda: os.getenv("PNP_DDPM_DEVICE", "auto"))
    seed: int = field(default_factory=lambda: _env_int("PNP_DDPM_SEED", 29) or 29)
    model_: Any = field(default=None, init=False, repr=False)
    mean_: np.ndarray | None = field(default=None, init=False, repr=False)
    scale_: np.ndarray | None = field(default=None, init=False, repr=False)
    fit_history_: list[dict[str, object]] = field(default_factory=list, init=False)
    restore_calls_: int = field(default=0, init=False, repr=False)

    def _standardize_fit(self, clean_train: np.ndarray) -> np.ndarray:
        self.mean_ = clean_train.mean(axis=(0, 2), keepdims=True).astype(np.float32)
        scale = clean_train.std(axis=(0, 2), keepdims=True).astype(np.float32)
        self.scale_ = np.where(scale < 1.0e-6, 1.0, scale).astype(np.float32)
        return ((clean_train.astype(np.float32) - self.mean_) / self.scale_).astype(np.float32)

    def _standardize_apply(self, values: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("fit must be called before restore")
        return ((values.astype(np.float32) - self.mean_) / self.scale_).astype(np.float32)

    def _inverse_standardize(self, values: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("fit must be called before restore")
        return _inverse_standardize_with_float64_fallback(
            values,
            mean=self.mean_,
            scale=self.scale_,
        )

    def _limited_train(self, train: np.ndarray, seed_offset: int = 0) -> np.ndarray:
        if self.max_train_trials is not None and train.shape[0] > self.max_train_trials:
            rng = np.random.default_rng(self.seed + seed_offset)
            selected = rng.choice(train.shape[0], size=self.max_train_trials, replace=False)
            train = train[np.sort(selected)]
        return train

    def _initialize_model(self, n_channels: int) -> Any:
        import torch

        from pnp.models import MCFMHDCBackbone

        device = _resolve_device(torch, self.device)
        self.model_ = MCFMHDCBackbone(
            n_channels=n_channels,
            hidden_dim=self.diffusion_channels,
        ).to(device)
        return self.model_

    def _diffusion_buffers(self, torch: Any, device: Any) -> tuple[Any, Any, Any]:
        betas = torch.linspace(
            self.beta_start,
            self.beta_end,
            self.diffusion_steps,
            device=device,
            dtype=torch.float32,
        )
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        return betas, alphas, alpha_bar

    @staticmethod
    def _extract(values: Any, timesteps: Any, target: Any) -> Any:
        return values[timesteps].reshape(-1, 1, 1).to(dtype=target.dtype)

    def _training_mask(self, clean: Any) -> Any:
        return _torch_training_mask(
            clean,
            kind=self.train_mask_kind,
            missing_ratio=self.train_missing_ratio,
            drop_channels=self.train_drop_channels,
        )

    def _train_epochs(self, train: np.ndarray, epochs: int, phase: str) -> None:
        import torch
        from torch.utils.data import DataLoader

        if self.model_ is None or epochs <= 0:
            return

        device = next(self.model_.parameters()).device
        betas, alphas, alpha_bar = self._diffusion_buffers(torch, device)
        del betas, alphas
        loader = DataLoader(_CleanArrayDataset(train), batch_size=self.batch_size, shuffle=True)
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.lr, weight_decay=1.0e-6)

        self.model_.train()
        for epoch in range(epochs):
            losses: list[float] = []
            for batch_no, clean in enumerate(loader, start=1):
                clean = clean.to(device)
                mask = self._training_mask(clean)
                observed = clean * mask
                timesteps = torch.randint(0, self.diffusion_steps, (clean.shape[0],), device=device)
                noise = torch.randn_like(clean)
                sqrt_alpha_bar = torch.sqrt(self._extract(alpha_bar, timesteps, clean))
                sqrt_one_minus_alpha_bar = torch.sqrt(
                    1.0 - self._extract(alpha_bar, timesteps, clean)
                )
                noisy = sqrt_alpha_bar * clean + sqrt_one_minus_alpha_bar * noise
                t = timesteps.float() / float(max(1, self.diffusion_steps - 1))
                pred_noise = self.model_(noisy, t, observed, mask)
                missing = 1.0 - mask
                loss = torch.sum(((pred_noise - noise) * missing) ** 2) / torch.clamp(
                    missing.sum(),
                    min=1.0,
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach().cpu().item()))
                if self.max_batches_per_epoch is not None and batch_no >= self.max_batches_per_epoch:
                    break
            self.fit_history_.append(
                {
                    "phase": phase,
                    "epoch": float(epoch),
                    "loss": float(np.mean(losses)) if losses else float("nan"),
                }
            )

    def fit(self, clean_train: np.ndarray) -> "ConditionalDDPMRestorer":
        import torch

        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

        train = self._limited_train(self._standardize_fit(np.asarray(clean_train)))
        self._initialize_model(train.shape[1])
        self.fit_history_ = []
        self.restore_calls_ = 0
        self._train_epochs(train, self.epochs, "target")
        return self

    def fit_population_then_target(
        self,
        population_train: np.ndarray,
        target_train: np.ndarray,
    ) -> "ConditionalDDPMRestorer":
        import torch

        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

        population = np.asarray(population_train)
        target = np.asarray(target_train)
        if population.size == 0:
            return self.fit(target)

        combined = np.concatenate([population, target], axis=0)
        self._standardize_fit(combined)
        population_std = self._limited_train(self._standardize_apply(population), seed_offset=1000)
        target_std = self._limited_train(self._standardize_apply(target), seed_offset=2000)
        self._initialize_model(target_std.shape[1])
        self.fit_history_ = []
        self.restore_calls_ = 0
        pretrain_epochs = self.pretrain_epochs if self.pretrain_epochs is not None else self.epochs
        finetune_epochs = self.finetune_epochs if self.finetune_epochs is not None else self.epochs
        self._train_epochs(population_std, pretrain_epochs, "population_pretrain")
        self._train_epochs(target_std, finetune_epochs, "target_finetune")
        return self

    def restore(self, corrupted: np.ndarray, mask: np.ndarray) -> np.ndarray:
        import torch
        from torch.utils.data import DataLoader

        from pnp.models import hard_data_consistency

        if self.model_ is None:
            raise RuntimeError("fit must be called before restore")

        torch.manual_seed(self.seed + 5000 + self.restore_calls_)
        self.restore_calls_ += 1

        data = self._standardize_apply(np.asarray(corrupted))
        cond_mask = np.asarray(mask, dtype=np.float32)
        dataset = _CleanArrayDataset(np.concatenate([data, cond_mask], axis=1))
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)
        device = next(self.model_.parameters()).device
        betas, alphas, alpha_bar = self._diffusion_buffers(torch, device)

        restored_batches: list[np.ndarray] = []
        self.model_.eval()
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(device)
                n_channels = batch.shape[1] // 2
                observed = batch[:, :n_channels]
                batch_mask = batch[:, n_channels:]
                state = torch.randn_like(observed)
                if self.hard_data_consistency:
                    state = hard_data_consistency(state, observed, batch_mask)
                for step in reversed(range(self.diffusion_steps)):
                    timesteps = torch.full(
                        (observed.shape[0],),
                        step,
                        device=device,
                        dtype=torch.long,
                    )
                    t = timesteps.float() / float(max(1, self.diffusion_steps - 1))
                    pred_noise = self.model_(state, t, observed, batch_mask)
                    beta_t = self._extract(betas, timesteps, state)
                    alpha_t = self._extract(alphas, timesteps, state)
                    alpha_bar_t = self._extract(alpha_bar, timesteps, state)
                    mean = (state - beta_t * pred_noise / torch.sqrt(1.0 - alpha_bar_t)) / torch.sqrt(
                        alpha_t
                    )
                    if step > 0:
                        state = mean + torch.sqrt(beta_t) * torch.randn_like(state)
                    else:
                        state = mean
                    if self.hard_data_consistency:
                        state = hard_data_consistency(state, observed, batch_mask)
                restored_batches.append(state.detach().cpu().numpy())

        restored_norm = np.concatenate(restored_batches, axis=0)
        restored = self._inverse_standardize(restored_norm)
        if self.hard_data_consistency:
            return _numpy_hard_data_consistency(restored, corrupted, mask)
        return restored


@dataclass
class TorchCFMMCFMRestorer:
    """Masked conditional flow-matching restorer using pinned TorchCFM."""

    name: str = "mcfm"
    hard_data_consistency: bool = False
    epochs: int = field(default_factory=lambda: _env_int("PNP_MCFM_EPOCHS", 2) or 0)
    pretrain_epochs: int | None = field(default_factory=lambda: _env_int("PNP_MCFM_PRETRAIN_EPOCHS", None))
    finetune_epochs: int | None = field(default_factory=lambda: _env_int("PNP_MCFM_FINETUNE_EPOCHS", None))
    batch_size: int = field(default_factory=lambda: _env_int("PNP_MCFM_BATCH_SIZE", 16) or 16)
    lr: float = field(default_factory=lambda: _env_float("PNP_MCFM_LR", 1.0e-3))
    hidden_dim: int = field(default_factory=lambda: _env_int("PNP_MCFM_HIDDEN_DIM", 32) or 32)
    sampling_steps: int = field(default_factory=lambda: _env_int("PNP_MCFM_SAMPLING_STEPS", 10) or 10)
    train_missing_ratio: float = field(
        default_factory=lambda: _env_float("PNP_MCFM_TRAIN_MISSING_RATIO", 0.50)
    )
    train_mask_kind: str = field(
        default_factory=lambda: _env_str("PNP_MCFM_TRAIN_MASK_KIND", "random_point")
    )
    train_drop_channels: tuple[int, ...] = field(
        default_factory=lambda: _env_int_tuple(
            "PNP_MCFM_TRAIN_DROP_CHANNELS", (3, 6)
        )
    )
    max_train_trials: int | None = field(default_factory=lambda: _env_int("PNP_MCFM_MAX_TRAIN_TRIALS", None))
    max_batches_per_epoch: int | None = field(
        default_factory=lambda: _env_int("PNP_MCFM_MAX_BATCHES_PER_EPOCH", None)
    )
    device: str = field(default_factory=lambda: os.getenv("PNP_MCFM_DEVICE", "auto"))
    seed: int = field(default_factory=lambda: _env_int("PNP_MCFM_SEED", 23) or 23)
    model_: Any = field(default=None, init=False, repr=False)
    mean_: np.ndarray | None = field(default=None, init=False, repr=False)
    scale_: np.ndarray | None = field(default=None, init=False, repr=False)
    fit_history_: list[dict[str, object]] = field(default_factory=list, init=False)

    def _standardize_fit(self, clean_train: np.ndarray) -> np.ndarray:
        self.mean_ = clean_train.mean(axis=(0, 2), keepdims=True).astype(np.float32)
        scale = clean_train.std(axis=(0, 2), keepdims=True).astype(np.float32)
        self.scale_ = np.where(scale < 1.0e-6, 1.0, scale).astype(np.float32)
        return ((clean_train.astype(np.float32) - self.mean_) / self.scale_).astype(np.float32)

    def _standardize_apply(self, values: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("fit must be called before restore")
        return ((values.astype(np.float32) - self.mean_) / self.scale_).astype(np.float32)

    def _inverse_standardize(self, values: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("fit must be called before restore")
        return _inverse_standardize_with_float64_fallback(
            values,
            mean=self.mean_,
            scale=self.scale_,
        )

    def _limited_train(self, train: np.ndarray, seed_offset: int = 0) -> np.ndarray:
        if self.max_train_trials is not None and train.shape[0] > self.max_train_trials:
            rng = np.random.default_rng(self.seed + seed_offset)
            selected = rng.choice(train.shape[0], size=self.max_train_trials, replace=False)
            train = train[np.sort(selected)]
        return train

    def _initialize_model(self, n_channels: int) -> Any:
        import torch

        from pnp.models import MCFMHDCBackbone

        device = _resolve_device(torch, self.device)
        self.model_ = MCFMHDCBackbone(n_channels=n_channels, hidden_dim=self.hidden_dim).to(device)
        return self.model_

    def _train_epochs(self, train: np.ndarray, epochs: int, phase: str) -> None:
        import torch
        from torch.utils.data import DataLoader

        if self.model_ is None or epochs <= 0:
            return

        CFM = _import_torchcfm_matcher()
        device = next(self.model_.parameters()).device
        matcher = CFM(sigma=0.0)
        loader = DataLoader(_CleanArrayDataset(train), batch_size=self.batch_size, shuffle=True)
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.lr, weight_decay=1.0e-6)

        self.model_.train()
        for epoch in range(epochs):
            losses: list[float] = []
            for batch_no, clean in enumerate(loader, start=1):
                clean = clean.to(device)
                mask = _torch_training_mask(
                    clean,
                    kind=self.train_mask_kind,
                    missing_ratio=self.train_missing_ratio,
                    drop_channels=self.train_drop_channels,
                )
                observed = clean * mask
                x0 = torch.randn_like(clean)
                t, y_t, target_velocity = matcher.sample_location_and_conditional_flow(x0, clean)
                pred = self.model_(y_t, t, observed, mask)
                missing = 1.0 - mask
                loss = torch.mean(((pred - target_velocity) * missing) ** 2)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach().cpu().item()))
                if self.max_batches_per_epoch is not None and batch_no >= self.max_batches_per_epoch:
                    break
            self.fit_history_.append(
                {
                    "phase": phase,
                    "epoch": float(epoch),
                    "loss": float(np.mean(losses)) if losses else float("nan"),
                }
            )

    def fit(self, clean_train: np.ndarray) -> "TorchCFMMCFMRestorer":
        import torch

        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

        train = self._limited_train(self._standardize_fit(np.asarray(clean_train)))
        self._initialize_model(train.shape[1])
        self.fit_history_ = []
        self._train_epochs(train, self.epochs, "target")
        return self

    def fit_population_then_target(
        self,
        population_train: np.ndarray,
        target_train: np.ndarray,
    ) -> "TorchCFMMCFMRestorer":
        import torch

        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

        population = np.asarray(population_train)
        target = np.asarray(target_train)
        if population.size == 0:
            return self.fit(target)

        combined = np.concatenate([population, target], axis=0)
        self._standardize_fit(combined)
        population_std = self._limited_train(self._standardize_apply(population), seed_offset=1000)
        target_std = self._limited_train(self._standardize_apply(target), seed_offset=2000)
        self._initialize_model(target_std.shape[1])
        self.fit_history_ = []
        pretrain_epochs = self.pretrain_epochs if self.pretrain_epochs is not None else self.epochs
        finetune_epochs = self.finetune_epochs if self.finetune_epochs is not None else self.epochs
        self._train_epochs(population_std, pretrain_epochs, "population_pretrain")
        self._train_epochs(target_std, finetune_epochs, "target_finetune")
        return self

    def restore(self, corrupted: np.ndarray, mask: np.ndarray) -> np.ndarray:
        import torch
        from torch.utils.data import DataLoader

        from pnp.models import euler_sample

        if self.model_ is None:
            raise RuntimeError("fit must be called before restore")

        data = self._standardize_apply(np.asarray(corrupted))
        cond_mask = np.asarray(mask, dtype=np.float32)
        dataset = _CleanArrayDataset(np.concatenate([data, cond_mask], axis=1))
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)
        device = next(self.model_.parameters()).device

        restored_batches: list[np.ndarray] = []
        self.model_.eval()
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(device)
                n_channels = batch.shape[1] // 2
                observed = batch[:, :n_channels]
                batch_mask = batch[:, n_channels:]
                restored = euler_sample(
                    self.model_,
                    observed,
                    batch_mask,
                    steps=self.sampling_steps,
                    hard_consistency=self.hard_data_consistency,
                )
                restored_batches.append(restored.detach().cpu().numpy())

        restored_norm = np.concatenate(restored_batches, axis=0)
        restored = self._inverse_standardize(restored_norm)
        if self.hard_data_consistency:
            return _numpy_hard_data_consistency(restored, corrupted, mask)
        return restored
