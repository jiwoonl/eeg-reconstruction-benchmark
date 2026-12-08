"""Trainable reconstruction methods used in the benchmark."""

from .base import RestorationModel
from .external import ConditionalDDPMRestorer, ExternalSAITSRestorer, TorchCFMMCFMRestorer


def available_restorers() -> tuple[str, ...]:
    return ("ddpm_hdc", "mcfm_hdc", "saits")


def create_restorer(name: str) -> RestorationModel:
    key = name.lower()
    if key == "ddpm_hdc":
        return ConditionalDDPMRestorer(name=key, hard_data_consistency=True)
    if key == "mcfm_hdc":
        return TorchCFMMCFMRestorer(name=key, hard_data_consistency=True)
    if key == "saits":
        return ExternalSAITSRestorer(name=key)
    raise ValueError(f"unknown restorer: {name}")
