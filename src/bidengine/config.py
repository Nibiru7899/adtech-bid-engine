"""Pydantic config models; every run logs the config hash."""

import hashlib
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"


class Window(BaseModel):
    train: tuple[int, int]
    cal: tuple[int, int]
    test: tuple[int, int]


class ProdWindow(Window):
    label_cutoff_day: int


class SplitConfig(BaseModel):
    label: str
    window_days: int
    last_mature_day: int
    oracle: Window
    production_realistic: ProdWindow


class FeatureConfig(BaseModel):
    maturity_days: int
    alpha: float
    rare_min_freq: int
    rare_cols: list[str]
    chunk_rows: int


class ModelConfig(BaseModel):
    seeds: list[int]
    num_threads: int
    early_stopping_rounds: int
    lgbm: dict[str, Any]
    train_subsample_rows: int | None
    es_day: int
    calib_days: tuple[int, int]


class BidConfig(BaseModel):
    scale: float
    scales: list[float]
    floor_frac: float
    cap_mult: float
    eu_sigmas: list[float]
    budget_fracs: list[float]


def _load(name: str) -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load((CONFIGS / name).read_text())
    return data


def load_split() -> SplitConfig:
    return SplitConfig.model_validate(_load("split.yaml"))


def load_features() -> FeatureConfig:
    return FeatureConfig.model_validate(_load("features.yaml"))


def load_model() -> ModelConfig:
    return ModelConfig.model_validate(_load("model.yaml"))


def load_bid() -> BidConfig:
    return BidConfig.model_validate(_load("bid.yaml"))


def config_hash() -> str:
    """Hash of all committed configs, logged with every run."""
    h = hashlib.sha256()
    for p in sorted(CONFIGS.glob("*.yaml")):
        h.update(p.read_bytes())
    return h.hexdigest()[:12]
