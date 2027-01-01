"""Configuration loading and shared helpers."""
from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Config:
    raw: dict

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.raw.get(key, default)

    # ---- convenience -------------------------------------------------------
    @property
    def freqs(self) -> np.ndarray:
        fc = self.raw["frequency"]
        return np.logspace(np.log10(fc["f_min"]), np.log10(fc["f_max"]), fc["n_points"])

    @property
    def n_branches(self) -> int:
        return int(self.raw["material"]["n_branches"])

    @property
    def operating_temps(self) -> np.ndarray:
        op = self.raw["operating"]
        return np.linspace(op["T_min"], op["T_max"], op["n_T"])

    def path(self, key: str) -> Path:
        p = Path(self.raw["paths"][key])
        return p if p.is_absolute() else REPO_ROOT / p


def load_config(path: str | os.PathLike | None = None) -> Config:
    """Load a YAML config. ``quick.yaml`` may set ``inherit: default.yaml`` and override keys."""
    path = Path(path) if path else REPO_ROOT / "configs" / "default.yaml"
    if not path.is_absolute() and not path.exists():
        path = REPO_ROOT / path
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    parent = cfg.pop("inherit", None)
    if parent:
        base = load_config(path.parent / parent).raw
        cfg = _deep_update(base, cfg)
    return Config(cfg)


def _deep_update(base: dict, upd: dict) -> dict:
    out = dict(base)
    for k, v in upd.items():
        out[k] = _deep_update(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover
        pass


def save_json(obj: Any, path: str | os.PathLike) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=default)
