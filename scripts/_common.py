"""Shared bootstrap for pipeline scripts: makes ``src/`` importable without installation and parses --config."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from acoustinv.config import load_config, seed_everything  # noqa: E402


def setup(description: str):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", default="configs/default.yaml", help="YAML config (default: configs/default.yaml)")
    args = ap.parse_args()
    cfg = load_config(ROOT / args.config if not Path(args.config).is_absolute() else args.config)
    seed_everything(cfg["seed"])
    for k in ("processed", "models", "results"):
        cfg.path(k).mkdir(parents=True, exist_ok=True)
    (cfg.path("results") / "figures").mkdir(parents=True, exist_ok=True)
    return cfg
