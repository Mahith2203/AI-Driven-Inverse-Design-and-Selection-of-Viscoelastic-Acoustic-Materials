"""Synthetic dataset generation with Latin Hypercube Sampling (as in the preceding work, extended with
temperature, WLF constants and thickness)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.stats import qmc

from .params import ParamSpace, normalize_T
from .physics import absorption_numpy


def sample_theta(space: ParamSpace, n: int, seed: int) -> np.ndarray:
    u = qmc.LatinHypercube(d=space.dim, seed=seed).random(n)
    theta = space.denormalize(u)
    return space.sort_taus(theta)


def generate_split(cfg, space: ParamSpace, n: int, seed: int) -> dict:
    """LHS sample -> exact physics -> balance by peak absorption.

    Uniform sampling of the design space is dominated by stiff materials that reflect almost all sound
    (impedance mismatch with air), so a model trained on it learns "α ≈ 0". We oversample and then draw
    evenly across peak-α bins (importance sampling); the bins and shares are set in the config."""
    rng = np.random.default_rng(seed + 1)
    bal = cfg["dataset"].get("balance", {})
    over = int(bal.get("oversample", 1))
    N = n * over
    theta = sample_theta(space, N, seed)
    T = rng.uniform(*cfg["sampling"]["temperature"], size=N)
    f = cfg.freqs
    alpha = absorption_numpy(theta, T, f, space)
    ok = np.isfinite(alpha).all(1) & (alpha >= 0).all(1) & (alpha <= 1).all(1)
    idx = np.flatnonzero(ok)
    if over > 1:
        edges = np.asarray(bal["peak_alpha_bins"], float)
        peak = alpha[idx].max(1)
        b = np.clip(np.digitize(peak, edges) - 1, 0, len(edges) - 2)
        quota = (np.asarray(bal["shares"], float) / np.sum(bal["shares"]) * n).astype(int)
        chosen, short = [], 0
        for k in range(len(quota)):
            pool = idx[b == k]
            take = min(len(pool), quota[k])
            short += quota[k] - take
            chosen.append(rng.choice(pool, take, replace=False))
        chosen = np.concatenate(chosen)
        rest = np.setdiff1d(idx, chosen)
        if short > 0:  # fill shortfall from the remaining samples, highest peaks first
            rest = rest[np.argsort(-alpha[rest].max(1))]
            chosen = np.concatenate([chosen, rest[:short]])
        idx = rng.permutation(chosen)
    return dict(theta=theta[idx].astype(np.float32), theta_norm=space.normalize(theta[idx]).astype(np.float32),
                T=T[idx].astype(np.float32), T_norm=normalize_T(T[idx], cfg).astype(np.float32), alpha=alpha[idx], f=f)


def generate_dataset(cfg, out_dir: Path) -> dict:
    space = ParamSpace.from_config(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    sizes = cfg["dataset"]
    stats = {}
    for k, split in enumerate(["train", "val", "test"]):
        d = generate_split(cfg, space, int(sizes[f"n_{split}"]), cfg["seed"] + 1000 * k)
        np.savez_compressed(out_dir / f"{split}.npz", **d)
        stats[split] = dict(n=len(d["alpha"]), alpha_mean=float(d["alpha"].mean()), alpha_max=float(d["alpha"].max()),
                            frac_peak_above_0p5=float((d["alpha"].max(1) > 0.5).mean()))
    return stats


def load_split(path: Path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}
