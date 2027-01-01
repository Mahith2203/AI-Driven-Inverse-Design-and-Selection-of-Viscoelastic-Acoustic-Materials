"""Noise spectra -> frequency weights and target absorption curves."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def a_weighting_db(f):
    """IEC 61672 A-weighting (dB)."""
    f = np.asarray(f, float)
    f2 = f**2
    ra = (12194.0**2 * f2**2) / ((f2 + 20.6**2) * np.sqrt((f2 + 107.7**2) * (f2 + 737.9**2)) * (f2 + 12194.0**2))
    return 20 * np.log10(ra) + 2.0


def load_noise_spectra(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """CSV with columns: class, n_clips, <band centre Hz>... (relative dB). Returns {class: (f_bands, L_dB)}."""
    df = pd.read_csv(path)
    bands = [c for c in df.columns if c not in ("class", "n_clips")]
    fb = np.array([float(b) for b in bands])
    out = {}
    for _, r in df.iterrows():
        L = r[bands].astype(float).to_numpy()
        ok = np.isfinite(L)
        out[r["class"]] = (fb[ok], L[ok])
    return out


def weights_on_grid(f_bands, L_dB, f_grid, a_weighted=True, min_band_hz=80.0):
    """Interpolate a band spectrum onto the model grid and return normalised energy weights (sum = 1).

    Bands below ``min_band_hz`` are dropped (consumer-microphone roll-off makes them unreliable)."""
    keep = f_bands >= min_band_hz
    L = np.interp(np.log10(f_grid), np.log10(f_bands[keep]), L_dB[keep])
    if a_weighted:
        L = L + a_weighting_db(f_grid)
    w = 10 ** (L / 10)
    return w / w.sum()


def target_from_weights(w, alpha_max=0.95, alpha_min=0.05, gamma=0.5):
    """Map noise weights to a target absorption curve: absorb most where the noise has most energy."""
    s = (w / w.max()) ** gamma
    return (alpha_min + (alpha_max - alpha_min) * s).astype(np.float32)


def weighted_absorption(alpha, w):
    """Noise-energy-weighted absorption A_w = Σ w α (w sums to 1). alpha: (..., F)."""
    return np.sum(np.asarray(alpha) * w, axis=-1)


def reflected_level_reduction_db(alpha, w):
    """Reduction of reflected noise energy vs a rigid wall: −10 log10 Σ w (1 − α)."""
    return -10 * np.log10(np.clip(np.sum((1 - np.asarray(alpha)) * w, axis=-1), 1e-12, None))
