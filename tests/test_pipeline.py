"""Unit tests for parameter handling, dataset generation, noise weighting, library and selection."""
from pathlib import Path

import numpy as np
import pandas as pd

from acoustinv.config import REPO_ROOT, load_config
from acoustinv.dataset import generate_split
from acoustinv.library import build_library, material_absorption
from acoustinv.noise import a_weighting_db, load_noise_spectra, target_from_weights, weights_on_grid
from acoustinv.params import ParamSpace
from acoustinv.selection import rank_materials

CFG = load_config(REPO_ROOT / "configs" / "quick.yaml")
SPACE = ParamSpace.from_config(CFG)


def test_normalize_roundtrip():
    rng = np.random.default_rng(0)
    th = SPACE.denormalize(rng.random((10, SPACE.dim)))
    assert np.allclose(SPACE.denormalize(SPACE.normalize(th)), th)


def test_sort_taus_keeps_pairs():
    n = SPACE.n_branches
    th = SPACE.denormalize(np.random.default_rng(1).random((5, SPACE.dim)))
    s = SPACE.sort_taus(th)
    assert np.all(np.diff(s[:, n + 1 : 2 * n + 1], axis=1) >= 0)
    for i in range(5):  # same (E, τ) pairs
        assert set(zip(th[i, 1 : n + 1].round(6), th[i, n + 1 : 2 * n + 1].round(6))) == set(zip(s[i, 1 : n + 1].round(6), s[i, n + 1 : 2 * n + 1].round(6)))


def test_dataset_balanced_and_valid():
    d = generate_split(CFG, SPACE, 400, seed=3)
    assert d["alpha"].shape == (len(d["T"]), CFG["frequency"]["n_points"])
    assert (d["alpha"] >= 0).all() and (d["alpha"] <= 1).all()
    assert (d["theta_norm"] >= 0).all() and (d["theta_norm"] <= 1).all()
    assert (d["alpha"].max(1) > 0.5).mean() > 0.15        # balancing produces real absorbers


def test_a_weighting_reference():
    assert abs(a_weighting_db(1000.0)) < 0.01             # 0 dB at 1 kHz by definition
    assert a_weighting_db(100.0) < -18                    # ≈ −19.1 dB


def test_noise_weights_and_target():
    sp = load_noise_spectra(CFG.path("noise_spectra"))
    fb, L = sp["engine"]
    w = weights_on_grid(fb, L, CFG.freqs)
    assert abs(w.sum() - 1) < 1e-9 and (w >= 0).all()
    t = target_from_weights(w)
    assert t.max() <= 0.95 + 1e-6 and t.min() >= 0.05 - 1e-6


def test_library_and_ranking():
    root = REPO_ROOT
    inc, exc = build_library(root / CFG["paths"]["workbook"], root / CFG["paths"]["library_overrides"])
    assert "3M-ISD113" in set(inc.material_id)
    assert len(exc) > 0 and "reason" in exc
    row = inc[inc.material_id == "3M-ISD113"].iloc[0]
    a = material_absorption(row, CFG.freqs, 25.0, [0.01, 0.05])
    assert a.shape == (2, len(CFG.freqs)) and np.all((a >= 0) & (a <= 1))
    w = np.ones(len(CFG.freqs)) / len(CFG.freqs)
    r = rank_materials(inc, CFG.freqs, CFG.operating_temps[:2], w, np.full(len(w), 0.5), {"max_thickness": 0.05}, [0.01, 0.05])
    assert (r.best_thickness_mm <= 50 + 1e-9).all()
    assert r.Aw_worst.is_monotonic_decreasing
