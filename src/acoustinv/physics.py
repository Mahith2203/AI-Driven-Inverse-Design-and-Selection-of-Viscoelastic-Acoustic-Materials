"""High-level, differentiable forward physics: θ (+ temperature) -> absorption spectrum."""
from __future__ import annotations

import numpy as np
import torch

from .acoustics import viscoelastic_layer_absorption
from .params import ParamSpace
from .viscoelastic import modulus_at_temperature


def fine_grid(f, k: int) -> np.ndarray:
    """k log-spaced sub-frequencies inside each log-bin of the grid f (bin = half-way to neighbours)."""
    f = np.asarray(f, float)
    if k <= 1:
        return f
    dl = np.log10(f[1] / f[0])
    offs = (np.arange(k) + 0.5) / k - 0.5
    return (f[:, None] * 10 ** (dl * offs[None])).ravel()


def band_mean(a, k: int):
    """Average a (..., F*k) fine-grid quantity back onto the F-point grid."""
    return a if k <= 1 else a.reshape(*a.shape[:-1], -1, k).mean(-1)


def absorption_from_theta(theta, T, f, space: ParamSpace) -> torch.Tensor:
    """Band-averaged absorption α(f) for physical parameter vectors θ (B,P) at temperatures T (scalar or (B,)).

    Each grid value is the mean over ``space.oversample`` sub-frequencies in its log-bin, like a measured
    narrow-band average — this prevents designs that exploit razor-thin resonances falling on grid points.
    Differentiable w.r.t. θ (float64)."""
    k = space.oversample
    f = fine_grid(np.asarray(f, float), k)
    p = space.unpack(theta)
    B = p["E_inf"].shape[0]
    T = torch.as_tensor(T, dtype=torch.float64)
    T = T.expand(B) if T.dim() == 0 else T
    E = modulus_at_temperature(p["E_inf"], p["E_i"], p["tau_i"], torch.as_tensor(f), T,
                               shift="WLF", C1=p["C1"], C2=p["C2"], Tref=torch.full((B,), space.Tref, dtype=torch.float64))
    return band_mean(viscoelastic_layer_absorption(E, p["density"], p["thickness"], f, T_air=float(T.mean())), k)


class PhysicsForward(torch.nn.Module):
    """Drop-in replacement for the learned surrogate: (θ_norm, T_norm) -> α using the exact, differentiable
    physics. Lets inverse networks be trained *through the physics* (no surrogate error)."""

    def __init__(self, space: ParamSpace, cfg):
        super().__init__()
        self.space, self.f = space, torch.as_tensor(cfg.freqs, dtype=torch.float64)
        self.T_lo, self.T_hi = cfg["sampling"]["temperature"]
        self.register_buffer("b", torch.as_tensor(space.bounds, dtype=torch.float64))

    def forward(self, theta_norm, T_norm):
        th = self.b[:, 0] + theta_norm.to(torch.float64) * (self.b[:, 1] - self.b[:, 0])
        T = self.T_lo + T_norm.to(torch.float64) * (self.T_hi - self.T_lo)
        return absorption_from_theta(th, T, self.f, self.space).to(theta_norm.dtype)


def absorption_numpy(theta: np.ndarray, T, f: np.ndarray, space: ParamSpace, batch: int = 8192) -> np.ndarray:
    out = []
    with torch.no_grad():
        for i in range(0, len(theta), batch):
            Tb = T if np.ndim(T) == 0 else np.asarray(T)[i : i + batch]
            out.append(absorption_from_theta(torch.as_tensor(theta[i : i + batch]), torch.as_tensor(Tb), f, space).numpy())
    return np.concatenate(out).astype(np.float32)
