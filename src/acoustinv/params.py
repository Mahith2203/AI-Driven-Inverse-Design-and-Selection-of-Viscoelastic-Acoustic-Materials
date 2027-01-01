"""Design-parameter vector θ and its normalisation.

θ (physical) = [log10 E_∞, log10 E_1..n, log10 τ_1..n, ρ, C1, C2, d]
All synthetic materials use WLF shifting with T_ref = 25 °C. Networks work on θ_norm ∈ [0, 1]^P.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class ParamSpace:
    n_branches: int
    log10_E_inf: tuple
    log10_E_branch: tuple
    log10_tau: tuple
    density: tuple
    C1: tuple
    C2: tuple
    thickness: tuple
    Tref: float = 25.0
    oversample: int = 1

    @classmethod
    def from_config(cls, cfg) -> "ParamSpace":
        r = cfg["sampling"]
        return cls(cfg.n_branches, tuple(r["log10_E_inf"]), tuple(r["log10_E_branch"]), tuple(r["log10_tau"]),
                   tuple(r["density"]), tuple(r["C1"]), tuple(r["C2"]), tuple(r["thickness"]), float(cfg["material"]["Tref"]),
                   int(cfg["frequency"].get("oversample", 1)))

    # ---- layout -----------------------------------------------------------------
    @property
    def names(self) -> list[str]:
        n = self.n_branches
        return (["log10_E_inf"] + [f"log10_E{i+1}" for i in range(n)] + [f"log10_tau{i+1}" for i in range(n)]
                + ["density", "C1", "C2", "thickness"])

    @property
    def dim(self) -> int:
        return 2 * self.n_branches + 5

    @property
    def bounds(self) -> np.ndarray:
        n = self.n_branches
        b = [self.log10_E_inf] + [self.log10_E_branch] * n + [self.log10_tau] * n + [self.density, self.C1, self.C2, self.thickness]
        return np.array(b, dtype=float)

    # ---- transforms ---------------------------------------------------------------
    def normalize(self, theta):
        b = self.bounds
        return (theta - b[:, 0]) / (b[:, 1] - b[:, 0])

    def denormalize(self, u):
        b = self.bounds
        if torch.is_tensor(u):
            bt = torch.as_tensor(b, dtype=u.dtype)
            return bt[:, 0] + u * (bt[:, 1] - bt[:, 0])
        return b[:, 0] + u * (b[:, 1] - b[:, 0])

    def unpack(self, theta):
        """Physical θ (B,P) -> dict of tensors used by the physics model."""
        theta = torch.as_tensor(theta, dtype=torch.float64)
        n = self.n_branches
        return dict(
            E_inf=10 ** theta[:, 0],
            E_i=10 ** theta[:, 1 : n + 1],
            tau_i=10 ** theta[:, n + 1 : 2 * n + 1],
            density=theta[:, 2 * n + 1],
            C1=theta[:, 2 * n + 2],
            C2=theta[:, 2 * n + 3],
            thickness=theta[:, 2 * n + 4],
        )

    def sort_taus(self, theta: np.ndarray) -> np.ndarray:
        """Canonical ordering: sort branches by τ (keeps (E_i, τ_i) pairs together)."""
        n = self.n_branches
        th = theta.copy()
        E, t = th[:, 1 : n + 1], th[:, n + 1 : 2 * n + 1]
        o = np.argsort(t, axis=1)
        th[:, 1 : n + 1] = np.take_along_axis(E, o, 1)
        th[:, n + 1 : 2 * n + 1] = np.take_along_axis(t, o, 1)
        return th


def normalize_T(T, cfg):
    lo, hi = cfg["sampling"]["temperature"]
    return (np.asarray(T, float) - lo) / (hi - lo)
