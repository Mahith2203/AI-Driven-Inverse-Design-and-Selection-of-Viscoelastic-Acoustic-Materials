"""Linear viscoelasticity: Generalized Maxwell (Prony) model and time–temperature superposition.

Convention: e^{+iωt}. The complex modulus is E*(ω) = E' + iE'' with E'' >= 0.

    E*(ω) = E_∞ + Σ_i E_i · (iωτ_i) / (1 + iωτ_i)

Temperature enters via the reduced frequency f_r = f · a_T(T):
    WLF:        log10 a_T = −C1 (T − T_ref) / (C2 + T − T_ref)
    Arrhenius:  log10 a_T = Ea / (ln(10) R) · (1/T − 1/T_ref)       (T in K)

All functions accept torch tensors (differentiable) and broadcast over a leading batch dimension.
"""
from __future__ import annotations

import numpy as np
import torch

R_GAS = 8.314462618  # J mol^-1 K^-1


def gmm_complex_modulus(E_inf: torch.Tensor, E_i: torch.Tensor, tau_i: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    """Complex modulus of a Generalized Maxwell model.

    Args:
        E_inf: (B,) equilibrium modulus [Pa]
        E_i:   (B, n) branch moduli [Pa]
        tau_i: (B, n) relaxation times [s]
        f:     (B, F) or (F,) frequency [Hz] (already reduced if temperature shifting is used)
    Returns:
        (B, F) complex128 modulus.
    """
    f = f if f.dim() == 2 else f.unsqueeze(0).expand(E_inf.shape[0], -1)
    w = 2 * torch.pi * f.to(torch.float64)                       # (B, F)
    wt = w.unsqueeze(-1) * tau_i.to(torch.float64).unsqueeze(1)  # (B, F, n)
    Ei = E_i.to(torch.float64).unsqueeze(1)
    real = E_inf.to(torch.float64).unsqueeze(1) + torch.sum(Ei * wt**2 / (1 + wt**2), dim=-1)
    imag = torch.sum(Ei * wt / (1 + wt**2), dim=-1)
    return torch.complex(real, imag)


def log_aT_wlf(T: torch.Tensor, C1: torch.Tensor, C2: torch.Tensor, Tref: torch.Tensor) -> torch.Tensor:
    dT = T - Tref
    denom = torch.clamp(C2 + dT, min=1e-3)  # WLF is singular for T <= Tref − C2; clamp keeps gradients finite
    return -C1 * dT / denom


def log_aT_arrhenius(T: torch.Tensor, Ea_kJmol: torch.Tensor, Tref: torch.Tensor) -> torch.Tensor:
    Tk, Trk = T + 273.15, Tref + 273.15
    return Ea_kJmol * 1e3 / (np.log(10) * R_GAS) * (1.0 / Tk - 1.0 / Trk)


def modulus_at_temperature(
    E_inf, E_i, tau_i, f, T, *, shift="WLF", C1=None, C2=None, Tref=None, Ea_kJmol=None
) -> torch.Tensor:
    """E*(f, T) using time–temperature superposition. ``shift`` may be a string or a list per batch row."""
    B = E_inf.shape[0]
    T = torch.as_tensor(T, dtype=torch.float64).expand(B) if torch.as_tensor(T).dim() == 0 else torch.as_tensor(T, dtype=torch.float64)
    if isinstance(shift, str):
        shift = [shift] * B
    la = torch.zeros(B, dtype=torch.float64)
    wlf_mask = torch.tensor([s.upper() == "WLF" for s in shift])
    arr_mask = torch.tensor([s.upper() == "ARRHENIUS" for s in shift])
    if wlf_mask.any():
        la = torch.where(wlf_mask, log_aT_wlf(T, _t(C1, B), _t(C2, B), _t(Tref, B)), la)
    if arr_mask.any():
        la = torch.where(arr_mask, log_aT_arrhenius(T, _t(Ea_kJmol, B), _t(Tref, B)), la)
    f = torch.as_tensor(f, dtype=torch.float64)
    fr = f.unsqueeze(0) * (10.0 ** la).unsqueeze(1)
    return gmm_complex_modulus(E_inf, E_i, tau_i, fr)


def _t(x, B):
    x = torch.as_tensor(np.nan_to_num(np.asarray(x, dtype=float)) if not torch.is_tensor(x) else x, dtype=torch.float64)
    return x.expand(B) if x.dim() == 0 else x


def shear_to_young(G, nu: float):
    """Isotropic conversion E = 2(1+ν)G (applied to the complex modulus, ν assumed real and constant)."""
    return 2.0 * (1.0 + nu) * G


# --------------------------------------------------------------------------------------------
# Fitting utilities (numpy / scipy) — used to turn measured DMA data into library entries.
# --------------------------------------------------------------------------------------------
def fit_gmm(f, E_stor, E_loss, n_branches=5, n_restarts=30, seed=0, eta_weight=0.0):
    """Least-squares fit of a Generalized Maxwell model to E'(f), E''(f) in log space.

    ``eta_weight`` > 0 adds a residual on log(loss factor) — useful when damping matters more than stiffness.
    Returns dict(E_inf, E_i, tau_i, r2_storage, r2_loss).
    """
    from scipy.optimize import least_squares

    f, Es, El = map(lambda a: np.asarray(a, float), (f, E_stor, E_loss))
    n = n_branches

    def model(p):
        Ei, ti = 10 ** p[1 : n + 1], 10 ** p[n + 1 :]
        wt = 2 * np.pi * f[:, None] * ti
        return 10 ** p[0] + np.sum(Ei * wt**2 / (1 + wt**2), 1), np.sum(Ei * wt / (1 + wt**2), 1)

    def res(p):
        a, b = model(p)
        r = [np.log10(a / Es), np.log10(b / El)]
        if eta_weight:
            r.append(eta_weight * np.log10((b / a) / (El / Es)))
        return np.concatenate(r)

    tau0 = np.sort(np.log10(1 / (2 * np.pi * np.logspace(np.log10(f.min()), np.log10(f.max()), n))))
    p0 = np.r_[np.log10(Es.min() * 0.8), np.full(n, np.log10(max(Es.max() - Es.min(), 1.0) / n)), tau0]
    lo, hi = np.r_[0, np.full(n, 0), np.full(n, -12)], np.r_[13, np.full(n, 13), np.full(n, 8)]
    rng, best = np.random.default_rng(seed), None
    for k in range(n_restarts):
        pp = p0 if k == 0 else p0 + rng.normal(0, 0.5, p0.size)
        r = least_squares(res, np.clip(pp, lo + 1e-6, hi - 1e-6), bounds=(lo, hi))
        if best is None or r.cost < best.cost:
            best = r
    p = best.x
    o = np.argsort(p[n + 1 :])
    a, b = model(p)

    def r2(y, yh):
        y, yh = np.log10(y), np.log10(yh)
        return float(1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2))

    return dict(E_inf=float(10 ** p[0]), E_i=(10 ** p[1 : n + 1][o]).tolist(), tau_i=(10 ** p[n + 1 :][o]).tolist(),
                r2_storage=r2(Es, a), r2_loss=r2(El, b))
