"""Normal-incidence acoustics of a single layer on a rigid backing (impedance-tube configuration, ISO 10534-2).

For a homogeneous layer of thickness d with characteristic impedance Z_c and complex wavenumber k,
backed by a rigid wall, the surface impedance is (e^{+iωt} convention):

    Z_s = −i · Z_c · cot(k d)

and the normal-incidence absorption coefficient is α = 1 − |(Z_s − Z_0)/(Z_s + Z_0)|².

Viscoelastic solid layer (1-D longitudinal waves, plane-stress / unconstrained-bar approximation, as in the
preceding work which used E*):   Z_c = sqrt(ρ E*),  k = ω sqrt(ρ / E*).

Porous layer (validation baseline): Miki (1990) empirical model.
"""
from __future__ import annotations

import numpy as np
import torch


def air_properties(T_celsius=20.0, p_atm=101325.0):
    """Density [kg/m³], speed of sound [m/s] and characteristic impedance of air at temperature T."""
    Tk = np.asarray(T_celsius, float) + 273.15
    rho0 = p_atm / (287.05 * Tk)
    c0 = 331.3 * np.sqrt(Tk / 273.15)
    return rho0, c0, rho0 * c0


def _cot_lossy(z: torch.Tensor) -> torch.Tensor:
    """Numerically stable cot(z) for Im(z) <= 0 (attenuating waves): cot z = i(1+e^{-2iz})/(1−e^{-2iz})."""
    e = torch.exp(-2j * z)
    return 1j * (1 + e) / (1 - e)


def layer_surface_impedance(Zc: torch.Tensor, k: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    kd = k * d.to(torch.float64).unsqueeze(-1)
    # guard: the stable form requires Im(kd) <= 0; flip sign of the (rare) lossless/numerical cases
    kd = torch.where(kd.imag > 0, kd.conj(), kd)
    return -1j * Zc * _cot_lossy(kd)


def absorption_from_impedance(Zs: torch.Tensor, Z0: float | torch.Tensor) -> torch.Tensor:
    R = (Zs - Z0) / (Zs + Z0)
    return 1.0 - torch.abs(R) ** 2


def viscoelastic_layer_absorption(E_star: torch.Tensor, rho, d, f, T_air=20.0) -> torch.Tensor:
    """α(f) of a viscoelastic solid layer on a rigid backing.

    Args:
        E_star: (B, F) complex modulus at the frequencies f (already temperature-shifted)
        rho, d: (B,) density [kg/m³] and thickness [m]
        f:      (F,) frequency [Hz]
    """
    rho = torch.as_tensor(rho, dtype=torch.float64).reshape(-1, 1)
    d = torch.as_tensor(d, dtype=torch.float64).reshape(-1)
    w = 2 * torch.pi * torch.as_tensor(f, dtype=torch.float64).reshape(1, -1)
    Zc = torch.sqrt(rho * E_star)
    k = w * torch.sqrt(rho / E_star)
    _, _, Z0 = air_properties(T_air)
    return absorption_from_impedance(layer_surface_impedance(Zc, k, d), float(Z0)).clamp(0.0, 1.0)


def miki_porous_absorption(sigma, d, f, T_air=20.0) -> np.ndarray:
    """Miki (1990) model for a rigid-backed porous layer. sigma = flow resistivity [Pa·s/m²]."""
    rho0, c0, Z0 = air_properties(T_air)
    f = np.asarray(f, float)
    X = f / sigma
    Zc = Z0 * (1 + 0.070 * X**-0.632 - 1j * 0.107 * X**-0.632)
    k = 2 * np.pi * f / c0 * (1 + 0.109 * X**-0.618 - 1j * 0.160 * X**-0.618)
    Zs = layer_surface_impedance(torch.as_tensor(Zc)[None], torch.as_tensor(k)[None], torch.tensor([d]))
    return absorption_from_impedance(Zs, float(Z0)).numpy()[0]
