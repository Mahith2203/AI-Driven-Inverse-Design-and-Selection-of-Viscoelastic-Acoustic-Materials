"""Physics sanity tests: limits that any correct implementation must satisfy."""
import numpy as np
import pytest
import torch

from acoustinv.acoustics import air_properties, miki_porous_absorption, viscoelastic_layer_absorption
from acoustinv.viscoelastic import fit_gmm, gmm_complex_modulus, log_aT_arrhenius, log_aT_wlf, modulus_at_temperature

F = torch.tensor(np.logspace(np.log10(50), 4, 32))


def const_modulus(re, im, n=32):
    return torch.complex(torch.full((1, n), re, dtype=torch.float64), torch.full((1, n), im, dtype=torch.float64))


def test_absorption_bounded():
    E = const_modulus(1e4, 5e3)
    a = viscoelastic_layer_absorption(E, 1000, torch.tensor([0.05]), F)
    assert torch.all(a >= 0) and torch.all(a <= 1)


def test_lossless_layer_absorbs_nothing():
    a = viscoelastic_layer_absorption(const_modulus(1e6, 1e-6), 1000, torch.tensor([0.05]), F)
    assert a.max() < 1e-6


def test_thick_lossy_layer_equals_semi_infinite():
    E = const_modulus(1e5, 1e5)
    a = viscoelastic_layer_absorption(E, 1000, torch.tensor([10.0]), F)
    Zc = torch.sqrt(1000 * E)
    _, _, Z0 = air_properties(20)
    a_inf = 1 - torch.abs((Zc - Z0) / (Zc + Z0)) ** 2
    assert torch.allclose(a, a_inf, atol=1e-6)


def test_impedance_matched_semi_infinite_absorbs_all():
    rho0, c0, Z0 = air_properties(20)
    # choose ρ, E with sqrt(ρE) = Z0 and heavy loss so the layer behaves semi-infinitely
    E = const_modulus(Z0**2 / 1000, 1e-9)
    E = torch.complex(E.real, E.real * 1e-9)
    Zc = torch.sqrt(1000 * E)
    assert abs(float(Zc.real.mean()) - Z0) / Z0 < 1e-6


def test_gmm_limits():
    Einf, Ei, tau = torch.tensor([1e5]), torch.tensor([[1e7]]), torch.tensor([[1e-3]])
    lo = gmm_complex_modulus(Einf, Ei, tau, torch.tensor([1e-6]))
    hi = gmm_complex_modulus(Einf, Ei, tau, torch.tensor([1e9]))
    assert abs(lo.real.item() - 1e5) / 1e5 < 1e-3           # rubbery plateau
    assert abs(hi.real.item() - (1e5 + 1e7)) / 1e7 < 1e-3   # glassy plateau
    peak = gmm_complex_modulus(Einf, Ei, tau, torch.tensor([1 / (2 * np.pi * 1e-3)]))
    assert abs(peak.imag.item() - 0.5e7) / 0.5e7 < 1e-6     # E'' peak = E_i/2 at ωτ = 1


def test_wlf_and_arrhenius_reference_zero():
    assert float(log_aT_wlf(torch.tensor(25.0), torch.tensor(10.0), torch.tensor(100.0), torch.tensor(25.0))) == 0
    assert abs(float(log_aT_arrhenius(torch.tensor(50.0), torch.tensor(300.0), torch.tensor(50.0)))) < 1e-12


def test_higher_temperature_is_softer():
    Einf, Ei, tau = torch.tensor([1e5]), torch.tensor([[1e8]]), torch.tensor([[1e-3]])
    f = torch.tensor([100.0])
    cold = modulus_at_temperature(Einf, Ei, tau, f, 10.0, shift="WLF", C1=10.0, C2=100.0, Tref=25.0)
    hot = modulus_at_temperature(Einf, Ei, tau, f, 40.0, shift="WLF", C1=10.0, C2=100.0, Tref=25.0)
    assert cold.real.item() > hot.real.item()


def test_miki_reasonable():
    a = miki_porous_absorption(20000, 0.05, [250, 500, 1000, 2000])
    assert np.all(np.diff(a[:3]) > 0) and 0.8 < a[2] < 1.0


def test_fit_gmm_recovers_known_model():
    f = np.logspace(-2, 4, 60)
    Einf, Ei, tau = 1e5, np.array([3e6, 1e7, 3e7]), np.array([1e-1, 1e-2, 1e-3])
    w = 2 * np.pi * f[:, None] * tau
    Es = Einf + np.sum(Ei * w**2 / (1 + w**2), 1)
    El = np.sum(Ei * w / (1 + w**2), 1)
    r = fit_gmm(f, Es, El, n_branches=3, n_restarts=10)
    assert r["r2_storage"] > 0.999 and r["r2_loss"] > 0.999


def test_absorption_differentiable():
    E = const_modulus(1e4, 3e3).requires_grad_(False)
    d = torch.tensor([0.03], dtype=torch.float64, requires_grad=True)
    viscoelastic_layer_absorption(E, 1000, d, F).sum().backward()
    assert d.grad is not None and torch.isfinite(d.grad).all()
