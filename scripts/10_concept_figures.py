"""Step 10 — Explanatory figures for the report/thesis (physics concepts, data balancing, noise spectra)."""
import matplotlib.pyplot as plt
import numpy as np
import torch
from _common import setup

from acoustinv.acoustics import air_properties, viscoelastic_layer_absorption
from acoustinv.dataset import load_split, sample_theta
from acoustinv.noise import a_weighting_db, load_noise_spectra, target_from_weights, weights_on_grid
from acoustinv.params import ParamSpace
from acoustinv.physics import absorption_numpy
from acoustinv.plotting import PALETTE, _save
from acoustinv.viscoelastic import gmm_complex_modulus, modulus_at_temperature

cfg = setup(__doc__)
F = cfg.path("results") / "figures"
f = np.logspace(-3, 6, 400)

# 1) Generalized Maxwell model: storage/loss modulus and loss factor, branch contributions
Einf, Ei, tau = torch.tensor([1e5]), torch.tensor([[2e8, 5e7, 1e7, 2e6, 5e5]]), torch.tensor([[1e-6, 1e-4, 1e-2, 1e0, 1e2]])
E = gmm_complex_modulus(Einf, Ei, tau, torch.tensor(f))[0].numpy()
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].loglog(f, E.real, color=PALETTE[0], lw=2, label="E′ (storage)")
ax[0].loglog(f, E.imag, color=PALETTE[1], lw=2, label="E″ (loss)")
for k in range(5):
    Ek = gmm_complex_modulus(torch.tensor([0.0]), Ei[:, k : k + 1], tau[:, k : k + 1], torch.tensor(f))[0].numpy()
    ax[0].loglog(f, Ek.imag, ":", color="gray", lw=0.8)
ax[0].set_ylim(1e3, 1e9); ax[0].set_xlabel("Frequency (Hz)"); ax[0].set_ylabel("Modulus (Pa)"); ax[0].legend()
ax[0].set_title("Generalized Maxwell model (dotted: single-branch E″)")
ax[1].semilogx(f, E.imag / E.real, color=PALETTE[2], lw=2); ax[1].set_xlabel("Frequency (Hz)"); ax[1].set_ylabel("Loss factor η = E″/E′")
ax[1].set_title("Loss factor")
_save(fig, F / "10_gmm_concept.png")

# 2) Time–temperature superposition (WLF)
fa = np.logspace(0, 4, 200)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
for i, T in enumerate([0, 15, 25, 35, 50]):
    E = modulus_at_temperature(Einf, Ei, tau, torch.tensor(fa), float(T), shift="WLF", C1=10.0, C2=100.0, Tref=25.0)[0].numpy()
    ax[0].loglog(fa, E.real, color=PALETTE[i], label=f"{T} °C"); ax[1].semilogx(fa, E.imag / E.real, color=PALETTE[i], label=f"{T} °C")
ax[0].set_xlabel("Frequency (Hz)"); ax[0].set_ylabel("E′ (Pa)"); ax[0].set_title("WLF shift (C1=10, C2=100 K, Tref=25 °C)"); ax[0].legend(fontsize=7)
ax[1].set_xlabel("Frequency (Hz)"); ax[1].set_ylabel("η"); ax[1].set_title("Damping moves with temperature")
_save(fig, F / "10_wlf_concept.png")

# 3) Impedance matching: absorption map vs stiffness and loss factor (semi-infinite) and vs stiffness & thickness at 1 kHz
_, _, Z0 = air_properties(20)
Es = np.logspace(2, 9, 200); etas = np.linspace(0.01, 1.5, 150)
EE, HH = np.meshgrid(Es, etas)
Zc = np.sqrt(1000 * EE * (1 + 1j * HH))
A_inf = 1 - np.abs((Zc - Z0) / (Zc + Z0)) ** 2
ds = np.logspace(np.log10(0.002), np.log10(0.08), 120)
A_d = np.zeros((len(ds), len(Es)))
for j, d in enumerate(ds):
    Ec = torch.tensor(Es * (1 + 0.5j), dtype=torch.complex128)[:, None]
    A_d[j] = viscoelastic_layer_absorption(Ec, np.full(len(Es), 1000.0), torch.full((len(Es),), d, dtype=torch.float64), np.array([1000.0])).numpy()[:, 0]
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6))
c0 = ax[0].contourf(EE, HH, A_inf, levels=np.linspace(0, 1, 21), cmap="soft"); ax[0].set_xscale("log")
ax[0].set_xlabel("|E′| (Pa), ρ = 1000 kg/m³"); ax[0].set_ylabel("loss factor η"); ax[0].set_title("Semi-infinite layer: α (impedance matching)")
plt.colorbar(c0, ax=ax[0], label="α")
for x, lab in [(2e6, "3M ISD 113\n(~MPa)"), (1.6e3, "AI ideal\n(~kPa)")]:
    ax[0].axvline(x, color="#374151", ls="--", lw=1); ax[0].text(x, 1.35, lab, color="#374151", fontsize=7, ha="center")
c1 = ax[1].contourf(Es, ds * 1000, A_d, levels=np.linspace(0, 1, 21), cmap="soft"); ax[1].set_xscale("log"); ax[1].set_yscale("log")
ax[1].set_xlabel("|E′| (Pa), η = 0.5"); ax[1].set_ylabel("thickness (mm)"); ax[1].set_title("Layer on rigid backing, 1 kHz")
plt.colorbar(c1, ax=ax[1], label="α")
_save(fig, F / "10_impedance_map.png")

# 4) Data balancing: peak-α distribution before/after
space = ParamSpace.from_config(cfg)
th = sample_theta(space, 20000, 7)
T = np.random.default_rng(7).uniform(*cfg["sampling"]["temperature"], 20000)
pk_raw = absorption_numpy(th, T, cfg.freqs, space).max(1)
pk_bal = load_split(cfg.path("processed") / "train.npz")["alpha"].max(1)
fig, ax = plt.subplots(figsize=(5.4, 3.2))
bins = np.linspace(0, 1, 41)
ax.hist(pk_raw, bins, alpha=0.75, density=True, label="uniform LHS", color=PALETTE[1])
ax.hist(pk_bal, bins, alpha=0.75, density=True, label="balanced (importance sampled)", color=PALETTE[0])
ax.set_yscale("log"); ax.set_xlabel("peak absorption of a sample"); ax.set_ylabel("density"); ax.set_title("Training-set balancing"); ax.legend()
_save(fig, F / "10_balancing.png")

# 5) Noise spectra and target construction
sp = load_noise_spectra(cfg.path("noise_spectra"))
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.4))
for i, (k, (fb, L)) in enumerate(sp.items()):
    ax[0].semilogx(fb, L, color=PALETTE[i % 8], ls="-" if i < 8 else "--", label=k)
ax[0].set_xlabel("1/3-octave band (Hz)"); ax[0].set_ylabel("relative level (dB)"); ax[0].set_ylim(-45, 0); ax[0].legend(fontsize=6, ncol=2)
ax[0].set_title("ESC-50 noise spectra (40 clips/class)")
fb, L = sp["engine"]
w = weights_on_grid(fb, L, cfg.freqs)
ax[1].semilogx(cfg.freqs, w / w.max(), color="gray", label="A-weighted energy weight (engine)")
ax[1].semilogx(cfg.freqs, target_from_weights(w), "--", color="#374151", lw=2, label="target α")
ax2 = ax[1].twinx(); ax2.semilogx(cfg.freqs, a_weighting_db(cfg.freqs), color=PALETTE[3], lw=0.8); ax2.set_ylabel("A-weighting (dB)", color=PALETTE[3])
ax[1].set_xlabel("Frequency (Hz)"); ax[1].set_title("Noise → weights → target"); ax[1].legend(fontsize=7, loc="upper left")
_save(fig, F / "10_noise_target.png")
print("concept figures written to", F)
