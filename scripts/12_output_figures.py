"""Step 12 — Output figures: what the trained framework produces.

  12_forward_parity.png         surrogate vs exact physics (parity + error vs frequency)
  12_inverse_examples.png       held-out targets and the absorption of each model's proposed material
  12_resim_cdf.png              distribution of re-simulation errors per inverse model
  12_nonuniqueness.png          cVAE: many different materials that satisfy one target
  12_ideal_properties.png       designed material for every noise source: E'(f), eta(f), alpha(f) over 21–44 °C
  12_ranking_bars.png           worst-case A_w of every library material for every noise source
  12_thickness_charts.png       design charts: A_w vs thickness for the real materials
  12_temperature_robustness.png A_w vs temperature for the ideal design and the best real materials
  results/outputs/*.csv, thesis/generated/tab_ideal_params.tex   design specification sheets
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from _common import ROOT, setup

from acoustinv.dataset import load_split
from acoustinv.library import material_absorption
from acoustinv.models import ConditionalVAE, ForwardSurrogate, InverseNet
from acoustinv.noise import load_noise_spectra, weighted_absorption, weights_on_grid
from acoustinv.params import ParamSpace
from acoustinv.physics import PhysicsForward, absorption_from_theta, absorption_numpy
from acoustinv.plotting import PALETTE, _save
from acoustinv.training import load_model
from acoustinv.viscoelastic import modulus_at_temperature

cfg = setup(__doc__)
R, M, P = cfg.path("results"), cfg.path("models"), cfg.path("processed")
FIG, OUT = R / "figures", R / "outputs"
OUT.mkdir(exist_ok=True)
space = ParamSpace.from_config(cfg)
f, temps, p_dim, n_f = cfg.freqs, cfg.operating_temps, space.dim, len(cfg.freqs)
te = load_split(P / "test.npz")
H = tuple(cfg["inverse"]["hidden"])
fwd = load_model(ForwardSurrogate, M / "forward.pt", p_dim=p_dim, n_freq=n_f, hidden=tuple(cfg["forward"]["hidden"]))
models = {"Direct inverse": load_model(InverseNet, M / "direct_inverse.pt", n_freq=n_f, p_dim=p_dim, hidden=H),
          "Tandem (surrogate)": load_model(InverseNet, M / "tandem_surrogate.pt", n_freq=n_f, p_dim=p_dim, hidden=H),
          "Tandem (physics)": load_model(InverseNet, M / "tandem.pt", n_freq=n_f, p_dim=p_dim, hidden=H)}
cvae = load_model(ConditionalVAE, M / "cvae.pt", n_freq=n_f, p_dim=p_dim, latent=cfg["cvae"]["latent"], hidden=tuple(cfg["cvae"]["hidden"]))
phys = PhysicsForward(space, cfg)
torch.manual_seed(0)

# ------------------------------------------------------------------ 1. forward parity
with torch.no_grad():
    pred = fwd(torch.as_tensor(te["theta_norm"]), torch.as_tensor(te["T_norm"])).numpy()
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
hb = ax[0].hexbin(te["alpha"].ravel(), pred.ravel(), gridsize=60, bins="log", cmap="soft", mincnt=1)
ax[0].plot([0, 1], [0, 1], "w--", lw=1); ax[0].set_xlabel("exact physics α"); ax[0].set_ylabel("surrogate α")
ax[0].set_title(f"Parity, all {te['alpha'].size:,} test values"); plt.colorbar(hb, ax=ax[0], label="count (log)")
err = np.abs(pred - te["alpha"])
ax[1].semilogx(f, err.mean(0), color=PALETTE[0], label="mean |error|")
ax[1].semilogx(f, np.percentile(err, 95, 0), color=PALETTE[1], ls="--", label="95th percentile")
ax[1].semilogx(f, te["alpha"].mean(0), color="gray", ls=":", label="mean α (reference)")
ax[1].set_xlabel("Frequency (Hz)"); ax[1].set_ylabel("absolute error"); ax[1].set_title("Surrogate error vs frequency"); ax[1].legend()
_save(fig, FIG / "12_forward_parity.png")

# ------------------------------------------------------------------ 2/3. inverse examples and error distributions
n = 300
idx = np.random.default_rng(1).choice(len(te["alpha"]), n, replace=False)
A, Tn, T = (torch.as_tensor(te[k][idx]) for k in ("alpha", "T_norm", "T"))
resim, errs = {}, {}
with torch.no_grad():
    for name, m in models.items():
        u = m(A, Tn).numpy()
        resim[name] = absorption_numpy(space.denormalize(np.clip(u, 1e-4, 1 - 1e-4)), T.numpy().astype(float), f, space)
    K = 32
    S = cvae.sample(A, Tn, K)
    pr = phys(S.reshape(-1, p_dim), Tn.repeat_interleave(K)).view(n, K, -1)
    best = torch.argmin(((pr - A[:, None]) ** 2).mean(-1), 1)
    resim["cVAE (best of 32)"] = pr[torch.arange(n), best].numpy()
    u0 = np.clip(models["Tandem (physics)"](A, Tn).numpy(), 1e-4, 1 - 1e-4)
z = torch.tensor(np.log(u0 / (1 - u0)), dtype=torch.float64, requires_grad=True)
b = torch.as_tensor(space.bounds)
opt = torch.optim.Adam([z], lr=cfg["design"]["refine_lr"])
for _ in range(cfg["design"]["refine_steps"]):
    th = b[:, 0] + torch.sigmoid(z) * (b[:, 1] - b[:, 0])
    loss = torch.mean((absorption_from_theta(th, T.double(), f, space) - A.double()) ** 2)
    opt.zero_grad(); loss.backward(); opt.step()
resim["Tandem + refinement"] = absorption_numpy((b[:, 0] + torch.sigmoid(z) * (b[:, 1] - b[:, 0])).detach().numpy(), T.numpy().astype(float), f, space)
for k, v in resim.items():
    errs[k] = np.sqrt(np.mean((v - A.numpy()) ** 2, 1))
pd.DataFrame(errs).to_csv(OUT / "resim_errors_per_target.csv", index=False)

peak = A.numpy().max(1)
pick = [int(np.argsort(np.abs(peak - q))[0]) for q in (0.95, 0.75, 0.5, 0.3)]
fig, ax = plt.subplots(2, 2, figsize=(10.5, 6.2), sharex=True, sharey=True)
for a_, i in zip(ax.ravel(), pick):
    a_.semilogx(f, A[i].numpy(), "-", color="#374151", lw=2.4, label="target")
    for j, (k, v) in enumerate(resim.items()):
        a_.semilogx(f, v[i], color=PALETTE[j], lw=1.2, ls="--" if k.startswith("Direct") else "-", label=f"{k} ({errs[k][i]:.3f})")
    a_.set_ylim(0, 1); a_.set_title(f"held-out target, T = {float(T[i]):.0f} °C", fontsize=9); a_.legend(fontsize=6, loc="upper left")
for a_ in ax[-1]:
    a_.set_xlabel("Frequency (Hz)")
for a_ in ax[:, 0]:
    a_.set_ylabel("absorption α")
_save(fig, FIG / "12_inverse_examples.png")

fig, ax = plt.subplots(figsize=(6.2, 3.6))
for j, (k, e) in enumerate(errs.items()):
    s = np.sort(e)
    ax.semilogx(s, np.arange(1, len(s) + 1) / len(s), color=PALETTE[j], lw=1.8, ls="--" if k.startswith("Direct") else "-", label=k)
ax.axvline(0.05, color="gray", ls=":", lw=1); ax.text(0.052, 0.05, "0.05", color="gray", fontsize=7)
ax.set_xlabel("re-simulation RMSE (exact physics)"); ax.set_ylabel("share of targets ≤ x"); ax.set_title(f"Error distribution, {n} held-out targets")
ax.legend(fontsize=7, loc="upper left")
_save(fig, FIG / "12_resim_cdf.png")

# ------------------------------------------------------------------ 4. non-uniqueness
i = pick[1]
with torch.no_grad():
    Sm = cvae.sample(A[i : i + 1], Tn[i : i + 1], 200)[0]
    al = phys(Sm, Tn[i].repeat(200)).numpy()
e = np.sqrt(np.mean((al - A[i].numpy()) ** 2, 1))
good = np.argsort(e)[:12]
thg = space.denormalize(Sm.numpy()[good].astype(float))
pp = space.unpack(thg)
Eg = modulus_at_temperature(pp["E_inf"], pp["E_i"], pp["tau_i"], torch.as_tensor(f), float(T[i]), shift="WLF", C1=pp["C1"], C2=pp["C2"],
                            Tref=torch.full((len(good),), space.Tref, dtype=torch.float64)).numpy()
cm = plt.get_cmap('soft')(0.2 + 0.8 * np.linspace(0, 0.9, len(good)))
fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
ax[0].semilogx(f, A[i].numpy(), "-", color="#374151", lw=2.5, label="target")
for c, a_ in zip(cm, al[good]):
    ax[0].semilogx(f, a_, color=c, lw=1)
ax[0].set_ylim(0, 1); ax[0].set_xlabel("Frequency (Hz)"); ax[0].set_ylabel("α"); ax[0].set_title("12 cVAE candidates: absorption"); ax[0].legend()
for c, Ei in zip(cm, Eg):
    ax[1].loglog(f, np.abs(Ei), color=c, lw=1); ax[2].semilogx(f, Ei.imag / Ei.real, color=c, lw=1)
ax[1].set_xlabel("Frequency (Hz)"); ax[1].set_ylabel("|E*| (Pa)"); ax[1].set_title("…from different stiffness curves")
ax[2].set_xlabel("Frequency (Hz)"); ax[2].set_ylabel("loss factor η"); ax[2].set_title("…and different damping")
for c, d_, rho in zip(cm, thg[:, -1], thg[:, 2 * space.n_branches + 1]):
    pass
ax[1].text(0.02, 0.02, f"thickness {1000*thg[:, -1].min():.0f}–{1000*thg[:, -1].max():.0f} mm\ndensity {thg[:, -4].min():.0f}–{thg[:, -4].max():.0f} kg/m³",
           transform=ax[1].transAxes, fontsize=7, va="bottom")
_save(fig, FIG / "12_nonuniqueness.png")

# ------------------------------------------------------------------ design outputs
ds = json.load(open(R / "design_summary.json"))
lib = pd.read_csv(P / "material_library.csv")
sp = load_noise_spectra(cfg.path("noise_spectra"))
classes = list(ds)
Tfine = np.linspace(cfg["operating"]["T_min"], cfg["operating"]["T_max"], 12)
fig, ax = plt.subplots(len(classes), 3, figsize=(12, 2.7 * len(classes)))
spec_rows = []
for r, cls in enumerate(classes):
    th = np.array([ds[cls]["ideal"]["theta"][k] for k in space.names])[None]
    p = space.unpack(th)
    cmT = plt.get_cmap('soft_temp')(np.linspace(0, 1, len(temps)))
    for c, Tt in zip(cmT, temps):
        E = modulus_at_temperature(p["E_inf"], p["E_i"], p["tau_i"], torch.as_tensor(f), float(Tt), shift="WLF", C1=p["C1"], C2=p["C2"],
                                   Tref=torch.tensor([space.Tref], dtype=torch.float64))[0].numpy()
        al = absorption_from_theta(torch.as_tensor(th), float(Tt), f, space)[0].detach().numpy()
        ax[r, 0].loglog(f, E.real, color=c, label=f"{Tt:.0f} °C"); ax[r, 1].semilogx(f, E.imag / E.real, color=c); ax[r, 2].semilogx(f, al, color=c)
    ax[r, 0].set_ylabel(f"{cls.replace('_', ' ')}\nE′ (Pa)"); ax[r, 1].set_ylabel("η"); ax[r, 2].set_ylabel("α"); ax[r, 2].set_ylim(0, 1)
    if r == 0:
        ax[r, 0].legend(fontsize=6); ax[r, 0].set_title("Designed storage modulus"); ax[r, 1].set_title("Designed loss factor"); ax[r, 2].set_title("Resulting absorption")
    i_ = ds[cls]["ideal"]
    spec = dict(noise=cls, thickness_mm=i_["thickness_mm"], density=i_["density"], **{k: v for k, v in i_["theta"].items() if k not in ("density", "thickness")},
                Aw_worst=i_["Aw_worst"], dL_dB=i_["noise_reduction_db_worst"])
    spec_rows.append(spec)
for a_ in ax[-1]:
    a_.set_xlabel("Frequency (Hz)")
_save(fig, FIG / "12_ideal_properties.png")
spec = pd.DataFrame(spec_rows)
spec.to_csv(OUT / "ideal_material_specifications.csv", index=False)

# LaTeX spec table (Prony parameters of the designed materials)
n_b = space.n_branches
lines = ["\\begin{tabular}{@{}l" + "r" * len(classes) + "@{}}", "\\toprule", "Parameter & " + " & ".join(c.replace("_", " ").capitalize() for c in classes) + "\\\\", "\\midrule"]
rowsdef = [("Thickness $d$ [mm]", lambda s: f"{s['thickness_mm']:.1f}"), ("Density $\\rho$ [kg/m$^3$]", lambda s: f"{s['density']:.0f}"),
           ("$E_\\infty$ [Pa]", lambda s: f"{10**s['log10_E_inf']:.0f}")]
rowsdef += [(f"$E_{k}$ [Pa]", (lambda k: lambda s: f"{10**s[f'log10_E{k}']:.0f}")(k)) for k in range(1, n_b + 1)]
rowsdef += [(f"$\\tau_{k}$ [s]", (lambda k: lambda s: "$" + f"{10**s[f'log10_tau{k}']:.1e}".replace("e-0", "\\times10^{-").replace("e+0", "\\times10^{") + "}$")(k)) for k in range(1, n_b + 1)]
rowsdef += [("WLF $C_1$", lambda s: f"{s['C1']:.2f}"), ("WLF $C_2$ [K]", lambda s: f"{s['C2']:.1f}"),
            ("Worst-case $A_w$", lambda s: f"{s['Aw_worst']:.3f}"), ("$\\Delta L$ [dB]", lambda s: f"{s['dL_dB']:.2f}")]
for lab, fn in rowsdef:
    lines.append(lab + " & " + " & ".join(fn(s) for s in spec_rows) + "\\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
(ROOT / "thesis" / "generated" / "tab_ideal_params.tex").write_text("\n".join(lines) + "\n")

# ranking bars
fig, ax = plt.subplots(figsize=(10, 3.8))
mats = list(pd.read_csv(R / f"ranking_{classes[0]}.csv").material_id)
x = np.arange(len(mats)); wbar = 0.8 / len(classes)
for j, cls in enumerate(classes):
    rk = pd.read_csv(R / f"ranking_{cls}.csv").set_index("material_id")
    ax.bar(x + j * wbar - 0.4 + wbar / 2, [max(rk.loc[m, "Aw_worst"], 1e-6) for m in mats], wbar, color=PALETTE[j], label=cls.replace("_", " "))
for j, cls in enumerate(classes):
    ax.axhline(ds[cls]["ideal"]["Aw_worst"], color=PALETTE[j], ls=":", lw=1)
ax.set_yscale("log"); ax.set_ylim(1e-6, 1.2); ax.set_xticks(x); ax.set_xticklabels(mats, rotation=25, ha="right", fontsize=8)
ax.set_ylabel("worst-case $A_w$ (log)"); ax.set_title("Ranking of the real-material library (dotted: AI-designed ideal layer)"); ax.legend(fontsize=7, ncol=4)
_save(fig, FIG / "12_ranking_bars.png")

# thickness design charts + temperature robustness
dgrid = np.array(cfg["constraints"]["thickness_grid_mm"], float) / 1000
show = ["TEX-POLYESTER", "TEX-WOOL", "TEX-MIXED", "TEX-LINEN", "3M-ISD113"]
fig, ax = plt.subplots(2, 2, figsize=(10.5, 6.2), sharex=True)
fig2, ax2 = plt.subplots(2, 2, figsize=(10.5, 6.2), sharex=True)
rows_t = []
for a_, a2, cls in zip(ax.ravel(), ax2.ravel(), classes):
    fb, L = sp[cls]
    w = weights_on_grid(fb, L, f, a_weighted=cfg["design"]["a_weighted"])
    for j, mid in enumerate(show):
        row = lib[lib.material_id == mid].iloc[0]
        Aw = np.array([weighted_absorption(material_absorption(row, f, Tt, dgrid, space.oversample), w) for Tt in temps]).min(0)
        a_.plot(1000 * dgrid, Aw, "o-", ms=3, color=PALETTE[j], label=mid)
        rows_t += [dict(noise=cls, material=mid, thickness_mm=1000 * d_, Aw_worst=v) for d_, v in zip(dgrid, Aw)]
        dbest = ds[cls]["top_materials"]
        dsel = [t["best_thickness_mm"] for t in dbest if t["material_id"] == mid]
        dsel = dsel[0] / 1000 if dsel else dgrid[np.argmax(Aw)]
        AT = [weighted_absorption(material_absorption(row, f, Tt, [dsel], space.oversample)[0], w) for Tt in Tfine]
        a2.plot(Tfine, AT, "-", color=PALETTE[j], label=f"{mid} ({1000*dsel:.0f} mm)")
    th = np.array([ds[cls]["ideal"]["theta"][k] for k in space.names])[None]
    ATi = [float(weighted_absorption(absorption_from_theta(torch.as_tensor(th), float(Tt), f, space)[0].detach().numpy(), w)) for Tt in Tfine]
    a2.plot(Tfine, ATi, "--", color="#374151", lw=2, label=f"AI ideal ({ds[cls]['ideal']['thickness_mm']:.0f} mm)")
    a_.axhline(ds[cls]["ideal"]["Aw_worst"], color="#374151", ls="--", lw=1.2, label="AI ideal (any d ≤ 80 mm)")
    a_.set_title(cls.replace("_", " ")); a2.set_title(cls.replace("_", " "))
    a_.set_ylabel("worst-case $A_w$"); a2.set_ylabel("$A_w$"); a2.set_yscale("log"); a2.set_ylim(5e-3, 1.1)
ax[0, 0].legend(fontsize=6); ax2[0, 0].legend(fontsize=6)
for a_ in ax[-1]:
    a_.set_xlabel("thickness (mm)")
for a_ in ax2[-1]:
    a_.set_xlabel("temperature (°C)")
fig.suptitle("Design charts: worst-case noise absorption vs thickness (21–44 °C)", fontsize=10)
fig2.suptitle("Temperature robustness at the selected thickness", fontsize=10)
_save(fig, FIG / "12_thickness_charts.png"); _save(fig2, FIG / "12_temperature_robustness.png")
pd.DataFrame(rows_t).to_csv(OUT / "design_charts_Aw_vs_thickness.csv", index=False)
print("output figures and specs written")
