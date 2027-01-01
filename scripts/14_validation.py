"""Step 14 — Validation metrics for the thesis chapter "Validation and Comparison with Published Work".

1. Physics vs measurement: Miki model against ISO 10534-2 data, judged against the measurement scatter (±1 SD).
2. Forward surrogate: metrics in the forms used by other studies (MSE, Pearson R, MAPE on α > 0.1).
3. Inverse models: share of held-out targets reproduced within RMSE 0.01 / 0.02 / 0.05.
Writes thesis/generated/validation_numbers.tex and results/figures/14_*.png.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from _common import ROOT, setup
from scipy.optimize import least_squares

from acoustinv.acoustics import miki_porous_absorption
from acoustinv.dataset import load_split
from acoustinv.models import ForwardSurrogate
from acoustinv.params import ParamSpace
from acoustinv.plotting import PALETTE, _save

cfg = setup(__doc__)
R, P, M = cfg.path("results"), cfg.path("processed"), cfg.path("models")
G = ROOT / "thesis" / "generated"; G.mkdir(parents=True, exist_ok=True)
mac = {}


def put(k, v, nd=3):
    mac[k] = f"{v:.{nd}f}" if isinstance(v, float) else str(v)


# ---- 1. porous physics vs measurement scatter --------------------------------------------------------
df = pd.read_csv(cfg.path("textile_absorption"))
band = (df.f_Hz >= 100) & (df.f_Hz <= 5000)
f = df.f_Hz[band].to_numpy()
pv = json.loads((R / "porous_validation.json").read_text())
mats = [c[:-5] for c in df.columns if c.endswith("_mean")]
fig, ax = plt.subplots(1, len(mats), figsize=(3.0 * len(mats), 2.9), sharey=True)
rows = []
for a_, m in zip(ax, mats):
    mean, sd = df[f"{m}_mean"][band].to_numpy(), df[f"{m}_sd"][band].to_numpy()
    model = miki_porous_absorption(pv[m]["sigma_Pa_s_m2"], pv[m]["fitted_thickness_mm"] / 1000, f)
    e = np.abs(model - mean)
    in1, in2 = float(np.mean(e <= sd + 1e-9)), float(np.mean(e <= 2 * sd + 1e-9))
    r = float(np.corrcoef(model, mean)[0, 1])
    rows.append(dict(panel=m, r2=pv[m]["r2"], rmse=pv[m]["rmse"], pearson=r, mean_sd=float(sd.mean()), within1sd=in1, within2sd=in2))
    a_.fill_between(f, mean - sd, mean + sd, color=PALETTE[7], alpha=0.35, lw=0, label="measured ±1 SD")
    a_.semilogx(f, mean, ".", color="#6b7280", ms=2, label="measured mean")
    a_.semilogx(f, model, "-", color=PALETTE[1] if pv[m]["r2"] < 0.6 else PALETTE[0], lw=1.6, label="Miki model")
    a_.set_title(f"{m}: R²={pv[m]['r2']:.2f}\n{100*in2:.0f}% of points within 2 SD", fontsize=8)
    a_.set_xlabel("Hz"); a_.set_ylim(0, 1.05)
ax[0].set_ylabel("α"); ax[0].legend(fontsize=6, loc="upper left")
_save(fig, R / "figures" / "14_porous_sd_check.png")
pt = pd.DataFrame(rows); pt.to_csv(R / "outputs" / "validation_porous.csv", index=False)
ok = pt[pt.r2 > 0.6]
put("val.porous.rmse.min", ok.rmse.min()); put("val.porous.rmse.max", ok.rmse.max())
put("val.porous.sd.mean", ok.mean_sd.mean()); put("val.porous.pearson.min", ok.pearson.min())
put("val.porous.in2.min", 100 * ok.within2sd.min(), 0); put("val.porous.in2.max", 100 * ok.within2sd.max(), 0)
put("val.porous.in1.min", 100 * ok.within1sd.min(), 0); put("val.porous.in1.max", 100 * ok.within1sd.max(), 0)
with open(G / "tab_porous_validation.tex", "w") as fh:
    fh.write("\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\nPanel & $R^2$ & Pearson $r$ & RMSE & mean SD & within 1 SD & within 2 SD\\\\\n\\midrule\n")
    for r in rows:
        fh.write(f"{r['panel']} & ${r['r2']:.2f}$ & {r['pearson']:.3f} & {r['rmse']:.3f} & {r['mean_sd']:.3f} & "
                 f"{100*r['within1sd']:.0f}\\% & {100*r['within2sd']:.0f}\\%\\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")

# ---- 2. forward surrogate in other studies' metrics ---------------------------------------------------
space = ParamSpace.from_config(cfg)
te = load_split(P / "test.npz")
fwd_ = torch.load(M / "forward.pt", weights_only=False)
fwd = ForwardSurrogate(p_dim=space.dim, n_freq=len(cfg.freqs), hidden=tuple(cfg["forward"]["hidden"]),
                       **({"act": cfg["forward"]["act"]} if "act" in cfg["forward"] else {}))
fwd.load_state_dict(fwd_["state_dict"]); fwd.eval()
with torch.no_grad():
    pred = fwd(torch.as_tensor(te["theta_norm"]), torch.as_tensor(te["T_norm"])).numpy()
y = te["alpha"]
put("val.fwd.mse", float(np.mean((pred - y) ** 2)), 5)
put("val.fwd.pearson", float(np.corrcoef(pred.ravel(), y.ravel())[0, 1]))
m = y > 0.1
put("val.fwd.mape", float(100 * np.mean(np.abs(pred[m] - y[m]) / y[m])), 1)
put("val.fwd.mapefrac", float(100 * m.mean()), 0)

# ---- 3. inverse: fraction within thresholds ---------------------------------------------------------
er = pd.read_csv(R / "outputs" / "resim_errors_per_target.csv")
key = {"Direct inverse": "direct", "Tandem (surrogate)": "tandemsurrogate", "Tandem (physics)": "tandemphysics",
       "cVAE (best of 32)": "cvae", "Tandem + refinement": "refine"}
thr = [0.01, 0.02, 0.05]
fig, ax = plt.subplots(figsize=(6.6, 3.0))
wb = 0.16
for j, (c, k) in enumerate(key.items()):
    fr = [float(np.mean(er[c] < t)) for t in thr]
    for t, v in zip(thr, fr):
        put(f"val.inv.{k}.below{int(round(t*100)):02d}", 100 * v, 0)
    ax.bar(np.arange(3) + (j - 2) * wb, [100 * v for v in fr], wb, color=PALETTE[j], label=c)
ax.set_xticks(range(3)); ax.set_xticklabels([f"RMSE < {t}" for t in thr]); ax.set_ylabel("% of held-out targets")
ax.set_ylim(0, 100); ax.legend(fontsize=7, ncol=2); ax.set_title("Share of targets reproduced within a given error (exact re-simulation)")
_save(fig, R / "figures" / "14_inverse_thresholds.png")
put("val.inv.n", len(er), 0)

(G / "validation_numbers.tex").write_text("% generated by scripts/14_validation.py — do not edit\n" +
                                          "\n".join(f"\\expandafter\\def\\csname res@{k}\\endcsname{{{v}}}" for k, v in sorted(mac.items())) + "\n")
print(json.dumps(mac, indent=1)); print(pt.round(3).to_string())

# ---- 4. failure illustration: optimiser exploiting resonances that fall on grid points --------------
from acoustinv.acoustics import viscoelastic_layer_absorption  # noqa: E402
from acoustinv.physics import band_mean, fine_grid  # noqa: E402

fg = np.asarray(cfg.freqs, float); k = space.oversample
dense = np.logspace(np.log10(fg[0]), np.log10(fg[-1]), 20000)


def alpha_const(E0, eta, d, ff):
    E = torch.full((1, len(ff)), complex(E0, E0 * eta), dtype=torch.complex128)
    return viscoelastic_layer_absorption(E, [1000.0], [d], ff)[0].numpy()


best = (-1, None)
for d in np.linspace(0.02, 0.08, 600):           # "optimiser": pick the thickness that maximises grid-point absorption
    s_ = alpha_const(5e6, 0.002, d, fg).mean()
    if s_ > best[0]:
        best = (s_, d)
d_ex = best[1]
a_dense, a_grid = alpha_const(5e6, 0.002, d_ex, dense), alpha_const(5e6, 0.002, d_ex, fg)
a_band = band_mean(alpha_const(5e6, 0.002, d_ex, fine_grid(fg, k))[None], k)[0]
fig, ax = plt.subplots(figsize=(7.2, 3.0))
ax.semilogx(dense, a_dense, color=PALETTE[7], lw=0.8, label=f"true absorption, dense (band-mean α = {np.trapezoid(a_dense, np.log(dense)) / np.log(dense[-1] / dense[0]):.3f})")
ax.semilogx(fg, a_grid, "o", color=PALETTE[1], ms=4, label=f"64-point grid only (mean α = {a_grid.mean():.3f})")
ax.semilogx(fg, a_band, "s-", color=PALETTE[0], ms=3, lw=1.2, label=f"band-averaged, k={k} (mean α = {a_band.mean():.3f})")
ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("α"); ax.set_ylim(0, 1.02); ax.legend(fontsize=7, loc="upper left")
ax.set_title(f"Failure: an optimiser tuned d = {1000*d_ex:.1f} mm so narrow resonances hit grid points")
_save(fig, R / "figures" / "14_grid_exploitation.png")
mac["val.fail.grid.agrid"] = f"{a_grid.mean():.3f}"; mac["val.fail.grid.aband"] = f"{a_band.mean():.3f}"
mac["val.fail.grid.adense"] = f"{np.trapezoid(a_dense, np.log(dense)) / np.log(dense[-1] / dense[0]):.3f}"
(G / "validation_numbers.tex").write_text("% generated by scripts/14_validation.py — do not edit\n" +
                                          "\n".join(f"\\expandafter\\def\\csname res@{k_}\\endcsname{{{v}}}" for k_, v in sorted(mac.items())) + "\n")
print("grid", mac["val.fail.grid.agrid"], "band", mac["val.fail.grid.aband"], "dense", mac["val.fail.grid.adense"])
