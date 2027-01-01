"""Step 9 — Figures for the fine-tuning study (reads results/study/*.csv)."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _common import setup

from acoustinv.plotting import PALETTE, _save

cfg = setup(__doc__)
D = cfg.path("results") / "study"
F = cfg.path("results") / "figures"
rd = lambda n: pd.read_csv(D / n) if (D / n).exists() else None

a = rd("forward_arch.csv")
if a is not None:
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for i, w in enumerate(sorted(a.width.unique())):
        s = a[a.width == w].sort_values("depth")
        ax[0].plot(s.depth, s.r2, "o-", color=PALETTE[i], label=f"width {w}")
        ax[1].plot(s.params, s.rmse, "o", color=PALETTE[i], label=f"width {w}")
        for _, r in s.iterrows():
            ax[1].annotate(f"{r.depth}L", (r.params, r.rmse), fontsize=6, xytext=(3, 2), textcoords="offset points")
    ax[0].set_xlabel("hidden layers"); ax[0].set_ylabel("test R²"); ax[0].set_title("Forward surrogate: depth × width"); ax[0].legend()
    ax[1].set_xscale("log"); ax[1].set_xlabel("trainable parameters"); ax[1].set_ylabel("test RMSE"); ax[1].set_title("Accuracy vs model size")
    _save(fig, F / "08_forward_arch.png")
    curves = json.load(open(D / "forward_arch_curves.json"))
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for i, (k, h) in enumerate(curves.items()):
        if k.endswith("x256") or k in ("4x128", "4x512"):
            ax.semilogy([x["epoch"] for x in h], [x["val"] for x in h], color=PALETTE[i % 8], label=k)
    ax.set_xlabel("epoch"); ax.set_ylabel("validation loss"); ax.set_title("Training curves (selected architectures)"); ax.legend(fontsize=7)
    _save(fig, F / "08_forward_arch_curves.png")

for name, col, title in (("forward_act.csv", "tag", "Activation function"), ("forward_loss.csv", "tag", "Loss function")):
    t = rd(name)
    if t is not None:
        fig, ax = plt.subplots(figsize=(4.2, 3))
        ax.bar(t[col], t.r2, color=PALETTE[: len(t)])
        for i, v in enumerate(t.r2):
            ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_ylabel("test R²"); ax.set_title(f"Forward surrogate: {title.lower()}"); ax.set_ylim(min(0, t.r2.min()) , 1)
        _save(fig, F / f"08_{name[:-4]}.png")

t = rd("forward_data.csv")
if t is not None:
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    ax.semilogx(t.n_train, t.rmse, "o-", color=PALETTE[0])
    ax2 = ax.twinx(); ax2.semilogx(t.n_train, t.r2, "s--", color=PALETTE[1]); ax2.set_ylabel("R²", color=PALETTE[1])
    ax.set_xlabel("training samples"); ax.set_ylabel("test RMSE", color=PALETTE[0]); ax.set_title("Learning curve (forward surrogate)")
    _save(fig, F / "08_forward_data.png")

t = rd("tandem_arch.csv")
if t is not None:
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.barh(t.tag, t.resim_rmse_median, color=[PALETTE[1] if s.startswith("direct") else PALETTE[0] for s in t.tag])
    for i, v in enumerate(t.resim_rmse_median):
        ax.text(v, i, f" {v:.4f}", va="center", fontsize=8)
    ax.set_xlabel("median re-simulation RMSE (exact physics)"); ax.set_title("Inverse network architecture (tandem) vs direct inverse")
    _save(fig, F / "08_tandem_arch.png")

t = rd("tandem_lambda.csv")
if t is not None:
    fig, ax = plt.subplots(figsize=(4.4, 3))
    ax.plot(range(len(t)), t.resim_rmse_median, "o-", label="median"); ax.plot(range(len(t)), t.resim_rmse_mean, "s--", label="mean")
    ax.set_xticks(range(len(t))); ax.set_xticklabels([str(x) for x in t.lam])
    ax.set_xlabel("θ-supervision weight λ"); ax.set_ylabel("re-simulation RMSE"); ax.set_title("Tandem loss weighting"); ax.legend()
    _save(fig, F / "08_tandem_lambda.png")

t = rd("cvae.csv")
if t is not None:
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for i, lat in enumerate(sorted(t.latent.unique())):
        s = t[t.latent == lat]
        ax[0].plot(s.free_bits, s.diversity, "o-", color=PALETTE[i], label=f"latent {lat}")
        ax[1].plot(s.free_bits, s.best_of_K_median, "o-", color=PALETTE[i], label=f"latent {lat}: best of K")
        ax[1].plot(s.free_bits, s.single_sample_median, "x:", color=PALETTE[i], label=f"latent {lat}: single sample")
    ax[0].set_xlabel("free bits (nats / latent dim)"); ax[0].set_ylabel("candidate diversity"); ax[0].set_title("Posterior collapse vs free bits"); ax[0].legend()
    ax[1].set_xlabel("free bits (nats / latent dim)"); ax[1].set_ylabel("median re-simulation RMSE"); ax[1].set_title("Accuracy of cVAE candidates"); ax[1].legend(fontsize=6)
    _save(fig, F / "08_cvae.png")

t = rd("refine.csv")
if t is not None:
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    x = np.maximum(t.steps, 1)
    ax.semilogx(x, t.resim_rmse_median, "o-", label="median"); ax.semilogx(x, t.resim_rmse_mean, "s--", label="mean")
    ax.set_xlabel("refinement steps (0 plotted at 1)"); ax.set_ylabel("re-simulation RMSE"); ax.set_title("Physics refinement of tandem proposals"); ax.legend()
    _save(fig, F / "08_refine.png")

t = rd("branches.csv")
if t is not None:
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    s = t[t.study == "fit_3M_ISD113"]
    ax[0].plot(s.n_branches, s.r2_storage, "o-", label="G′"); ax[0].plot(s.n_branches, s.r2_loss, "s--", label="G″")
    ax[0].set_xlabel("Maxwell branches"); ax[0].set_ylabel("R² (log modulus)"); ax[0].set_title("Fit of real 3M ISD 113 data"); ax[0].legend()
    s = t[t.study == "design_capacity_engine"]
    ax[1].bar(s.n_branches.astype(str), s.best_Aw_worst, color=PALETTE[2])
    ax[1].set_xlabel("Maxwell branches"); ax[1].set_ylabel("best worst-case A_w"); ax[1].set_title("Design capacity (engine noise)")
    _save(fig, F / "08_branches.png")
print("figures written to", F)
