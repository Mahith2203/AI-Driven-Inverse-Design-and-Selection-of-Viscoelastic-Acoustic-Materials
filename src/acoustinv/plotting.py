"""Figures (matplotlib, headless)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Soft, muted palette (print-friendly; distinguishable in greyscale by lightness and line style)
PALETTE = ["#729fcf", "#e08e86", "#7fb99a", "#e3b874", "#a593cf", "#73b6c0", "#d497b6", "#9aa1a9"]
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# sequential map for contours / hexbins / ordered line families (cream -> sage -> soft blue -> slate)
SOFT_CMAP = LinearSegmentedColormap.from_list("soft", ["#fbf8ef", "#cfe3d4", "#9cc7c9", "#7b9fcf", "#5e6f9e"])
# diverging map for temperature families (soft blue -> cream -> soft coral)
SOFT_TEMP_CMAP = LinearSegmentedColormap.from_list("soft_temp", ["#6f9fd3", "#c9d9e8", "#f0d8c4", "#df8f86"])
for _name, _cm in (("soft", SOFT_CMAP), ("soft_temp", SOFT_TEMP_CMAP)):
    try:
        matplotlib.colormaps.register(_cm, name=_name)
    except (ValueError, AttributeError):
        pass
plt.rcParams.update({"figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9, "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
                     "axes.edgecolor": "#6b7280", "axes.labelcolor": "#374151", "xtick.color": "#4b5563",
                     "ytick.color": "#4b5563", "legend.framealpha": 0.85, "legend.edgecolor": "#d1d5db",
                     "patch.edgecolor": "white", "patch.linewidth": 0.6, "lines.linewidth": 1.6,
                     "image.cmap": "soft"})


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def training_curves(histories: dict, path: Path):
    fig, ax = plt.subplots(1, len(histories), figsize=(3.2 * len(histories), 2.8))
    ax = np.atleast_1d(ax)
    for a, (name, h) in zip(ax, histories.items()):
        e = [x["epoch"] for x in h]
        a.semilogy(e, [x["train"] for x in h], label="train")
        a.semilogy(e, [x["val"] for x in h], label="val")
        a.set_title(name); a.set_xlabel("epoch"); a.legend()
    _save(fig, path)


def forward_examples(f, alpha_true, alpha_pred, path: Path, n=6):
    fig, ax = plt.subplots(2, 3, figsize=(10, 5), sharex=True, sharey=True)
    for i, a in enumerate(ax.ravel()[:n]):
        a.semilogx(f, alpha_true[i], "-", color="#4b5563", lw=1.5, label="exact physics")
        a.semilogx(f, alpha_pred[i], "--", color=PALETTE[0], lw=1.5, label="surrogate")
        a.set_ylim(0, 1)
        if i == 0:
            a.legend()
    for a in ax[-1]:
        a.set_xlabel("Frequency (Hz)")
    for a in ax[:, 0]:
        a.set_ylabel("Absorption α")
    _save(fig, path)


def inverse_comparison(metrics: dict, path: Path):
    labels = {"direct": "Direct inverse", "tandem_surrogate": "Tandem (surrogate)", "tandem_physics": "Tandem (exact physics)",
              "cvae_best_of_K": "cVAE (best of K)", "tandem_physics+refine": "Tandem + physics refinement",
              "baseline_mean_curve": "Mean curve (no model)"}
    names = list(metrics)
    med = [metrics[k]["resim_rmse_median"] for k in names]
    mean = [metrics[k]["resim_rmse_mean"] for k in names]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.barh(y - 0.2, med, 0.4, color=PALETTE[0], label="median")
    ax.barh(y + 0.2, mean, 0.4, color=PALETTE[3], label="mean")
    for i, (a, b) in enumerate(zip(med, mean)):
        ax.text(a, i - 0.2, f" {a:.3f}", va="center", fontsize=7)
        ax.text(b, i + 0.2, f" {b:.3f}", va="center", fontsize=7)
    ax.set_yticks(y); ax.set_yticklabels([labels.get(k, k) for k in names]); ax.invert_yaxis()
    ax.set_xlabel("Re-simulation RMSE of α (exact physics, held-out targets)"); ax.legend(loc="lower right")
    ax.set_title("Does the proposed material reproduce the target?")
    _save(fig, path)


def design_result(f, w, target, ideal_alphas, temps, ranked_alphas: dict, title: str, path: Path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    a = ax[0]
    a.semilogx(f, target, "--", color="#4b5563", lw=2, label="target (from noise)")
    a.fill_between(f, ideal_alphas.min(0), ideal_alphas.max(0), color=PALETTE[0], alpha=0.35, label=f"AI-designed ideal ({temps[0]:.0f}–{temps[-1]:.0f} °C)")
    for i, (name, al) in enumerate(ranked_alphas.items()):
        a.semilogx(f, al.mean(0), color=PALETTE[(i + 1) % len(PALETTE)], lw=1.5, label=name)
    a.set_ylim(0, 1); a.set_xlabel("Frequency (Hz)"); a.set_ylabel("Absorption α"); a.set_title(title); a.legend(fontsize=7)
    b = ax[1]
    b.semilogx(f, w / w.max(), color="#6b7280")
    b.fill_between(f, 0, w / w.max(), color="#9ca3af", alpha=0.3)
    b.set_xlabel("Frequency (Hz)"); b.set_ylabel("Relative noise weight (A-weighted)"); b.set_title("Noise spectrum used as weight")
    _save(fig, path)


def property_comparison(f, E_ideal, materials: dict, T, path: Path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].loglog(f, np.abs(E_ideal), "-", color="#4b5563", lw=2, label="AI-designed ideal")
    ax[1].semilogx(f, E_ideal.imag / E_ideal.real, "-", color="#4b5563", lw=2, label="AI-designed ideal")
    for i, (n, E) in enumerate(materials.items()):
        ax[0].loglog(f, np.abs(E), color=PALETTE[(i + 1) % 8], label=n)
        ax[1].semilogx(f, E.imag / E.real, color=PALETTE[(i + 1) % 8], label=n)
    ax[0].set_ylabel("|E*| (Pa)"); ax[1].set_ylabel("Loss factor η")
    for a in ax:
        a.set_xlabel("Frequency (Hz)"); a.legend(fontsize=7)
    ax[0].set_title(f"Stiffness at {T:.0f} °C: ideal vs real"); ax[1].set_title("Damping: ideal vs real")
    _save(fig, path)


def porous_validation(f_meas, fits: dict, path: Path):
    fig, ax = plt.subplots(1, len(fits), figsize=(3 * len(fits), 2.8), sharey=True)
    for a, (name, d) in zip(np.atleast_1d(ax), fits.items()):
        a.semilogx(f_meas, d["measured"], ".", color="#6b7280", ms=2, label="measured (ISO 10534-2)")
        a.semilogx(f_meas, d["model"], "-", color=PALETTE[1], label="Miki fit")
        a.set_title(f"{name}\nR²={d['r2']:.2f}"); a.set_xlabel("Hz"); a.set_ylim(0, 1)
    np.atleast_1d(ax)[0].set_ylabel("α"); np.atleast_1d(ax)[0].legend(fontsize=6)
    _save(fig, path)
