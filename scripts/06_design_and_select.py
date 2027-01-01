"""Step 6 — The problem statement end-to-end.

For each target noise spectrum (ESC-50 classes) and the 21–44 °C operating band:
  1. noise spectrum -> A-weighted frequency weights -> target absorption curve
  2. AI inverse design (direct / tandem / cVAE proposals + robust physics refinement) -> ideal material + thickness
  3. rank every real library material (thickness optimised, worst case over temperature, constraints applied)
  4. property gap: how far real viscoelastic polymers are from the ideal
"""
import numpy as np
import pandas as pd
from _common import setup

from acoustinv.config import save_json
from acoustinv.design import inverse_design
from acoustinv.library import material_absorption, material_young_modulus
from acoustinv.models import ConditionalVAE, ForwardSurrogate, InverseNet
from acoustinv.noise import load_noise_spectra, reflected_level_reduction_db, target_from_weights, weights_on_grid
from acoustinv.params import ParamSpace
from acoustinv.plotting import design_result, property_comparison
from acoustinv.selection import property_gap, rank_materials
from acoustinv.training import load_model
from acoustinv.viscoelastic import modulus_at_temperature

import torch

cfg = setup(__doc__)
P, M, R = cfg.path("processed"), cfg.path("models"), cfg.path("results")
space = ParamSpace.from_config(cfg)
p_dim, f, temps = space.dim, cfg.freqs, cfg.operating_temps
n_f = len(f)
dc, cons = cfg["design"], cfg["constraints"]
models = dict(
    direct=load_model(InverseNet, M / "direct_inverse.pt", n_freq=n_f, p_dim=p_dim, hidden=tuple(cfg["inverse"]["hidden"])),
    tandem=load_model(InverseNet, M / "tandem.pt", n_freq=n_f, p_dim=p_dim, hidden=tuple(cfg["inverse"]["hidden"])),
    tandem_surrogate=load_model(InverseNet, M / "tandem_surrogate.pt", n_freq=n_f, p_dim=p_dim, hidden=tuple(cfg["inverse"]["hidden"])),
    cvae=load_model(ConditionalVAE, M / "cvae.pt", n_freq=n_f, p_dim=p_dim, latent=cfg["cvae"]["latent"], hidden=tuple(cfg["cvae"]["hidden"])),
)
library = pd.read_csv(P / "material_library.csv")
spectra = load_noise_spectra(cfg.path("noise_spectra"))
grid = np.array(cons["thickness_grid_mm"], float) / 1000
summary = {}

for cls in dc["noise_classes"]:
    fb, L = spectra[cls]
    w = weights_on_grid(fb, L, f, a_weighted=dc["a_weighted"])
    target = target_from_weights(w, dc["target_alpha_max"], dc["target_alpha_min"], dc["target_gamma"])

    # ---- AI inverse design ----------------------------------------------------------------------
    res = inverse_design(models, space, cfg, target, w, dc["refine_top"])
    th = res["best"]["theta"]
    ideal = dict(zip(space.names, th.tolist()))
    ideal_alphas = res["best_alphas"]                                   # (nT, F)

    # ---- real-material ranking -------------------------------------------------------------------
    ranking = rank_materials(library, f, temps, w, target, cons, grid, space.oversample)
    ranking.to_csv(R / f"ranking_{cls}.csv")
    gap = property_gap(library, th, space, f, float(cfg["operating"]["T_design"]))
    gap.to_csv(R / f"property_gap_{cls}.csv", index=False)

    # ---- figures ---------------------------------------------------------------------------------
    top = {}
    for _, rr in ranking.head(3).iterrows():
        row = library[library.material_id == rr.material_id].iloc[0]
        top[f"#{_} {rr.material_id} ({rr.best_thickness_mm:.0f} mm)"] = np.stack(
            [material_absorption(row, f, T, [rr.best_thickness_mm / 1000], space.oversample)[0] for T in temps])
    design_result(f, w, target, ideal_alphas, temps, top, f"Noise: {cls}", R / "figures" / f"06_design_{cls}.png")
    p = space.unpack(th[None])
    E_id = modulus_at_temperature(p["E_inf"], p["E_i"], p["tau_i"], torch.as_tensor(f), float(cfg["operating"]["T_design"]),
                                  shift="WLF", C1=p["C1"], C2=p["C2"], Tref=torch.tensor([space.Tref], dtype=torch.float64))[0].numpy()
    mats = {r.material_id: material_young_modulus(r, f, cfg["operating"]["T_design"]) for _, r in library[library.material_class == "viscoelastic"].iterrows()}
    property_comparison(f, E_id, mats, cfg["operating"]["T_design"], R / "figures" / f"06_property_gap_{cls}.png")

    Aw_ideal = float(np.min(np.sum(ideal_alphas * w, -1)))
    summary[cls] = dict(
        peak_band_Hz=float(f[np.argmax(w)]),
        ideal=dict(thickness_mm=1000 * th[-1], density=th[2 * space.n_branches + 1],
                   E_at_design_T_median_Pa=float(np.median(np.abs(E_id))), loss_factor_median=float(np.median(E_id.imag / E_id.real)),
                   Aw_worst=Aw_ideal, noise_reduction_db_worst=float(reflected_level_reduction_db(ideal_alphas, w).min()),
                   wrmse_to_target_worst=float(res["best"]["wrmse_worst"]), source=res["best"]["source"], theta=ideal),
        inverse_by_source=res["by_source"],
        top_materials=ranking.head(5).reset_index().to_dict("records"),
        closest_viscoelastic_to_ideal=gap.head(3).to_dict("records"),
    )
    print(f"\n=== {cls}: peak noise band ≈ {summary[cls]['peak_band_Hz']:.0f} Hz")
    print(f"  AI ideal: d = {1000*th[-1]:.1f} mm, median |E*| = {summary[cls]['ideal']['E_at_design_T_median_Pa']:.3g} Pa, "
          f"η ≈ {summary[cls]['ideal']['loss_factor_median']:.2f}, worst-case A_w = {Aw_ideal:.3f} (from {res['best']['source']})")
    print(ranking.head(5)[["material_id", "material_class", "best_thickness_mm", "Aw_worst", "noise_reduction_db_worst"]].to_string())

save_json(summary, R / "design_summary.json")
