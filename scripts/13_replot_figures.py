"""Step 13 — Redraw the step 01/04/05/06 figures from saved results (no retraining, no re-optimisation).

Use after changing the plotting style. Training curves are redrawn from results/training_histories.json when it
exists (written by step 04); otherwise the existing PNG is recoloured to the current palette.
"""
import json

import numpy as np
import pandas as pd
import torch
from _common import ROOT, setup

from acoustinv.library import material_absorption, material_young_modulus
from acoustinv.models import ForwardSurrogate
from acoustinv.noise import load_noise_spectra, target_from_weights, weights_on_grid
from acoustinv.params import ParamSpace
from acoustinv.physics import absorption_numpy
from acoustinv.dataset import load_split
from acoustinv.plotting import PALETTE, design_result, forward_examples, inverse_comparison, property_comparison, training_curves
from acoustinv.training import load_model
from acoustinv.viscoelastic import modulus_at_temperature
from recolor import recolor_png

cfg = setup(__doc__)
P, M, R = cfg.path("processed"), cfg.path("models"), cfg.path("results")
FIG = R / "figures"
space = ParamSpace.from_config(cfg)
f, temps = cfg.freqs, cfg.operating_temps

# ---- step 04: forward examples + training curves ------------------------------------------------
te = load_split(P / "test.npz")
fwd = load_model(ForwardSurrogate, M / "forward.pt", p_dim=space.dim, n_freq=len(f), hidden=tuple(cfg["forward"]["hidden"]))
with torch.no_grad():
    pred = fwd(torch.as_tensor(te["theta_norm"]), torch.as_tensor(te["T_norm"])).numpy()
order = np.argsort(-te["alpha"].max(1))
idx = np.r_[order[:2], order[len(order) // 3: len(order) // 3 + 2], order[-200:-198]]
forward_examples(f, te["alpha"][idx], pred[idx], FIG / "04_forward_examples.png")
hp = R / "training_histories.json"
if hp.exists():
    training_curves(json.loads(hp.read_text()), FIG / "04_training_curves.png")
elif (FIG / "04_training_curves.png").exists():
    recolor_png(FIG / "04_training_curves.png")

# ---- step 05: inverse comparison ------------------------------------------------------------------
inverse_comparison(json.loads((R / "inverse_metrics.json").read_text())["results"], FIG / "05_inverse_comparison.png")

# ---- step 06: design results and property gaps -----------------------------------------------------
library = pd.read_csv(P / "material_library.csv")
spectra = load_noise_spectra(cfg.path("noise_spectra"))
ds = json.loads((R / "design_summary.json").read_text())
dc = cfg["design"]
for cls in dc["noise_classes"]:
    fb, L = spectra[cls]
    w = weights_on_grid(fb, L, f, a_weighted=dc["a_weighted"])
    target = target_from_weights(w, dc["target_alpha_max"], dc["target_alpha_min"], dc["target_gamma"])
    th = np.array([ds[cls]["ideal"]["theta"][n] for n in space.names], float)
    ideal_alphas = np.stack([absorption_numpy(th[None], float(T), f, space)[0] for T in temps])
    ranking = pd.read_csv(R / f"ranking_{cls}.csv")
    top = {}
    for _, rr in ranking.head(3).iterrows():
        row = library[library.material_id == rr.material_id].iloc[0]
        top[f"#{rr['rank']} {rr.material_id} ({rr.best_thickness_mm:.0f} mm)"] = np.stack(
            [material_absorption(row, f, T, [rr.best_thickness_mm / 1000], space.oversample)[0] for T in temps])
    design_result(f, w, target, ideal_alphas, temps, top, f"Noise: {cls}", FIG / f"06_design_{cls}.png")
    p = space.unpack(torch.as_tensor(th[None]))
    E_id = modulus_at_temperature(p["E_inf"], p["E_i"], p["tau_i"], torch.as_tensor(f), float(cfg["operating"]["T_design"]),
                                  shift="WLF", C1=p["C1"], C2=p["C2"], Tref=torch.tensor([space.Tref], dtype=torch.float64))[0].numpy()
    mats = {r.material_id: material_young_modulus(r, f, cfg["operating"]["T_design"])
            for _, r in library[library.material_class == "viscoelastic"].iterrows()}
    property_comparison(f, E_id, mats, cfg["operating"]["T_design"], FIG / f"06_property_gap_{cls}.png")
print("redrawn step 04/05/06 figures in", FIG)
