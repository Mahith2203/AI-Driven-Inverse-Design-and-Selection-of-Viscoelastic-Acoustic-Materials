"""Rank real materials for a target noise spectrum, robustly over the operating temperature band."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from .library import material_absorption, material_young_modulus
from .noise import reflected_level_reduction_db, weighted_absorption
from .params import ParamSpace
from .viscoelastic import modulus_at_temperature


def rank_materials(library: pd.DataFrame, f, temps, w, target, constraints: dict, thickness_grid, oversample: int = 1) -> pd.DataFrame:
    """For every material, pick the thickness that maximises worst-case (over T) noise-weighted absorption
    under the constraints, then rank. Returns one row per material."""
    dmax = constraints.get("max_thickness", np.inf)
    mmax = constraints.get("max_surface_mass", np.inf)          # kg/m²
    out = []
    for _, row in library.iterrows():
        d_ok = [d for d in thickness_grid if d <= dmax + 1e-12]
        rho_eff = row["density"] if pd.notna(row["density"]) else 0.0
        d_ok = [d for d in d_ok if rho_eff * d <= mmax + 1e-12]
        if not d_ok:
            continue
        A = np.stack([material_absorption(row, f, T, d_ok, oversample) for T in temps], 1)   # (n_d, n_T, F)
        Aw = weighted_absorption(A, w)                                           # (n_d, n_T)
        worst = Aw.min(1)
        i = int(np.argmax(worst))
        a_best = A[i]
        wr = np.sqrt(np.sum(w * (a_best - target) ** 2, -1))
        out.append(dict(material_id=row["material_id"], name=row["name"], material_class=row["material_class"],
                        trade_name=row.get("trade_name"), manufacturer=row.get("manufacturer"),
                        best_thickness_mm=1000 * d_ok[i], surface_mass_kg_m2=rho_eff * d_ok[i] if rho_eff else np.nan,
                        Aw_worst=float(worst[i]), Aw_mean=float(Aw[i].mean()),
                        noise_reduction_db_worst=float(reflected_level_reduction_db(a_best, w).min()),
                        wrmse_to_target_worst=float(wr.max()), flags=row.get("flags", "")))
    df = pd.DataFrame(out).sort_values(["Aw_worst", "surface_mass_kg_m2"], ascending=[False, True]).reset_index(drop=True)
    df.index += 1
    df.index.name = "rank"
    return df


def property_gap(library: pd.DataFrame, theta_ideal, space: ParamSpace, f, T) -> pd.DataFrame:
    """How far each real viscoelastic material is from the AI-designed ideal: RMS difference of log10|E*| and
    of loss factor over the frequency band at temperature T."""
    p = space.unpack(theta_ideal[None])
    Ei = modulus_at_temperature(p["E_inf"], p["E_i"], p["tau_i"], torch.as_tensor(f), float(T), shift="WLF",
                                C1=p["C1"], C2=p["C2"], Tref=torch.tensor([space.Tref], dtype=torch.float64))[0].numpy()
    rows = []
    for _, row in library[library.material_class == "viscoelastic"].iterrows():
        Em = material_young_modulus(row, f, T)
        rows.append(dict(material_id=row["material_id"], name=row["name"],
                         stiffness_gap_decades=float(np.sqrt(np.mean((np.log10(np.abs(Em)) - np.log10(np.abs(Ei))) ** 2))),
                         loss_factor_gap=float(np.sqrt(np.mean((Em.imag / Em.real - Ei.imag / Ei.real) ** 2))),
                         median_E_material_Pa=float(np.median(np.abs(Em))), median_E_ideal_Pa=float(np.median(np.abs(Ei)))))
    return pd.DataFrame(rows).sort_values("stiffness_gap_decades").reset_index(drop=True)
