"""Real-material library: build from the curated workbook, and evaluate each material with exact physics."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from .acoustics import miki_porous_absorption, viscoelastic_layer_absorption
from .viscoelastic import modulus_at_temperature, shear_to_young

MAX_BRANCHES = 8


def build_library(workbook: Path, overrides_yaml: Path, porous_fits: pd.DataFrame | None = None):
    """Read the 'Polymer Library' sheet, apply documented overrides/assumptions, keep only materials whose
    acoustic behaviour can be computed. Returns (included, excluded) DataFrames."""
    lib = pd.read_excel(workbook, sheet_name="Polymer Library")
    lib = lib[lib["Material_ID"].notna()]
    ov = yaml.safe_load(open(overrides_yaml)) or {}
    defaults, per = ov.get("defaults", {}), ov.get("materials", {})
    inc, exc = [], []
    for _, r in lib.iterrows():
        mid = r["Material_ID"]
        o = per.get(mid, {})
        if o.get("exclude"):
            exc.append(dict(material_id=mid, name=r["Material name"], reason=o["exclude"]))
            continue
        Ms = [r.get(f"M{k} (Pa)") for k in range(1, 6)]
        taus = [r.get(f"τ{k} (s)") for k in range(1, 6)]
        if pd.isna(r.get("M_inf (Pa)")) or any(pd.isna(x) for x in Ms + taus):
            exc.append(dict(material_id=mid, name=r["Material name"], reason="No Prony/GMM parameters in the library (tabulated points only)."))
            continue
        flags = []
        rho = r.get("Density ρ (kg/m³)")
        if pd.isna(rho):
            rho = o.get("density")
            flags.append(f"density assumed {rho} kg/m³ ({o.get('density_note', 'not reported in source')})")
        shift = o.get("shift_model", "WLF")
        C1, C2 = r.get("WLF C1"), r.get("WLF C2 (K)")
        if shift == "WLF" and (pd.isna(C1) or pd.isna(C2)):
            C1, C2 = o.get("C1"), o.get("C2")
            flags.append("WLF constants from overrides")
        if o.get("flag"):
            flags.append(o["flag"])
        mode = str(r.get("Measurement mode", ""))
        row = dict(material_id=mid, name=r["Material name"], material_class="viscoelastic",
                   trade_name=r.get("Trade name / grade"), manufacturer=r.get("Manufacturer"), source=r.get("Source citation"),
                   mode="shear" if mode.lower().startswith("shear") else "tension", nu=o.get("nu", defaults.get("nu", 0.49)),
                   n_branches=5, E_inf=float(r["M_inf (Pa)"]), density=float(rho), shift_model=shift,
                   C1=float(C1) if C1 is not None and not pd.isna(C1) else np.nan, C2=float(C2) if C2 is not None and not pd.isna(C2) else np.nan,
                   Tref=float(r["T_ref (°C)"]), Ea_kJmol=o.get("Ea_kJmol", np.nan), sigma=np.nan,
                   fit_r2=r.get("Fit R²"), cost_inr_per_kg=r.get("Cost (₹/kg)"), available_india=r.get("Available in India?"),
                   flags="; ".join(flags))
        for k in range(MAX_BRANCHES):
            row[f"E{k+1}"] = float(Ms[k]) if k < 5 else np.nan
            row[f"tau{k+1}"] = float(taus[k]) if k < 5 else np.nan
        inc.append(row)
    df = pd.DataFrame(inc)
    if porous_fits is not None and len(porous_fits):
        df = pd.concat([df, porous_fits], ignore_index=True)
    return df, pd.DataFrame(exc)


def _vis_tensors(row):
    n = int(row["n_branches"])
    E_i = torch.tensor([[row[f"E{k+1}"] for k in range(n)]], dtype=torch.float64)
    tau = torch.tensor([[row[f"tau{k+1}"] for k in range(n)]], dtype=torch.float64)
    return torch.tensor([row["E_inf"]], dtype=torch.float64), E_i, tau


def material_young_modulus(row, f, T) -> np.ndarray:
    """Complex Young's modulus E*(f) at temperature T (converted from shear if needed)."""
    E_inf, E_i, tau = _vis_tensors(row)
    M = modulus_at_temperature(E_inf, E_i, tau, torch.as_tensor(f, dtype=torch.float64), float(T), shift=row["shift_model"],
                               C1=row["C1"], C2=row["C2"], Tref=row["Tref"], Ea_kJmol=row["Ea_kJmol"])
    return (shear_to_young(M, float(row["nu"])) if row["mode"] == "shear" else M)[0].numpy()


def material_absorption(row, f, T, thicknesses, oversample: int = 1) -> np.ndarray:
    """Band-averaged α(f) for each thickness: returns (n_d, F). Same averaging as the design physics."""
    from .physics import band_mean, fine_grid

    d = np.atleast_1d(np.asarray(thicknesses, float))
    ff = fine_grid(f, oversample)
    if row["material_class"] == "porous_miki":
        a = np.stack([miki_porous_absorption(row["sigma"], di, ff, T_air=T) for di in d])
    else:
        E = torch.as_tensor(material_young_modulus(row, ff, T))[None].expand(len(d), -1)
        a = viscoelastic_layer_absorption(E, np.full(len(d), row["density"]), torch.as_tensor(d), ff, T_air=T).numpy()
    return band_mean(a, oversample)
