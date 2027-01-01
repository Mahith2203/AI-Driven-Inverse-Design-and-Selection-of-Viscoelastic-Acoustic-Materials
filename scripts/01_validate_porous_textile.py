"""Step 1 — Validate the absorption physics against real ISO 10534-2 measurements (recycled textile panels)
and turn each panel into a porous library entry.

The Miki (1990) porous model + rigid-backed layer impedance is fitted to each measured mean curve
(flow resistivity σ and thickness d free — the data files do not report panel thickness).
"""
import numpy as np
import pandas as pd
from _common import setup
from scipy.optimize import least_squares

from acoustinv.acoustics import miki_porous_absorption
from acoustinv.config import save_json
from acoustinv.plotting import porous_validation

cfg = setup(__doc__)
df = pd.read_csv(cfg.path("textile_absorption"))
band = (df.f_Hz >= 100) & (df.f_Hz <= 5000)          # reliable range of the tube measurement
f = df.f_Hz[band].to_numpy()
mats = [c[:-5] for c in df.columns if c.endswith("_mean")]
rows, excluded, figs, report = [], [], {}, {}
for m in mats:
    a = df[f"{m}_mean"][band].to_numpy()

    def res(p):
        return miki_porous_absorption(10 ** p[0], p[1], f) - a

    best = None
    for s0 in (3.5, 4.0, 4.5, 5.0):
        for d0 in (0.01, 0.03, 0.06):
            r = least_squares(res, [s0, d0], bounds=([2.5, 0.002], [6.0, 0.15]))
            if best is None or r.cost < best.cost:
                best = r
    sigma, d = 10 ** best.x[0], best.x[1]
    model = miki_porous_absorption(sigma, d, f)
    r2 = 1 - np.sum((model - a) ** 2) / np.sum((a - a.mean()) ** 2)
    rmse = float(np.sqrt(np.mean((model - a) ** 2)))
    report[m] = dict(sigma_Pa_s_m2=sigma, fitted_thickness_mm=1000 * d, r2=r2, rmse=rmse)
    figs[m] = dict(measured=a, model=model, r2=r2)
    if r2 < cfg.get("porous_min_r2", 0.6):
        excluded.append(dict(material_id=f"TEX-{m.upper()}", name=f"Recycled {m.lower()} textile panel",
                             reason=f"Miki porous model does not describe this panel (R² = {r2:.2f}); likely resonant/non-rigid-frame behaviour."))
        print(f"{m:10s}  EXCLUDED from library: Miki fit R² = {r2:.2f}")
        continue
    rows.append(dict(material_id=f"TEX-{m.upper()}", name=f"Recycled {m.lower()} textile panel (starch binder)",
                     material_class="porous_miki", trade_name="—", manufacturer="Lab-made (Siltumens et al. 2025)",
                     source="Siltumens et al., Data 10(12):199 (2025), ISO 10534-2", sigma=sigma, density=np.nan,
                     fit_r2=r2, flags=f"σ fitted with free thickness ({1000*d:.0f} mm); panel density/thickness not in data files"))
    print(f"{m:10s}  σ = {sigma:9.0f} Pa·s/m²   d_fit = {1000*d:5.1f} mm   R² = {r2:.3f}   RMSE = {rmse:.3f}")

pd.DataFrame(rows).to_csv(cfg.path("processed") / "porous_fits.csv", index=False)
pd.DataFrame(excluded, columns=["material_id", "name", "reason"]).to_csv(cfg.path("processed") / "porous_excluded.csv", index=False)
save_json(report, cfg.path("results") / "porous_validation.json")
porous_validation(f, figs, cfg.path("results") / "figures" / "01_porous_validation.png")
