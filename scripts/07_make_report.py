"""Step 7 — Collect all metrics into results/REPORT.md."""
import json

import pandas as pd
from _common import setup

cfg = setup(__doc__)
R, P = cfg.path("results"), cfg.path("processed")
J = lambda n: json.load(open(R / n)) if (R / n).exists() else {}
pv, ds, fm, im, dsum = J("porous_validation.json"), J("dataset_stats.json"), J("forward_metrics.json"), J("inverse_metrics.json"), J("design_summary.json")
lib = pd.read_csv(P / "material_library.csv")
exc = pd.read_csv(P / "library_excluded.csv")

L = ["# Results report", "", f"Config: operating band {cfg['operating']['T_min']}–{cfg['operating']['T_max']} °C, "
     f"{cfg['frequency']['f_min']}–{cfg['frequency']['f_max']} Hz, {cfg.n_branches}-branch Maxwell model.", ""]
L += ["## 1. Physics validation — porous model vs measured textile panels (ISO 10534-2)", "",
      "| Panel | σ (Pa·s/m²) | fitted thickness (mm) | R² | RMSE |", "|---|---|---|---|---|"]
L += [f"| {k} | {v['sigma_Pa_s_m2']:.0f} | {v['fitted_thickness_mm']:.1f} | {v['r2']:.3f} | {v['rmse']:.3f} |" for k, v in pv.items()]
L += ["", "![](figures/01_porous_validation.png)", ""]
L += ["## 2. Real-material library", "", f"{len(lib)} materials usable for physics evaluation; {len(exc)} excluded.", "",
      "| ID | class | name | flags |", "|---|---|---|---|"]
L += [f"| {r.material_id} | {r.material_class} | {r['name']} | {r['flags'] if isinstance(r['flags'], str) else ''} |" for _, r in lib.iterrows()]
L += ["", "Excluded:", ""] + [f"- **{r.material_id}** — {r.reason}" for _, r in exc.iterrows()] + [""]
if ds:
    L += ["## 3. Synthetic dataset", "", "| split | n | mean α | max α | share with peak α > 0.5 |", "|---|---|---|---|---|"]
    L += [f"| {k} | {v['n']} | {v['alpha_mean']:.3f} | {v['alpha_max']:.3f} | {v['frac_peak_above_0p5']:.2f} |" for k, v in ds.items() if isinstance(v, dict)]
    L += [""]
if fm:
    f_ = fm["forward_test"]
    L += ["## 4. Forward surrogate (test set)", "",
          f"RMSE {f_['rmse']:.4f} · MAE {f_['mae']:.4f} · R² {f_['r2']:.4f} · peak-α MAE {f_['peak_alpha_mae']:.3f} · "
          f"median peak-frequency error {f_['peak_freq_error_octaves']:.3f} octave · "
          f"{f_['ms_per_sample_surrogate']:.4f} ms/sample (exact physics {f_['ms_per_sample_exact_physics']:.4f} ms/sample)", "",
          "![](figures/04_forward_examples.png)", "", "![](figures/04_training_curves.png)", ""]
if im:
    L += ["## 5. Inverse models (exact-physics re-simulation on held-out targets)", "",
          f"{im['n_targets']} targets. Lower re-simulation RMSE is better; parameter error is shown to illustrate non-uniqueness.", "",
          "| model | resim RMSE (mean) | median | share < 0.05 | θ error (norm.) |", "|---|---|---|---|---|"]
    L += [f"| {k} | {v['resim_rmse_mean']:.4f} | {v['resim_rmse_median']:.4f} | {v['frac_rmse_below_0p05']:.2f} | {v['param_mae_norm']:.3f} |" for k, v in im["results"].items()]
    L += ["", "![](figures/05_inverse_comparison.png)", ""]
if dsum:
    L += ["## 6. Problem statement: noise spectrum + 21–44 °C -> ideal material -> ranked real materials", ""]
    for cls, s in dsum.items():
        i = s["ideal"]
        L += [f"### {cls} (peak A-weighted band ≈ {s['peak_band_Hz']:.0f} Hz)", "",
              f"**AI-designed ideal** ({i['source']}): thickness {i['thickness_mm']:.1f} mm, density {i['density']:.0f} kg/m³, "
              f"median |E*| at 25 °C {i['E_at_design_T_median_Pa']:.3g} Pa, median loss factor {i['loss_factor_median']:.2f} → "
              f"worst-case noise-weighted absorption **{i['Aw_worst']:.3f}** ({i['noise_reduction_db_worst']:.1f} dB less reflected noise).", "",
              "| rank | material | class | thickness (mm) | A_w worst | A_w mean | reflected-noise reduction (dB, worst) |", "|---|---|---|---|---|---|---|"]
        L += [f"| {t['rank']} | {t['material_id']} — {t['name']} | {t['material_class']} | {t['best_thickness_mm']:.0f} | {t['Aw_worst']:.3f} | {t['Aw_mean']:.3f} | {t['noise_reduction_db_worst']:.2f} |" for t in s["top_materials"]]
        L += ["", "Closest real viscoelastic polymers to the ideal (property gap at 25 °C):", "",
              "| material | stiffness gap (decades) | loss-factor gap | median E real (Pa) | median E ideal (Pa) |", "|---|---|---|---|---|"]
        L += [f"| {g['material_id']} | {g['stiffness_gap_decades']:.2f} | {g['loss_factor_gap']:.2f} | {g['median_E_material_Pa']:.3g} | {g['median_E_ideal_Pa']:.3g} |" for g in s["closest_viscoelastic_to_ideal"]]
        L += ["", f"![](figures/06_design_{cls}.png)", "", f"![](figures/06_property_gap_{cls}.png)", ""]
(R / "REPORT.md").write_text("\n".join(L))
print(f"wrote {R/'REPORT.md'}")
