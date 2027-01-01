# Acoustic Inverse Design — AI-driven selection of viscoelastic acoustic materials

> **Problem statement.** Given a target noise spectrum and an operating temperature range, develop an AI-driven
> inverse-design framework that identifies physically valid viscoelastic material properties and thickness, and maps
> them to real, commercially available materials ranked by acoustic performance and practical constraints.

This project is the **inverse** of preceding work at IIT Madras, a dual-degree thesis (*Physics-Informed Neural Network for Viscoelastic
Metamaterial Selection for Acoustic Damping*, IIT Madras 2026). That thesis predicted absorption **from** material
properties. This one starts from the noise and works back to the material.

```mermaid
flowchart LR
  N["Noise spectrum<br/>(ESC-50 class)"] --> W["A-weighted<br/>frequency weights"] --> T["Target α(f)"]
  T --> AI["AI inverse design<br/>direct · tandem · cVAE"]
  AI --> R["Physics refinement<br/>(robust over 21–44 °C)"]
  R --> I["Ideal material<br/>E*(f,T), ρ, d"]
  L[("Real-material library<br/>DMA + measured absorption")] --> S["Exact-physics ranking<br/>(thickness optimised,<br/>constraints)"]
  W --> S
  I --> G["Property gap:<br/>ideal vs real"]
  L --> G
  S --> OUT["Ranked materials + report"]
  G --> OUT
```

## Quick start

```bash
pip install -r requirements.txt          # CPU is enough
make test                                # 16 unit tests (physics limits, data, selection)
./run_all.sh configs/quick.yaml          # ~1 min smoke run
./run_all.sh                             # full run, ~25 min on a 2-core CPU → results/REPORT.md
make study                               # fine-tuning / ablation study (~40 min) + figures
make thesis                              # export results to LaTeX and build thesis/main.pdf
```

The full project report is a **LaTeX thesis** in [`thesis/`](thesis/) (`thesis/main.pdf`, about 90 pages). It has 13
chapters covering background, data, physics, dataset, one chapter per model family (including fine-tuning), the case
studies, the framework's outputs, discussion and conclusions, plus references and appendices. Every number in it is generated from `results/`
by `scripts/11_export_thesis_numbers.py`.

Each step is also a standalone script (`python scripts/0X_*.py --config configs/default.yaml`):

| Step | Script | What it does |
|---|---|---|
| 1 | `01_validate_porous_textile.py` | Fits the porous (Miki) absorption model to measured ISO 10534-2 data; makes porous library entries |
| 2 | `02_build_library.py` | Builds the real-material library from the curated workbook (with documented assumptions) |
| 3 | `03_generate_dataset.py` | 40k/5k/5k synthetic samples with exact physics (LHS + importance balancing) |
| 4 | `04_train_models.py` | Forward surrogate, direct inverse, tandem (surrogate), tandem (physics), conditional VAE |
| 5 | `05_evaluate_inverse.py` | Re-simulation accuracy of every inverse model with the exact physics |
| 6 | `06_design_and_select.py` | **The problem statement end-to-end** for 4 noise sources |
| 7 | `07_make_report.py` | Writes `results/REPORT.md` |
| 8 | `08_finetuning_study.py` | Fine-tuning study: depth/width, activation, loss, data size, inverse architecture, λ, surrogate vs physics, cVAE latent × free bits, refinement steps, Maxwell branches |
| 9 | `09_plot_study.py` | Study figures |
| 10 | `10_concept_figures.py` | Explanatory figures (Maxwell model, WLF, impedance map, balancing, noise → target) |
| 11 | `11_export_thesis_numbers.py` | Writes `thesis/generated/` (all numbers and tables used by the thesis) |
| 12 | `12_output_figures.py` | Output figures and specification sheets: inverse examples, error distributions, non-uniqueness, ideal-material properties, ranking bars, design charts, temperature robustness |

## Repository layout

```
├── configs/            default.yaml (full), quick.yaml (smoke), library_overrides.yaml (documented assumptions)
├── data/raw/           curated workbook, ESC-50 spectra, measured textile absorption, digitised 3M nomograph
├── data/processed/     generated library + synthetic datasets
├── docs/METHODS.md     equations, models, evaluation protocol, limitations
├── results/            REPORT.md, metrics JSON, rankings CSV, figures; study/ (fine-tuning CSVs); v1_baseline/ (before tuning)
├── scripts/            pipeline steps 01–12
├── thesis/             LaTeX thesis (main.tex, chapters/, figures/, generated/, references.bib)
├── src/acoustinv/      the package
│   ├── viscoelastic.py   Maxwell/Prony model, WLF & Arrhenius shifts, Prony fitting
│   ├── acoustics.py      layer impedance, absorption, Miki porous model
│   ├── physics.py        differentiable θ → α (band-averaged) + PhysicsForward module
│   ├── params.py         design vector θ and its bounds
│   ├── dataset.py        LHS sampling + importance balancing
│   ├── models.py         forward surrogate, inverse net, conditional VAE
│   ├── training.py       training loops
│   ├── design.py         candidate generation, robust physics refinement
│   ├── noise.py          spectra → A-weighted weights → target curve
│   ├── library.py        real-material library + exact evaluation
│   ├── selection.py      ranking under constraints, property gap
│   └── plotting.py
└── tests/              physics limit tests + pipeline tests
```

## Results (tuned v2 pipeline, `configs/default.yaml`, seed 42)

### Physics validation against measured data
The porous absorption model reproduces 4 of 5 measured recycled-textile panels (ISO 10534-2):

| Panel | R² | flow resistivity σ (Pa·s/m²) |
|---|---|---|
| Wool | 0.88 | 85 875 |
| Polyester | 0.87 | 52 193 |
| Linen | 0.84 | 403 |
| Mixed | 0.81 | 1 510 |
| Cotton | −0.41 → **excluded** | (resonant behaviour that Miki cannot represent) |

### Fine-tuning study (step 8, more than 50 trained models)
| What was tuned | Finding |
|---|---|
| Forward surrogate depth × width (2–6 × 128–512) | width matters more than depth; 4×512 best on the reduced budget (R² 0.87 vs 0.78 for 4×256) |
| Activation (SiLU/ReLU/Tanh/GELU) | SiLU ≈ ReLU > GELU > Tanh (differences ≈ run-to-run spread of ±0.03) |
| Loss (MSE on sigmoid vs BCE+MSE on logits) | MSE collapses (R² −0.26); BCE+MSE works (0.75) |
| Training-set size (2.5k–40k) | R² 0.55 → 0.89, still rising |
| Inverse architecture (5 variants) | every tandem is more than 2× better than the direct inverse; 512×512×256×256 chosen |
| Tandem θ-supervision weight λ | 0.02 best; 0 drifts, ≥ 0.1 drifts back towards averaging |
| cVAE latent × free bits | no free bits → posterior collapse (diversity 0.01); latent 8 + free bits 0.5 best |
| Physics refinement steps | median error 0.026 → 0.004, saturating at about 200 steps |
| Maxwell branches (3/5/8) | 5 fit real ISD 113 data (R² 0.996) and give the best design capacity |

Lesson: the wider forward surrogate (v2) is **no better** than v1 at full scale (R² 0.911 vs 0.911). Gains on a
reduced budget must be confirmed at full scale. Tuning paid off on the inverse side.

### Inverse models: does the proposed material reproduce the target?
400 held-out targets, re-simulated with the exact physics (median RMSE / share with RMSE < 0.05):

| Model | v1 (before tuning) | v2 (tuned) |
|---|---|---|
| Predict the mean curve (no AI) | 0.059 / 0.08 | 0.059 / 0.08 |
| Direct inverse network | 0.066 / 0.35 | 0.067 / 0.34 |
| Tandem through surrogate | 0.031 / 0.73 | **0.021 / 0.89** |
| Tandem through exact physics | 0.038 / 0.69 | 0.039 / 0.67 |
| cVAE, best of 32 | 0.037 / 0.65 | 0.025 / 0.77 (diversity 0.78) |
| **Tandem + physics refinement** | 0.006 / 0.85 | **0.005 / 0.85** |

The direct network does *worse* than predicting the average curve: many materials give the same absorption, so
regressing θ averages incompatible answers. Tandem and generative training remove this problem.

### The problem statement: noise → ideal material → ranked real materials (21–44 °C worst case)

| Noise source (peak band) | AI-designed ideal | Best real material | Best commercial damping polymer |
|---|---|---|---|
| Engine (≈1.2 kHz) | 5.7 mm, \|E*\| ≈ 1.5 kPa → A_w 0.69 | Recycled polyester panel, 60 mm → **A_w 0.78** (6.5 dB) | 3M ISD 113: A_w 0.014, 3.75 decades too stiff |
| Train (≈0.8 kHz) | 8.8 mm, \|E*\| ≈ 1.3 kPa → 0.71 | Polyester panel, 70 mm → **0.70** (5.3 dB) | 3M ISD 113: 0.017 |
| Vacuum cleaner (≈2.0 kHz) | 9.5 mm, \|E*\| ≈ 1.4 kPa → 0.71 | Polyester panel, 60 mm → **0.83** (7.6 dB) | 3M ISD 113: 0.013 |
| Car horn (≈2.6 kHz) | 7.5 mm, \|E*\| ≈ 1.5 kPa → 0.68 | Polyester panel, 50 mm → **0.83** (7.8 dB) | 3M ISD 113: 0.014 |

A_w = noise-energy-weighted absorption (A-weighted). dB = reduction of reflected noise energy vs a rigid wall.
The design step refines both AI proposals and 16 random starts. They end within 0.02 in A_w; the AI proposals get
there with half the optimisation work. The robust designs also pick the weakest temperature dependence allowed
(C₁ ≈ 5, C₂ ≈ 170–200 K).

**Main finding.** To absorb airborne sound, a solid viscoelastic layer needs a modulus around 1.3–1.5 kPa (gel-soft)
so that its impedance comes close to air's. Commercial damping polymers are 3–4 decades stiffer and reflect more
than 98% of the sound, even though ISD 113 has an excellent loss factor (≈1). They are vibration dampers, not
airborne absorbers. For airborne noise the framework recommends porous materials, here recycled polyester or wool
panels. To use viscoelastic polymers, the next step is a *structure*: soft foams, porous–viscoelastic composites, or
the resonator metamaterials studied in the preceding work appendix.

See `results/REPORT.md` for all tables and figures.

![design](results/figures/06_design_engine.png)
![gap](results/figures/06_property_gap_engine.png)

## Using it for your own case

- **New noise source:** add a row to `data/raw/ESC50_third_octave_relative_spectra.csv` (band levels in dB, from a
  calibrated 1/3-octave measurement) and list its name under `design.noise_classes` in the config.
- **Different temperature range / constraints:** edit `operating` and `constraints` in the config.
- **New real material:** add a row to the *Polymer Library* sheet of the workbook with Prony (5 branches) + WLF
  parameters, density and source (the workbook's *Fit Results* tab and `acoustinv.viscoelastic.fit_gmm` show how to
  fit them from DMA data), then rerun steps 2 and 6.

## Data and credits
See [`data/README.md`](data/README.md). Measured absorption: Siltumens et al. 2025 (CC BY 4.0). Noise: ESC-50,
Piczak 2015 (CC BY-NC 3.0). DMA: NREL *pyvisco* sample data (BSD-3), Sun et al. 2026, 3M SJ-2040X datasheet.
Methods: Liu et al. 2018 (tandem networks), Miki 1990 (porous model), Williams–Landel–Ferry 1955.

## Limitations
Plane-wave 1-D layer model; small real-material library with some flagged assumptions; digitised datasheet curves;
uncalibrated noise spectra. Details are in [`docs/METHODS.md`](docs/METHODS.md#8-limitations).
