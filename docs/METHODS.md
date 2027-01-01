# Methods

## 1. Material model — Generalized Maxwell (Prony series)

Convention $e^{+i\omega t}$. For a material with equilibrium modulus $E_\infty$ and $n$ Maxwell branches $(E_i, \tau_i)$:

$$E^*(\omega) = E_\infty + \sum_{i=1}^{n} E_i \frac{i\omega\tau_i}{1+i\omega\tau_i}, \qquad
E' = E_\infty + \sum E_i\frac{\omega^2\tau_i^2}{1+\omega^2\tau_i^2},\quad E'' = \sum E_i \frac{\omega\tau_i}{1+\omega^2\tau_i^2}$$

Loss factor $\eta = E''/E'$. Shear data are converted with $E^* = 2(1+\nu)G^*$ ($\nu = 0.49$ for rubbery damping polymers).

## 2. Temperature — time–temperature superposition

Reduced frequency $f_r = f\, a_T(T)$ with either

- **WLF**: $\log_{10} a_T = -C_1 (T-T_\text{ref}) / (C_2 + T - T_\text{ref})$ (synthetic designs, 3M ISD 113, NREL samples)
- **Arrhenius**: $\log_{10} a_T = \dfrac{E_a}{\ln(10) R}\left(\dfrac1T - \dfrac1{T_\text{ref}}\right)$ (PC/ABS, $E_a = 335$ kJ/mol from the paper; WLF is invalid far below $T_g$)

## 3. Acoustics — impedance tube (ISO 10534-2 configuration)

Single homogeneous layer of thickness $d$ on a rigid backing, normal incidence:

$$Z_s = -i\, Z_c \cot(kd), \qquad R = \frac{Z_s - Z_0}{Z_s + Z_0}, \qquad \alpha = 1 - |R|^2$$

- **Viscoelastic solid** (1-D longitudinal waves, as in the preceding work): $Z_c = \sqrt{\rho E^*}$, $k = \omega\sqrt{\rho/E^*}$
- **Porous layer** (validation + porous library entries): Miki (1990), $X = f/\sigma$,
  $Z_c = Z_0[1 + 0.070X^{-0.632} - i\,0.107X^{-0.632}]$, $k = \frac{\omega}{c_0}[1 + 0.109X^{-0.618} - i\,0.160X^{-0.618}]$

Air properties depend on temperature ($\rho_0 = p/(R_\text{air}T)$, $c_0 = 331.3\sqrt{T/273.15}$).
$\cot$ is evaluated in the stable form $\cot z = i(1+e^{-2iz})/(1-e^{-2iz})$ for $\operatorname{Im} z \le 0$.

**Band averaging.** Each of the 64 log-spaced grid values (50 Hz–10 kHz) is the mean of α over 3 sub-frequencies
in its log-bin. Without it, optimisers "design" materials whose razor-thin resonances happen to sit on grid points.

Unit tests (`tests/test_physics.py`) check: lossless layer → α≈0, thick lossy layer → semi-infinite limit, Maxwell
rubbery/glassy plateaus and the $E''$ peak $=E_i/2$ at $\omega\tau=1$, WLF/Arrhenius reference, Prony fit recovery,
differentiability.

## 4. Noise spectrum → objective

1. ESC-50 class spectrum (1/3-octave, relative dB) → interpolated to the grid, bands < 80 Hz dropped, A-weighted.
2. Energy weights $w(f) \propto 10^{L_A(f)/10}$, $\sum w = 1$.
3. Target curve $\alpha_t(f) = \alpha_\min + (\alpha_\max-\alpha_\min)\,(w/w_\max)^{\gamma}$ (defaults 0.05, 0.95, 0.5).
4. Figures of merit: noise-weighted absorption $A_w = \sum_f w\,\alpha$ and reflected-noise reduction $-10\log_{10}\sum_f w(1-\alpha)$ dB,
   both taken as the **worst case over the operating band** 21–44 °C (5 temperatures).

## 5. Synthetic data

Latin Hypercube Sampling over θ = [log E∞, log E₁..₅, log τ₁..₅, ρ, C₁, C₂, d] (ranges in `configs/default.yaml`, extending
the preceding work), temperature uniform in 15–50 °C, absorption from the exact physics.
Uniform sampling is dominated by stiff materials that reflect nearly all sound (impedance mismatch), so the set is
**balanced by importance sampling**: 12× oversampling, then equal shares across peak-α bins [0, 0.1, 0.3, 0.6, 1].

## 6. Models

| Model | Input → output | Training signal |
|---|---|---|
| Forward surrogate (MLP 4×512, tuned) | θ, T → α | BCE + MSE on α (logit output avoids vanishing gradients near α≈0) |
| Direct inverse (MLP) | α, T → θ | MSE on θ — **baseline**: averages the many valid answers |
| Tandem (surrogate) | α, T → θ | MSE between surrogate(θ̂) and α (Liu et al. 2018) |
| **Tandem (physics)** | α, T → θ | MSE between **exact differentiable physics**(θ̂) and α (+0.02·MSE on θ) |
| Conditional VAE | α, T, z → θ | reconstruction + KL (free bits 0.5 nats/dim, latent 8) + physics(θ̂) vs α; sample many z → diverse candidates |
| Physics refinement | θ₀ → θ* | Adam on logit(θ) through the exact physics; robust loss = soft-max over temperatures |

All networks use θ normalised to [0,1]; sigmoid outputs keep every proposal inside the physically valid ranges.

## 7. Evaluation

**Inverse models** are scored by *re-simulation error*: the proposed θ is put through the exact physics at the
target's temperature and compared with the target. Parameter error is reported but is not meaningful on its own,
because many different materials reproduce the same curve.

**Design + selection** (`scripts/06_design_and_select.py`):
1. All proposers generate candidates (direct, both tandems, 64 cVAE samples) plus 16 random starts; every candidate is re-scored with the
   exact physics over 21–44 °C; the best 8 are refined; the overall best feasible design (thickness ≤ 80 mm) is the
   **AI-designed ideal material**.
2. Every real library material is evaluated with exact physics; its thickness is chosen from 2–80 mm to maximise the
   worst-case $A_w$ subject to thickness ≤ 80 mm and surface mass ≤ 150 kg/m²; materials are ranked by worst-case $A_w$.
3. **Property gap**: RMS difference of $\log_{10}|E^*|$ and of η between each real viscoelastic material and the ideal at 25 °C.

## 8. Limitations

- 1-D plane-wave model of a homogeneous layer; no lateral constraint, no frame/air coupling (Biot) for porous layers.
- Real-material data are few; several entries carry documented assumptions (`configs/library_overrides.yaml`).
- The 3M ISD 113 curves are digitised from a datasheet; G′ and η there are not fully Kramers–Kronig consistent.
- Textile panels: flow resistivity was fitted with thickness free (panel thickness is not in the data files).
- ESC-50 spectra are uncalibrated (shape only); use calibrated 1/3-octave measurements for real sites.
