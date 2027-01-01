"""Inverse design: target absorption (+ temperature band) -> physically valid material properties + thickness.

Three AI proposers and one physics refiner:
  1. direct inverse net (baseline, one answer, ignores non-uniqueness)
  2. tandem net (one answer, trained through the forward surrogate)
  3. conditional VAE (many diverse answers)
  4. physics refinement: gradient descent through the *exact* differentiable physics, robust over the
     operating temperature band, starting from the best AI candidates.
Every candidate is finally re-scored with the exact physics — the networks only propose.
"""
from __future__ import annotations

import numpy as np
import torch

from .noise import weighted_absorption
from .params import ParamSpace, normalize_T
from .physics import absorption_from_theta


def robust_physics_score(theta, temps, f, space, target, w):
    """Exact-physics metrics of candidates θ (N,P) over the temperature band."""
    alphas = np.stack([absorption_from_theta(torch.as_tensor(theta), float(T), f, space).detach().numpy() for T in temps], 1)  # (N,nT,F)
    err = np.sqrt(np.sum(w * (alphas - target) ** 2, -1))          # weighted RMSE per T
    Aw = weighted_absorption(alphas, w)                              # (N,nT)
    return dict(alphas=alphas, wrmse_worst=err.max(1), wrmse_mean=err.mean(1), Aw_worst=Aw.min(1), Aw_mean=Aw.mean(1))


def propose(models, space: ParamSpace, cfg, target, T_design, n_cvae=64):
    a = torch.as_tensor(target, dtype=torch.float32)[None]
    Tn = torch.as_tensor([normalize_T(T_design, cfg)], dtype=torch.float32)
    cands, src = [], []
    with torch.no_grad():
        if "direct" in models:
            cands.append(models["direct"](a, Tn).numpy()); src += ["direct"]
        for key in ("tandem", "tandem_surrogate"):
            if key in models:
                cands.append(models[key](a, Tn).numpy()); src += [key]
        if "cvae" in models:
            s = models["cvae"].sample(a, Tn, n_cvae)[0].numpy()
            cands.append(s); src += ["cvae"] * len(s)
    u = np.clip(np.concatenate(cands), 1e-4, 1 - 1e-4)
    return space.sort_taus(space.denormalize(u)), src


def refine(theta0, space: ParamSpace, f, temps, target, w, steps=300, lr=0.05, thickness_max=None):
    """Gradient refinement in logit space (keeps θ inside the sampling bounds = physically valid ranges)."""
    u0 = np.clip(space.normalize(theta0), 1e-4, 1 - 1e-4)
    z = torch.tensor(np.log(u0 / (1 - u0)), dtype=torch.float64, requires_grad=True)
    b = torch.as_tensor(space.bounds, dtype=torch.float64)
    if thickness_max is not None:
        b = b.clone()
        b[-1, 1] = min(float(b[-1, 1]), thickness_max)
    tgt, wt = torch.as_tensor(target, dtype=torch.float64), torch.as_tensor(w, dtype=torch.float64)
    opt = torch.optim.Adam([z], lr=lr)
    for _ in range(steps):
        th = b[:, 0] + torch.sigmoid(z) * (b[:, 1] - b[:, 0])
        losses = torch.stack([torch.sum(wt * (absorption_from_theta(th, float(T), f, space) - tgt) ** 2, -1) for T in temps], 1)
        # smooth worst-case over temperature (log-sum-exp) -> robust design
        loss = (torch.logsumexp(losses * 50, 1) / 50).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    th = (b[:, 0] + torch.sigmoid(z) * (b[:, 1] - b[:, 0])).detach().numpy()
    return space.sort_taus(th)


def inverse_design(models, space, cfg, target, w, refine_top=8):
    f, temps = cfg.freqs, cfg.operating_temps
    T_design = float(cfg["operating"]["T_design"])
    dmax = cfg["constraints"].get("max_thickness")
    theta, src = propose(models, space, cfg, target, T_design, cfg["design"]["n_cvae_samples"])
    sc = robust_physics_score(theta, temps, f, space, target, w)
    order = np.argsort(sc["wrmse_worst"])
    rows = [dict(source=s, theta=t, wrmse_worst=a, Aw_worst=b) for s, t, a, b in zip(src, theta, sc["wrmse_worst"], sc["Aw_worst"])]
    top = theta[order[:refine_top]]
    ref = refine(top, space, f, temps, target, w, cfg["design"]["refine_steps"], cfg["design"]["refine_lr"], dmax)
    sr = robust_physics_score(ref, temps, f, space, target, w)
    rows += [dict(source="refined (AI start)", theta=t, wrmse_worst=a, Aw_worst=b) for t, a, b in zip(ref, sr["wrmse_worst"], sr["Aw_worst"])]
    n_rand = int(cfg["design"].get("n_random_starts", 0))
    if n_rand:  # physics-only multi-start baseline / complement (uniform random starts inside the bounds)
        u = np.random.default_rng(cfg["seed"]).uniform(0.02, 0.98, (n_rand, space.dim))
        rnd = refine(space.sort_taus(space.denormalize(u)), space, f, temps, target, w,
                     cfg["design"]["refine_steps"], cfg["design"]["refine_lr"], dmax)
        sq = robust_physics_score(rnd, temps, f, space, target, w)
        rows += [dict(source="refined (random start)", theta=t, wrmse_worst=a, Aw_worst=b) for t, a, b in zip(rnd, sq["wrmse_worst"], sq["Aw_worst"])]
    allc = rows
    feas = [r for r in allc if dmax is None or r["theta"][-1] <= dmax + 1e-9]
    best = min(feas or allc, key=lambda r: r["wrmse_worst"])
    best_sc = robust_physics_score(best["theta"][None], temps, f, space, target, w)
    by_src = {}
    for r in allc:
        k = r["source"]
        if k not in by_src or r["wrmse_worst"] < by_src[k]["wrmse_worst"]:
            by_src[k] = dict(wrmse_worst=float(r["wrmse_worst"]), Aw_worst=float(r["Aw_worst"]))
    return dict(best=best, best_alphas=best_sc["alphas"][0], by_source=by_src, n_candidates=len(allc))
