"""Step 8 — Fine-tuning / ablation study (architecture, activation, loss, data size, inverse design choices).

Run after steps 1–4. Each study uses a reduced budget (``study`` section of the config) so the whole set runs on a
laptop CPU; numbers are therefore for *comparison between settings*, not the final models of step 4.

    python scripts/08_finetuning_study.py --config configs/default.yaml            # all studies
    STUDIES=forward_arch,cvae python scripts/08_finetuning_study.py                # a subset

Studies
  forward_arch    depth × width of the forward surrogate
  forward_act     activation function (SiLU / ReLU / Tanh / GELU)
  forward_loss    MSE on sigmoid output vs BCE+MSE on logits
  forward_data    learning curve: training-set size
  tandem_arch     inverse-network depth/width (tandem through the surrogate)
  tandem_lambda   weight of the θ-supervision term in the tandem loss
  tandem_physics  tandem through surrogate vs through exact physics (same budget)
  cvae            latent size × free bits (posterior collapse study)
  refine          number of physics-refinement steps
  branches        number of Maxwell branches: real-data fit quality and design capacity
"""
import copy
import os
import time

import numpy as np
import pandas as pd
import torch
from _common import ROOT, setup

from acoustinv.config import Config, save_json
from acoustinv.dataset import load_split
from acoustinv.models import ForwardSurrogate
from acoustinv.noise import load_noise_spectra, target_from_weights, weights_on_grid
from acoustinv.params import ParamSpace
from acoustinv.physics import PhysicsForward, absorption_from_theta, absorption_numpy
from acoustinv.training import load_model, train_cvae, train_direct_inverse, train_forward, train_tandem
from acoustinv.viscoelastic import fit_gmm

cfg = setup(__doc__)
S = cfg["study"]
OUT = cfg.path("results") / "study"
OUT.mkdir(parents=True, exist_ok=True)
P = cfg.path("processed")
space = ParamSpace.from_config(cfg)
p_dim, f = space.dim, cfg.freqs
n_f = len(f)
full_tr, va, te = (load_split(P / f"{s}.npz") for s in ("train", "val", "test"))
rng = np.random.default_rng(cfg["seed"])
tr = {k: v[: S["n_train"]] if np.ndim(v) and len(v) == len(full_tr["alpha"]) else v for k, v in full_tr.items()}
va = {k: v[: S["n_val"]] if np.ndim(v) and len(v) == len(va["alpha"]) else v for k, v in va.items()}
eval_idx = rng.choice(len(te["alpha"]), S["n_eval"], replace=False)
A_eval, Tn_eval, T_eval = (torch.as_tensor(te[k][eval_idx]) for k in ("alpha", "T_norm", "T"))
ONLY = set(os.environ.get("STUDIES", "").split(",")) - {""}


def want(name):
    return not ONLY or name in ONLY


def sub_cfg(**upd):
    raw = copy.deepcopy(cfg.raw)
    for sec, kv in upd.items():
        raw[sec].update(kv)
    return Config(raw)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def forward_metrics(m):
    with torch.no_grad():
        p = m(torch.as_tensor(te["theta_norm"]), torch.as_tensor(te["T_norm"])).numpy()
    e = p - te["alpha"]
    return dict(rmse=float(np.sqrt(np.mean(e**2))), r2=float(1 - np.sum(e**2) / np.sum((te["alpha"] - te["alpha"].mean()) ** 2)),
                peak_alpha_mae=float(np.mean(np.abs(p.max(1) - te["alpha"].max(1)))))


def resim(u):
    th = space.denormalize(np.clip(u, 1e-4, 1 - 1e-4))
    a = absorption_numpy(th, T_eval.numpy().astype(float), f, space)
    rm = np.sqrt(np.mean((a - A_eval.numpy()) ** 2, 1))
    return dict(resim_rmse_median=float(np.median(rm)), resim_rmse_mean=float(rm.mean()), frac_below_0p05=float((rm < 0.05).mean()))


def run_forward(tag, **fw):
    c = sub_cfg(forward=dict(epochs=S["epochs_forward"], patience=S["patience"], **fw))
    t0 = time.time()
    m, h = train_forward(c, tr, va, p_dim, n_f, log=False)
    r = dict(tag=tag, **{k: str(v) for k, v in fw.items()}, params=n_params(m), epochs=len(h), train_s=time.time() - t0, **forward_metrics(m))
    print(f"  {tag:28s} R²={r['r2']:.4f} RMSE={r['rmse']:.4f} peakMAE={r['peak_alpha_mae']:.3f} params={r['params']:,} ({r['train_s']:.0f}s)", flush=True)
    return r, h


results = {}

# ------------------------------------------------------------------ forward surrogate studies
if want("forward_arch"):
    print("== forward_arch")
    rows, curves = [], {}
    for depth in S["forward_depths"]:
        for width in S["forward_widths"]:
            r, h = run_forward(f"{depth}x{width}", hidden=[width] * depth)
            r.update(depth=depth, width=width)
            rows.append(r)
            curves[f"{depth}x{width}"] = h
    pd.DataFrame(rows).to_csv(OUT / "forward_arch.csv", index=False)
    save_json(curves, OUT / "forward_arch_curves.json")
if want("forward_act"):
    print("== forward_act")
    rows = [run_forward(a, act=a, hidden=S["forward_ref_hidden"])[0] for a in ["silu", "relu", "tanh", "gelu"]]
    pd.DataFrame(rows).to_csv(OUT / "forward_act.csv", index=False)
if want("forward_loss"):
    print("== forward_loss")
    rows = [run_forward(l, loss=l, hidden=S["forward_ref_hidden"])[0] for l in ["mse", "bce+mse"]]
    pd.DataFrame(rows).to_csv(OUT / "forward_loss.csv", index=False)
if want("forward_data"):
    print("== forward_data")
    rows = []
    for n in S["data_sizes"]:
        sub = {k: v[:n] if np.ndim(v) and len(v) == len(full_tr["alpha"]) else v for k, v in full_tr.items()}
        c = sub_cfg(forward=dict(epochs=S["epochs_forward"], patience=S["patience"], hidden=S["forward_ref_hidden"]))
        t0 = time.time()
        m, h = train_forward(c, sub, va, p_dim, n_f, log=False)
        r = dict(n_train=n, train_s=time.time() - t0, epochs=len(h), **forward_metrics(m))
        print(f"  n={n:6d} R²={r['r2']:.4f} RMSE={r['rmse']:.4f}", flush=True)
        rows.append(r)
    pd.DataFrame(rows).to_csv(OUT / "forward_data.csv", index=False)

# ------------------------------------------------------------------ inverse studies
fwd = load_model(ForwardSurrogate, cfg.path("models") / "forward.pt", p_dim=p_dim, n_freq=n_f, hidden=tuple(cfg["forward"]["hidden"]))
phys = PhysicsForward(space, cfg)


def run_tandem(tag, forward, epochs, **inv):
    c = sub_cfg(inverse=dict(epochs=epochs, patience=S["patience"], **inv))
    t0 = time.time()
    m, h = train_tandem(c, forward, tr, va, p_dim, n_f, log=False)
    with torch.no_grad():
        u = m(A_eval, Tn_eval).numpy()
    r = dict(tag=tag, **{k: str(v) for k, v in inv.items()}, params=n_params(m), epochs=len(h), train_s=time.time() - t0, **resim(u))
    print(f"  {tag:34s} resim median={r['resim_rmse_median']:.4f} mean={r['resim_rmse_mean']:.4f} <0.05={r['frac_below_0p05']:.2f} ({r['train_s']:.0f}s)", flush=True)
    return r, m


if want("tandem_arch"):
    print("== tandem_arch (through surrogate)")
    rows = []
    for hid in S["inverse_hiddens"]:
        r, _ = run_tandem("x".join(map(str, hid)), fwd, S["epochs_inverse"], hidden=hid)
        r["depth"], r["width_first"] = len(hid), hid[0]
        rows.append(r)
    # direct-inverse baseline with the reference architecture
    c = sub_cfg(inverse=dict(epochs=S["epochs_inverse"], patience=S["patience"]))
    m, _ = train_direct_inverse(c, tr, va, p_dim, n_f, log=False)
    with torch.no_grad():
        rd = dict(tag="direct (512x256x256)", **resim(m(A_eval, Tn_eval).numpy()))
    print(f"  {rd['tag']:34s} resim median={rd['resim_rmse_median']:.4f}")
    rows.append(rd)
    pd.DataFrame(rows).to_csv(OUT / "tandem_arch.csv", index=False)
if want("tandem_lambda"):
    print("== tandem_lambda")
    rows = [run_tandem(f"lambda={lam}", fwd, S["epochs_inverse"], tandem_param_weight=lam)[0] | dict(lam=lam) for lam in S["tandem_lambdas"]]
    pd.DataFrame(rows).to_csv(OUT / "tandem_lambda.csv", index=False)
if want("tandem_physics"):
    print("== tandem_physics (same budget)")
    rows = [run_tandem("through surrogate", fwd, S["epochs_physics"])[0], run_tandem("through exact physics", phys, S["epochs_physics"])[0]]
    pd.DataFrame(rows).to_csv(OUT / "tandem_physics.csv", index=False)

# ------------------------------------------------------------------ cVAE
if want("cvae"):
    print("== cvae (latent × free bits, trained through physics)")
    rows = []
    K = S["cvae_K"]
    for lat in S["cvae_latents"]:
        for fb in S["cvae_free_bits"]:
            c = sub_cfg(cvae=dict(latent=lat, free_bits=fb, epochs=S["epochs_cvae"], patience=S["patience"]))
            t0 = time.time()
            m, h = train_cvae(c, phys, tr, va, p_dim, n_f, log=False)
            Sm = m.sample(A_eval, Tn_eval, K)
            with torch.no_grad():
                pr = phys(Sm.reshape(-1, p_dim), Tn_eval.repeat_interleave(K)).view(len(A_eval), K, -1)
            err = ((pr - A_eval[:, None]) ** 2).mean(-1).sqrt()
            r = dict(latent=lat, free_bits=fb, diversity=float(torch.cdist(Sm, Sm).mean()),
                     best_of_K_median=float(err.min(1).values.median()), single_sample_median=float(err[:, 0].median()),
                     frac_best_below_0p05=float((err.min(1).values < 0.05).float().mean()), train_s=time.time() - t0)
            print(f"  latent={lat} fb={fb:<4} diversity={r['diversity']:.3f} best-of-{K} median={r['best_of_K_median']:.4f} single={r['single_sample_median']:.4f} ({r['train_s']:.0f}s)", flush=True)
            rows.append(r)
    pd.DataFrame(rows).to_csv(OUT / "cvae.csv", index=False)

# ------------------------------------------------------------------ physics refinement
if want("refine"):
    print("== refine steps")
    from acoustinv.models import InverseNet

    tand = load_model(InverseNet, cfg.path("models") / "tandem.pt", n_freq=n_f, p_dim=p_dim, hidden=tuple(cfg["inverse"]["hidden"]))
    with torch.no_grad():
        u0 = np.clip(tand(A_eval, Tn_eval).numpy(), 1e-4, 1 - 1e-4)
    rows = []
    for steps in S["refine_steps"]:
        z = torch.tensor(np.log(u0 / (1 - u0)), dtype=torch.float64, requires_grad=True)
        b = torch.as_tensor(space.bounds)
        opt = torch.optim.Adam([z], lr=cfg["design"]["refine_lr"])
        t0 = time.time()
        for _ in range(steps):
            th = b[:, 0] + torch.sigmoid(z) * (b[:, 1] - b[:, 0])
            loss = torch.mean((absorption_from_theta(th, T_eval.double(), f, space) - A_eval.double()) ** 2)
            opt.zero_grad(); loss.backward(); opt.step()
        r = dict(steps=steps, seconds_per_target=(time.time() - t0) / len(A_eval), **resim(torch.sigmoid(z).detach().numpy()))
        print(f"  steps={steps:4d} resim median={r['resim_rmse_median']:.4f} mean={r['resim_rmse_mean']:.4f}", flush=True)
        rows.append(r)
    pd.DataFrame(rows).to_csv(OUT / "refine.csv", index=False)

# ------------------------------------------------------------------ Maxwell branches
if want("branches"):
    print("== branches")
    rows = []
    # (a) real-data expressiveness: fit the digitised 3M ISD 113 master curve and the NREL sample-A master curve
    isd = pd.read_csv(ROOT / "data/raw/ISD113_master_curve_digitised.csv")
    m_isd = isd[isd.eta_interp_in_range]
    for n in S["branch_counts"]:
        r = fit_gmm(m_isd.f_reduced_Hz_ref25C.values, m_isd.G_stor_Pa.values, m_isd.G_loss_Pa.values, n_branches=n, n_restarts=20)
        rows.append(dict(study="fit_3M_ISD113", n_branches=n, r2_storage=r["r2_storage"], r2_loss=r["r2_loss"]))
        print(f"  ISD113 fit n={n}: R² G'={r['r2_storage']:.3f} G''={r['r2_loss']:.3f}", flush=True)
    # (b) design capacity: physics-only multi-start optimisation for the engine target with n branches
    sp_noise = load_noise_spectra(cfg.path("noise_spectra"))
    fb_, L_ = sp_noise["engine"]
    w = weights_on_grid(fb_, L_, f)
    tgt = torch.as_tensor(target_from_weights(w), dtype=torch.float64)
    wt = torch.as_tensor(w)
    for n in S["branch_counts"]:
        rc = copy.deepcopy(cfg.raw); rc["material"]["n_branches"] = n
        sp_n = ParamSpace.from_config(Config(rc))
        g = torch.Generator().manual_seed(0)
        z = torch.randn(S["branch_starts"], sp_n.dim, generator=g, dtype=torch.float64).requires_grad_()
        b = torch.as_tensor(sp_n.bounds)
        opt = torch.optim.Adam([z], lr=0.05)
        for _ in range(S["branch_steps"]):
            th = b[:, 0] + torch.sigmoid(z) * (b[:, 1] - b[:, 0])
            L = torch.stack([torch.sum(wt * (absorption_from_theta(th, float(T), f, sp_n) - tgt) ** 2, -1) for T in cfg.operating_temps], 1)
            loss = (torch.logsumexp(L * 50, 1) / 50).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            th = b[:, 0] + torch.sigmoid(z) * (b[:, 1] - b[:, 0])
            Aw = torch.stack([(absorption_from_theta(th, float(T), f, sp_n) * wt).sum(-1) for T in cfg.operating_temps], 1).min(1).values
        rows.append(dict(study="design_capacity_engine", n_branches=n, best_Aw_worst=float(Aw.max()), median_Aw_worst=float(Aw.median())))
        print(f"  design n={n}: best worst-case A_w={float(Aw.max()):.3f} (median over starts {float(Aw.median()):.3f})", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "branches.csv", index=False)

print("done; results in", OUT)
