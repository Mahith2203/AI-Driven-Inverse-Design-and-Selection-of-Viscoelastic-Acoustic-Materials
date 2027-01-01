"""Step 5 — Evaluate inverse models on held-out targets with the EXACT physics (re-simulation error).

Because many materials give the same absorption curve, parameter error is misleading; the fair metric is:
"if we build the proposed material, does it reproduce the target?"
"""
import numpy as np
import torch
from _common import setup

from acoustinv.config import save_json
from acoustinv.dataset import load_split
from acoustinv.models import ConditionalVAE, InverseNet
from acoustinv.params import ParamSpace
from acoustinv.physics import PhysicsForward, absorption_from_theta, absorption_numpy
from acoustinv.plotting import inverse_comparison
from acoustinv.training import load_model

cfg = setup(__doc__)
P, M = cfg.path("processed"), cfg.path("models")
space = ParamSpace.from_config(cfg)
p_dim, n_f, f = space.dim, len(cfg.freqs), cfg.freqs
te = load_split(P / "test.npz")
n = min(cfg["evaluation"]["n_test_inverse"], len(te["alpha"]))
rng = np.random.default_rng(cfg["seed"])
idx = rng.choice(len(te["alpha"]), n, replace=False)
A, Tn, T, th_true = (torch.as_tensor(te[k][idx]) for k in ("alpha", "T_norm", "T", "theta_norm"))

direct = load_model(InverseNet, M / "direct_inverse.pt", n_freq=n_f, p_dim=p_dim, hidden=tuple(cfg["inverse"]["hidden"]))
tand = load_model(InverseNet, M / "tandem.pt", n_freq=n_f, p_dim=p_dim, hidden=tuple(cfg["inverse"]["hidden"]))
tand_s = load_model(InverseNet, M / "tandem_surrogate.pt", n_freq=n_f, p_dim=p_dim, hidden=tuple(cfg["inverse"]["hidden"]))
cvae = load_model(ConditionalVAE, M / "cvae.pt", n_freq=n_f, p_dim=p_dim, latent=cfg["cvae"]["latent"], hidden=tuple(cfg["cvae"]["hidden"]))


def resim(u):
    th = space.sort_taus(space.denormalize(np.clip(u, 1e-4, 1 - 1e-4)))
    return absorption_numpy(th, T.numpy().astype(float), f, space), th


def metrics(a_hat, u):
    e = a_hat - A.numpy()
    rm = np.sqrt(np.mean(e**2, 1))
    return dict(resim_rmse_mean=float(rm.mean()), resim_rmse_median=float(np.median(rm)),
                frac_rmse_below_0p05=float((rm < 0.05).mean()), param_mae_norm=float(np.mean(np.abs(u - th_true.numpy()))))


out, props = {}, {}
with torch.no_grad():
    for name, model in (("direct", direct), ("tandem_surrogate", tand_s), ("tandem_physics", tand)):
        u = model(A, Tn).numpy()
        a_hat, th = resim(u)
        out[name], props[name] = metrics(a_hat, u), th
    # cVAE: sample K candidates per target and keep the one that best reproduces the target (exact physics)
    K = cfg["evaluation"]["n_cvae_samples"]
    S = cvae.sample(A, Tn, K)                                              # (n,K,P)
    pred = PhysicsForward(space, cfg)(S.reshape(-1, p_dim), Tn.repeat_interleave(K)).view(n, K, -1)
    best = torch.argmin(((pred - A[:, None]) ** 2).mean(-1), 1)
    u = S[torch.arange(n), best].numpy()
    a_hat, th = resim(u)
    out["cvae_best_of_K"], props["cvae"] = metrics(a_hat, u), th
    # diversity of cVAE proposals (mean pairwise distance in normalised θ space)
    out["cvae_best_of_K"]["candidate_diversity"] = float(torch.cdist(S, S).mean())

# physics refinement of the tandem proposal (exact, differentiable physics; per-sample temperature)
th0 = props["tandem_physics"]
u0 = np.clip(space.normalize(th0), 1e-4, 1 - 1e-4)
z = torch.tensor(np.log(u0 / (1 - u0)), requires_grad=True)
b = torch.as_tensor(space.bounds)
opt = torch.optim.Adam([z], lr=cfg["design"]["refine_lr"])
for _ in range(cfg["design"]["refine_steps"]):
    thz = b[:, 0] + torch.sigmoid(z) * (b[:, 1] - b[:, 0])
    loss = torch.mean((absorption_from_theta(thz, T.double(), f, space) - A.double()) ** 2)
    opt.zero_grad(); loss.backward(); opt.step()
u = torch.sigmoid(z).detach().numpy()
a_hat, _ = resim(u)
out["tandem_physics+refine"] = metrics(a_hat, u)
# reference: predicting the mean training curve for every target (no material information)
out["baseline_mean_curve"] = metrics(np.tile(load_split(P / "train.npz")["alpha"].mean(0), (n, 1)), th_true.numpy() * 0 + 0.5)

for k, v in out.items():
    print(f"{k:24s} " + "  ".join(f"{a}={b:.4f}" for a, b in v.items()))
save_json(dict(n_targets=n, results=out), cfg.path("results") / "inverse_metrics.json")
inverse_comparison(out, cfg.path("results") / "figures" / "05_inverse_comparison.png")
