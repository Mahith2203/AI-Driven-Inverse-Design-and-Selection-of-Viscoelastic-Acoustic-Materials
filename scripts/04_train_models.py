"""Step 4 — Train the forward surrogate and the inverse models (direct baseline, tandem, conditional VAE)."""
import time

import numpy as np
import torch
from _common import setup

from acoustinv.config import save_json
from acoustinv.dataset import load_split
from acoustinv.params import ParamSpace
from acoustinv.physics import PhysicsForward, absorption_numpy
from acoustinv.plotting import forward_examples, training_curves
from acoustinv.training import save_model, train_cvae, train_direct_inverse, train_forward, train_tandem

cfg = setup(__doc__)
P, M = cfg.path("processed"), cfg.path("models")
tr, va, te = (load_split(P / f"{s}.npz") for s in ("train", "val", "test"))
space = ParamSpace.from_config(cfg)
p_dim, n_f = space.dim, len(cfg.freqs)
torch.set_num_threads(max(1, torch.get_num_threads()))

fwd, h_f = train_forward(cfg, tr, va, p_dim, n_f)
save_model(fwd, M / "forward.pt", dict(p_dim=p_dim, n_freq=n_f, hidden=cfg["forward"]["hidden"]))

# ---- forward surrogate test metrics + speed vs exact physics --------------------------------------
with torch.no_grad():
    t0 = time.perf_counter()
    pred = fwd(torch.as_tensor(te["theta_norm"]), torch.as_tensor(te["T_norm"])).numpy()
    t_nn = time.perf_counter() - t0
t0 = time.perf_counter()
exact = absorption_numpy(te["theta"].astype(float), te["T"].astype(float), cfg.freqs, space)
t_ph = time.perf_counter() - t0
err = pred - te["alpha"]
fm = dict(rmse=float(np.sqrt(np.mean(err**2))), mae=float(np.mean(np.abs(err))),
          r2=float(1 - np.sum(err**2) / np.sum((te["alpha"] - te["alpha"].mean()) ** 2)),
          peak_alpha_mae=float(np.mean(np.abs(pred.max(1) - te["alpha"].max(1)))),
          peak_freq_error_octaves=float(np.median(np.abs(np.log2(cfg.freqs[pred.argmax(1)] / cfg.freqs[te["alpha"].argmax(1)])))),
          ms_per_sample_surrogate=1e3 * t_nn / len(te["alpha"]), ms_per_sample_exact_physics=1e3 * t_ph / len(te["alpha"]),
          exact_physics_consistency_max_abs=float(np.max(np.abs(exact - te["alpha"]))))
print("forward test:", fm)
order = np.argsort(-te["alpha"].max(1))
idx = np.r_[order[:2], order[len(order) // 3: len(order) // 3 + 2], order[-200:-198]]
forward_examples(cfg.freqs, te["alpha"][idx], pred[idx], cfg.path("results") / "figures" / "04_forward_examples.png")

dinv, h_d = train_direct_inverse(cfg, tr, va, p_dim, n_f)
save_model(dinv, M / "direct_inverse.pt", dict(n_freq=n_f, p_dim=p_dim, hidden=cfg["inverse"]["hidden"]))
phys = PhysicsForward(space, cfg)
tand_s, h_ts = train_tandem(cfg, fwd, tr, va, p_dim, n_f, name="tandem-surrogate")
save_model(tand_s, M / "tandem_surrogate.pt", dict(n_freq=n_f, p_dim=p_dim, hidden=cfg["inverse"]["hidden"]))
tand, h_t = train_tandem(cfg, phys, tr, va, p_dim, n_f, name="tandem-physics")
save_model(tand, M / "tandem.pt", dict(n_freq=n_f, p_dim=p_dim, hidden=cfg["inverse"]["hidden"]))
cvae, h_c = train_cvae(cfg, phys, tr, va, p_dim, n_f)
save_model(cvae, M / "cvae.pt", dict(n_freq=n_f, p_dim=p_dim, latent=cfg["cvae"]["latent"], hidden=cfg["cvae"]["hidden"]))

hists = {"forward surrogate": h_f, "direct inverse": h_d, "tandem (surrogate)": h_ts, "tandem (physics)": h_t, "cVAE (physics)": h_c}
save_json(hists, cfg.path("results") / "training_histories.json")   # lets scripts/13 replot without retraining
training_curves(hists, cfg.path("results") / "figures" / "04_training_curves.png")
save_json(dict(forward_test=fm, epochs=dict(forward=len(h_f), direct=len(h_d), tandem_surrogate=len(h_ts), tandem_physics=len(h_t), cvae=len(h_c))),
          cfg.path("results") / "forward_metrics.json")
