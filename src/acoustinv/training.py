"""Training loops (CPU-friendly) for the forward surrogate and the three inverse models."""
from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .models import ConditionalVAE, ForwardSurrogate, InverseNet

torch.set_flush_denormal(True)  # avoids very slow CPU arithmetic on denormal floats


def _tensors(d):
    return (torch.as_tensor(d["theta_norm"]), torch.as_tensor(d["T_norm"]), torch.as_tensor(d["alpha"]))


def _loop(model, params, step_fn, train, val, epochs, lr, batch, patience, log, name):
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(2, patience // 3))
    n = train[0].shape[0]
    best, best_state, wait, hist = np.inf, None, 0, []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, batch):
            idx = perm[i : i + batch]
            loss = step_fn(*(t[idx] for t in train), train=True)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            tot += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            vl = step_fn(*val, train=False).item()
        sched.step(vl)
        hist.append(dict(epoch=ep + 1, train=tot / n, val=vl))
        if log and (ep % max(1, epochs // 10) == 0 or ep == epochs - 1):
            print(f"[{name}] epoch {ep+1:3d}/{epochs}  train {tot/n:.5f}  val {vl:.5f}  ({time.time()-t0:.0f}s)", flush=True)
        if vl < best - 1e-7:
            best, best_state, wait = vl, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                if log:
                    print(f"[{name}] early stop at epoch {ep+1}", flush=True)
                break
    model.load_state_dict(best_state)
    return hist


def train_forward(cfg, train, val, p_dim, n_freq, log=True):
    c = cfg["forward"]
    model = ForwardSurrogate(p_dim, n_freq, tuple(c["hidden"]), c.get("act", "silu"), c.get("dropout", 0.0))
    tr, va = _tensors(train), _tensors(val)
    loss_kind = c.get("loss", "bce+mse")

    def step(th, T, a, train):
        # BCE keeps gradients alive near α≈0; MSE term aligns the objective with the reported metric
        lg = model.logits(th, T)
        if loss_kind == "mse":
            return F.mse_loss(torch.sigmoid(lg), a)
        return F.binary_cross_entropy_with_logits(lg, a) + 10.0 * F.mse_loss(torch.sigmoid(lg), a)

    hist = _loop(model, list(model.parameters()), step, tr, va, c["epochs"], c["lr"], c["batch"], c["patience"], log, "forward")
    return model, hist


def train_direct_inverse(cfg, train, val, p_dim, n_freq, log=True):
    """Naive baseline: regress θ directly from α (ignores non-uniqueness)."""
    c = cfg["inverse"]
    model = InverseNet(n_freq, p_dim, tuple(c["hidden"]), c.get("act", "silu"))
    tr, va = _tensors(train), _tensors(val)

    def step(th, T, a, train):
        return F.mse_loss(model(a, T), th)

    hist = _loop(model, list(model.parameters()), step, tr, va, c["epochs"], c["lr"], c["batch"], c["patience"], log, "direct-inverse")
    return model, hist


def train_tandem(cfg, forward, train, val, p_dim, n_freq, log=True, name="tandem"):
    """Tandem network (Liu et al. 2018): inverse net trained through a frozen forward model, so it only needs
    to find *a* θ that reproduces α — resolving the one-to-many ambiguity. ``forward`` is either the learned
    surrogate or :class:`acoustinv.physics.PhysicsForward` (exact differentiable physics)."""
    c = cfg["inverse"]
    model = InverseNet(n_freq, p_dim, tuple(c["hidden"]), c.get("act", "silu"))
    for p in forward.parameters():
        p.requires_grad_(False)
    forward.eval()  # (no-op for PhysicsForward)
    tr, va = _tensors(train), _tensors(val)
    lam = float(c["tandem_param_weight"])

    def step(th, T, a, train):
        th_hat = model(a, T)
        return F.mse_loss(forward(th_hat, T), a) + lam * F.mse_loss(th_hat, th)

    hist = _loop(model, list(model.parameters()), step, tr, va, c["epochs"], c["lr"], c["batch"], c["patience"], log, name)
    return model, hist


def train_cvae(cfg, forward, train, val, p_dim, n_freq, log=True):
    """Conditional VAE p(θ | α, T); the decoded θ is also pushed through ``forward`` so samples reproduce α."""
    c = cfg["cvae"]
    model = ConditionalVAE(n_freq, p_dim, c["latent"], tuple(c["hidden"]))
    for p in forward.parameters():
        p.requires_grad_(False)
    forward.eval()  # (no-op for PhysicsForward)
    tr, va = _tensors(train), _tensors(val)
    beta, gam, fb = float(c["beta"]), float(c["forward_weight"]), float(c.get("free_bits", 0.0))

    def step(th, T, a, train):
        th_hat, mu, logvar = model(th, a, T)
        rec = F.mse_loss(th_hat, th)
        kl_dim = (0.5 * (mu**2 + logvar.exp() - 1 - logvar)).mean(0)      # KL per latent dimension
        kl = torch.clamp(kl_dim, min=fb).sum()                              # free bits: avoid posterior collapse
        return rec + beta * kl / p_dim + gam * F.mse_loss(forward(th_hat, T), a)

    hist = _loop(model, list(model.parameters()), step, tr, va, c["epochs"], c["lr"], c["batch"], c["patience"], log, "cvae")
    return model, hist


def save_model(model, path: Path, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load_model(cls, path: Path, **kwargs):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = cls(**kwargs)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m
