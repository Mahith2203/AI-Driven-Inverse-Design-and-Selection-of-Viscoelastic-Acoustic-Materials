"""Neural networks: forward surrogate, direct inverse (baseline), tandem inverse and conditional VAE."""
from __future__ import annotations

import torch
import torch.nn as nn


ACTIVATIONS = {"silu": nn.SiLU, "relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU}


def mlp(sizes, act=nn.SiLU, out_act=None, dropout=0.0):
    act = ACTIVATIONS[act] if isinstance(act, str) else act
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(act())
            if dropout:
                layers.append(nn.Dropout(dropout))
    if out_act is not None:
        layers.append(out_act)
    return nn.Sequential(*layers)


class ForwardSurrogate(nn.Module):
    """[θ_norm, T_norm] -> α(f) ∈ [0,1]^F.

    The network predicts logits and is trained with binary cross-entropy on α ∈ [0,1]: unlike a sigmoid
    output trained with MSE, the gradient does not vanish when α is near 0 (most of the spectrum)."""

    def __init__(self, p_dim: int, n_freq: int, hidden=(256, 256, 256, 256), act="silu", dropout=0.0):
        super().__init__()
        self.net = mlp([p_dim + 1, *hidden, n_freq], act=act, dropout=dropout)

    def logits(self, theta_norm, T_norm):
        return self.net(torch.cat([theta_norm, T_norm.unsqueeze(-1)], -1))

    def forward(self, theta_norm, T_norm):
        return torch.sigmoid(self.logits(theta_norm, T_norm))


class InverseNet(nn.Module):
    """[α(f), T_norm] -> θ_norm ∈ [0,1]^P. Used both as the naive direct inverse and in the tandem."""

    def __init__(self, n_freq: int, p_dim: int, hidden=(512, 256, 256), act="silu", dropout=0.0):
        super().__init__()
        self.net = mlp([n_freq + 1, *hidden, p_dim], act=act, out_act=nn.Sigmoid(), dropout=dropout)

    def forward(self, alpha, T_norm):
        return self.net(torch.cat([alpha, T_norm.unsqueeze(-1)], -1))


class ConditionalVAE(nn.Module):
    """Generative inverse model p(θ | α, T): sample many physically different candidates for one target."""

    def __init__(self, n_freq: int, p_dim: int, latent: int = 4, hidden=(256, 256)):
        super().__init__()
        c = n_freq + 1
        self.latent = latent
        self.cond = mlp([c, 256, 128])
        self.enc = mlp([p_dim + 128, *hidden, 2 * latent])
        self.dec = mlp([latent + 128, *hidden, p_dim], out_act=nn.Sigmoid())

    def _c(self, alpha, T_norm):
        return self.cond(torch.cat([alpha, T_norm.unsqueeze(-1)], -1))

    def forward(self, theta_norm, alpha, T_norm):
        c = self._c(alpha, T_norm)
        mu, logvar = self.enc(torch.cat([theta_norm, c], -1)).chunk(2, -1)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.dec(torch.cat([z, c], -1)), mu, logvar

    @torch.no_grad()
    def sample(self, alpha, T_norm, n_samples: int):
        c = self._c(alpha, T_norm)                                # (B, 128)
        c = c.repeat_interleave(n_samples, 0)
        z = torch.randn(c.shape[0], self.latent)
        return self.dec(torch.cat([z, c], -1)).view(alpha.shape[0], n_samples, -1)
