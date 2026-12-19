"""TopK sparse autoencoder and the shared-versus-per-loop comparison.

Following Li et al. (arXiv 2612.21288), the SAE input is each loop's UPDATE
(loop end minus loop start), standardised with that loop's own mean and scale.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class Standardizer:
    mean: torch.Tensor
    scale: torch.Tensor

    @classmethod
    def fit(cls, x: torch.Tensor) -> "Standardizer":
        mean = x.mean(0)
        scale = (x - mean).norm(dim=-1).mean().clamp_min(1e-8) / x.shape[-1] ** 0.5
        return cls(mean, scale)

    def __call__(self, x):
        return (x - self.mean.to(x.device)) / self.scale.to(x.device)

    def inverse(self, z):
        return z * self.scale.to(z.device) + self.mean.to(z.device)


class TopKSAE(nn.Module):
    def __init__(self, d_in: int, n_features: int, k: int):
        super().__init__()
        self.k = k
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        self.enc = nn.Linear(d_in, n_features)
        self.dec = nn.Linear(n_features, d_in, bias=False)
        with torch.no_grad():
            self.dec.weight.copy_(self.enc.weight.t())
            self.normalise_decoder()

    @torch.no_grad()
    def normalise_decoder(self):
        self.dec.weight.div_(self.dec.weight.norm(dim=0, keepdim=True).clamp_min(1e-8))

    def encode(self, x):
        pre = self.enc(x - self.b_dec)
        vals, idx = pre.topk(self.k, dim=-1)
        return torch.zeros_like(pre).scatter_(-1, idx, vals.relu())

    def decode(self, f):
        return self.dec(f) + self.b_dec

    def forward(self, x):
        f = self.encode(x)
        return self.decode(f), f


def fvu(sae: TopKSAE, x: torch.Tensor) -> float:
    """Fraction of variance unexplained. 0 is perfect, 1 is no better than the mean."""
    with torch.no_grad():
        recon, _ = sae(x)
        num = (x - recon).pow(2).sum()
        den = (x - x.mean(0)).pow(2).sum().clamp_min(1e-8)
        return (num / den).item()


def train_sae(
    x: torch.Tensor,
    n_features: int = 4096,
    k: int = 32,
    steps: int = 2000,
    batch: int = 2048,
    lr: float = 3e-4,
    seed: int = 0,
    device: str | None = None,
) -> TopKSAE:
    """x: [n_samples, d], already standardised."""
    torch.manual_seed(seed)
    device = device or x.device
    sae = TopKSAE(x.shape[-1], n_features, min(k, n_features)).to(device)
    with torch.no_grad():
        sae.b_dec.copy_(x.mean(0))
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    n = x.shape[0]
    for _ in range(steps):
        xb = x[torch.randint(0, n, (min(batch, n),))].to(device).float()
        recon, _ = sae(xb)
        loss = (recon - xb).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sae.normalise_decoder()
    return sae.eval()


def cross_loop_fvu(updates: torch.Tensor, holdout: float = 0.2, **train_kw) -> dict:
    """Do the loops need separate dictionaries?

    updates: [n_loops, n_samples, d] raw loop updates.

    Trains one SAE per loop and one shared SAE on all loops, then reports

    * ``per_loop[i][j]``: SAE trained on loop i, evaluated on held-out loop j.
      The diagonal is "own", the rest is "cross".
    * ``shared[j]``: the shared SAE on held-out loop j.

    If cross is close to own, the loops share a feature space and one
    dictionary is enough. If cross is much worse, each loop writes in its own
    basis.
    """
    T, n, _ = updates.shape
    n_test = max(1, int(n * holdout))
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(0))
    test_idx, train_idx = perm[:n_test], perm[n_test:]

    stds = [Standardizer.fit(updates[t, train_idx].float()) for t in range(T)]
    train = [stds[t](updates[t, train_idx].float()) for t in range(T)]
    test = [stds[t](updates[t, test_idx].float()) for t in range(T)]

    per = [train_sae(train[t], **train_kw) for t in range(T)]
    shared = train_sae(torch.cat(train), **train_kw)

    dev = next(shared.parameters()).device
    return {
        "per_loop": [[fvu(per[i], test[j].to(dev)) for j in range(T)] for i in range(T)],
        "shared": [fvu(shared, test[j].to(dev)) for j in range(T)],
        "saes": {"per_loop": per, "shared": shared, "standardizers": stds},
    }
