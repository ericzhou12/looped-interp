"""TopK sparse autoencoder and the shared-versus-per-loop comparison.

The recipe follows Li et al. (arXiv 2612.21288), Section 3.2 and Appendix B:

* Input: each loop's UPDATE (loop output minus loop input), standardised per loop as
  (U - mean) / s, with s the root-mean-square entry of the centred update.
* TopK SAE, 32,768 features, K = 64, decoder columns rescaled to unit norm after every
  step, encoder initialised as the transpose of a random decoder.
* Adam (0.9, 0.999), learning rate 2e-4, batches of 4,096, linear warm-up over the
  first 1,000 steps, linear decay to zero over the last 20% of steps, gradients
  clipped to norm 1.
* Loss: squared reconstruction error divided by the batch variance, plus 1/32 times
  an auxiliary loss in which features that have not fired for 5M training vectors
  reconstruct the remaining error from their 512 largest pre-activations.

One difference: the encoder here reads ``x - b_dec`` (as in Gao et al., which the
paper cites), where the paper's Equation 2 writes ``W_enc x + b_enc``. The two are
the same model with a shifted encoder bias.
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
        scale = (x - mean).pow(2).mean().sqrt().clamp_min(1e-8)   # root-mean-square entry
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
            # random unit-norm decoder; the encoder starts as its transpose
            self.normalise_decoder()
            self.enc.weight.copy_(self.dec.weight.t())
            self.enc.bias.zero_()

    @torch.no_grad()
    def normalise_decoder(self):
        self.dec.weight.div_(self.dec.weight.norm(dim=0, keepdim=True).clamp_min(1e-8))

    def pre_acts(self, x):
        return self.enc(x - self.b_dec)

    def encode(self, x):
        return self._topk(self.pre_acts(x), self.k)

    @staticmethod
    def _topk(pre, k):
        vals, idx = pre.topk(k, dim=-1)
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
    x,
    n_features: int = 4096,
    k: int = 32,
    steps: int = 2000,
    batch: int = 2048,
    lr: float = 2e-4,
    seed: int = 0,
    device: str | None = None,
    warmup: int = 1000,
    decay_frac: float = 0.2,
    aux_k: int = 512,
    aux_weight: float = 1 / 32,
    dead_after: int = 5_000_000,
    log_every: int = 0,
) -> TopKSAE:
    """Train a TopK SAE on already standardised vectors.

    x: a ``[n_samples, d]`` tensor, or a callable ``x(batch_size) -> [batch, d]`` tensor
    for data that does not fit in memory. Defaults other than size follow Li et al.
    """
    torch.manual_seed(seed)
    if callable(x):
        sample = x
        first = sample(batch)
    else:
        n = x.shape[0]
        sample = lambda b: x[torch.randint(0, n, (min(b, n),))]
        first = x[: min(n, 65536)]
    device = device or first.device
    sae = TopKSAE(first.shape[-1], n_features, min(k, n_features)).to(device)
    with torch.no_grad():
        sae.b_dec.copy_(first.float().mean(0))
    opt = torch.optim.Adam(sae.parameters(), lr=lr, betas=(0.9, 0.999))
    warmup = min(warmup, max(1, steps // 10))
    decay_start = int(steps * (1 - decay_frac))
    since_fired = torch.zeros(n_features, device=device)      # training vectors since each feature fired
    for step in range(steps):
        scale = min(1.0, (step + 1) / warmup)
        if step >= decay_start:
            scale *= max(0.0, (steps - step) / max(1, steps - decay_start))
        for g in opt.param_groups:
            g["lr"] = lr * scale

        xb = sample(batch).to(device).float()
        pre = sae.pre_acts(xb)
        f = sae._topk(pre, sae.k)
        recon = sae.decode(f)
        var = (xb - xb.mean(0)).pow(2).sum().clamp_min(1e-8)
        loss = (recon - xb).pow(2).sum() / var

        dead = since_fired > dead_after
        n_dead = int(dead.sum())
        if n_dead > 0 and aux_weight > 0:
            # dead features try to explain what the live ones left over
            err = (xb - recon).detach()
            pre_dead = pre.masked_fill(~dead, float("-inf"))
            vals, idx = pre_dead.topk(min(aux_k, n_dead), dim=-1)
            f_aux = torch.zeros_like(pre).scatter_(-1, idx, vals.relu())
            aux = (sae.dec(f_aux) - err).pow(2).sum() / (err - err.mean(0)).pow(2).sum().clamp_min(1e-8)
            if torch.isfinite(aux):
                loss = loss + aux_weight * aux

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(sae.parameters(), 1.0)
        opt.step()
        sae.normalise_decoder()
        with torch.no_grad():
            fired = (f > 0).any(0)
            since_fired += xb.shape[0]
            since_fired[fired] = 0
        if log_every and (step + 1) % log_every == 0:
            print(f"  sae step {step + 1}/{steps}  loss {loss.item():.4f}  dead {n_dead}", flush=True)
    sae.n_dead_at_end = int((since_fired > dead_after).sum())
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
