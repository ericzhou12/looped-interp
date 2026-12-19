"""Per-loop readouts with no trained parameters.

``loop_logits`` decodes the state at the end of every loop with the model's own
final norm and output head. For Ouro this is the intended readout: it is trained
to predict the next token at every loop. For re-read models such as Huginn this
plain lens is known to mislead, and you would decode through the coda instead.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.no_grad()
def loop_logits(handle, ends: torch.Tensor) -> torch.Tensor:
    """ends: [n_loops, batch, seq, d] -> logits [n_loops, batch, seq, vocab]."""
    return handle.unembed(handle.final_norm(ends))


def decision_iteration(logits: torch.Tensor) -> torch.Tensor:
    """First loop after which the top token never changes again.

    logits: [n_loops, batch, seq, vocab] -> int tensor [batch, seq], 0-based.
    A value of 0 means the first loop already picked the final answer.
    """
    top = logits.argmax(-1)                      # [T, B, S]
    agree = top == top[-1]                       # agrees with the final answer
    # settled[t] is True when loops t..T-1 all agree with the final answer
    settled = torch.flip(torch.cumprod(torch.flip(agree, [0]).int(), 0), [0]).bool()
    return settled.int().argmax(0)


def kl_to_final(logits: torch.Tensor) -> torch.Tensor:
    """KL(final || loop t) per loop, averaged over batch and positions. [n_loops]."""
    logp = F.log_softmax(logits.float(), -1)
    final = logp[-1]
    kl = (final.exp() * (final - logp)).sum(-1)  # [T, B, S]
    return kl.mean((1, 2))


def step_sizes(ends: torch.Tensor) -> torch.Tensor:
    """Relative change of the state between consecutive loops. [n_loops - 1]."""
    diff = (ends[1:] - ends[:-1]).float().norm(dim=-1)
    base = ends[:-1].float().norm(dim=-1).clamp_min(1e-8)
    return (diff / base).mean((1, 2))
