"""Causal tests: does an edit to the loop state survive the next loop?

``persistence`` follows Li et al. (arXiv 2612.21288), Section 3.4, Equation 3:

    pi_k = <delta h_{k+1}, p> / |p|^2        (inner product and norm summed over positions)

where p is the change the edit makes to the OUTGOING state of loop k and
delta h_{k+1} is the change of the next loop's outgoing state. In Ouro the
outgoing state is taken after the RMSNorm that ends every loop, which is what
``handle.state`` returns. The edit itself is made to the loop's raw output
(before that norm), as in the paper, where removals are subtracted from the
update U_k = C(h_{k-1}) - h_{k-1}.

``ablation_effects`` is still this repo's own definition: it scores KL to the
clean output over all positions, whereas the paper's superadditivity ratio uses
the rise in next-token loss after concept tokens.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .hooks import LoopTap, at_loops, project_out


@torch.no_grad()
def persistence(handle, input_ids, direction: torch.Tensor, loop: int = 0) -> float:
    """Share of an edit made at the end of ``loop`` still present one loop later.

    We remove ``direction`` from the state at the end of ``loop`` and compare
    with a clean run. ``d_now`` is the change we made; ``d_next`` is the change
    at the end of the following loop. The score is the projection of ``d_next``
    onto ``d_now``, as a fraction of ``|d_now|^2``:

    * near 1: the edit carried through untouched
    * near 0: the next loop wrote the removed information back ("repair")
    """
    if loop + 1 >= handle.n_loops:
        raise ValueError("need a loop after the edited one")
    _, clean = LoopTap.run(handle, input_ids)
    _, edited = LoopTap.run(handle, input_ids, edit_fn=at_loops({loop}, project_out(direction)))
    d_now = (handle.state(edited.ends[loop]) - handle.state(clean.ends[loop])).float()
    d_next = (handle.state(edited.ends[loop + 1]) - handle.state(clean.ends[loop + 1])).float()
    num = (d_next * d_now).sum()
    den = d_now.pow(2).sum().clamp_min(1e-12)
    return (num / den).item()


@torch.no_grad()
def ablation_effects(handle, input_ids, direction: torch.Tensor) -> dict:
    """Output change from removing a direction at one loop versus at every loop.

    Returns KL(clean || edited) on the next-token distribution for each single
    loop, for all loops at once, and the ratio

        superadditivity = effect(all loops) / sum of effects(single loops)

    A ratio well above 1 means single-loop ablations understate a feature's
    importance because the other loops compensate. Ablate at every loop before
    concluding that a feature does not matter.
    """
    clean_logits, _ = LoopTap.run(handle, input_ids)
    clean = F.log_softmax(clean_logits.float(), -1)

    def kl(loops) -> float:
        logits, _ = LoopTap.run(handle, input_ids, edit_fn=at_loops(loops, project_out(direction)))
        lp = F.log_softmax(logits.float(), -1)
        return (clean.exp() * (clean - lp)).sum(-1).mean().item()

    single = [kl({t}) for t in range(handle.n_loops)]
    every = kl("all")
    return {
        "single_loop_kl": single,
        "all_loops_kl": every,
        "superadditivity": every / max(sum(single), 1e-12),
    }
