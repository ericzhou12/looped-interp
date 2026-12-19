"""Inkling 2 Mini (thinkingmachines/Inkling-2-Mini): loop layout, and a reader for the PyTorch route.

For work on this model use ``inkling_mlx.py``. This module is the Transformers
(PyTorch) route. It does not fit on a 48 GB Mac: transformers 5.27.1 expands the
NVFP4 / MXFP8 expert weights to bfloat16 on load, 52.8 GB for 26.4B parameters.
It needs an 80 GB GPU. ``load_inkling`` and ``between_loop_report`` have still
never been run.

Corrected on 2026-12-19 after reading ``modeling_inkling2_loop.py`` and running the
model through MLX (docs/MAC_LOG.md). The first version of this file assumed the
residual stream is carried from one pass to the next. It is not:

* 24 layers; layers 6..17 run ``loop_num_passes`` (3) times, 48 layer visits.
* **Every pass restarts from the prelude output** (the state after layer 5).
* The previous pass reaches the next one only through a message bank: its mid-pass
  and end-of-pass states, RMS-normed, read by four learned queries per core layer
  and mixed into the attention and MoE inputs by rank-64 gates (``loop_gate_rank``).
* Only the last pass's residual stream continues into the 6 coda layers.

So the state at the end of pass 1 or 2 is not an input to the next pass's residual
stream, and "end minus start" across a pass boundary is not an update of anything.
``loop_states`` now returns the prelude output as the start of every pass.

``output_hidden_states=True`` returns one entry per layer visit (48) in Transformers.
In mlx-vlm, ``capture_layer_ids`` at the first visit of passes 2 and 3 returns the
reset prelude state, not the previous pass's end.

Needs a recent Transformers (5.27.1 here). The Ouro card pins transformers<4.56, so
each model has its own virtual environment.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class LoopLayout:
    n_layers: int = 24
    loop_start: int = 6
    loop_end: int = 18      # exclusive
    n_passes: int = 3

    @property
    def core_len(self) -> int:
        return self.loop_end - self.loop_start

    @property
    def n_visits(self) -> int:
        return self.n_layers + (self.n_passes - 1) * self.core_len

    def pass_end_visits(self) -> list[int]:
        """0-based layer-visit index of the last core layer in each pass."""
        return [self.loop_start + (p + 1) * self.core_len - 1 for p in range(self.n_passes)]

    def pass_start_visits(self) -> list[int]:
        return [self.loop_start + p * self.core_len for p in range(self.n_passes)]

    @classmethod
    def from_config(cls, text_config) -> "LoopLayout":
        return cls(
            n_layers=text_config.num_hidden_layers,
            loop_start=text_config.loop_layer_index_start,
            loop_end=text_config.loop_layer_index_end,
            n_passes=text_config.loop_num_passes,
        )


def loop_states(hidden_states, layout: LoopLayout):
    """Pick loop-boundary states out of ``output_hidden_states``.

    ``hidden_states`` is the tuple returned by the model. We accept either
    ``n_visits`` entries (one per layer visit) or ``n_visits + 1`` (embeddings
    first, as most Transformers models do) and raise on anything else, so a
    wrong assumption fails loudly instead of shifting every index by one.

    Returns ``(starts, ends)``, each ``[n_passes, batch, seq, d]``.
    ``ends[p]`` is the output of the last core layer in pass p. ``starts[p]`` is the
    input to the first core layer in pass p, which is the prelude output for EVERY
    pass, because each pass restarts from it.
    """
    n = len(hidden_states)
    if n == layout.n_visits + 1:
        out_of = lambda visit: hidden_states[visit + 1]      # output of that visit
    elif n == layout.n_visits:
        out_of = lambda visit: hidden_states[visit]
    else:
        raise ValueError(
            f"expected {layout.n_visits} or {layout.n_visits + 1} hidden states, got {n}"
        )
    ends = torch.stack([out_of(v) for v in layout.pass_end_visits()])
    prelude = out_of(layout.loop_start - 1)
    starts = torch.stack([prelude] * layout.n_passes)
    return starts, ends


def load_inkling(name: str = "thinkingmachines/Inkling-2-Mini", device_map="auto"):
    """Load the text-only causal LM and its tokenizer. See the module docstring."""
    from transformers import AutoTokenizer, Inkling2LoopForCausalLM

    tok = AutoTokenizer.from_pretrained(name)
    model = Inkling2LoopForCausalLM.from_pretrained(
        name, dtype=torch.bfloat16, device_map=device_map
    ).eval()
    cfg = model.config
    layout = LoopLayout.from_config(getattr(cfg, "text_config", cfg))
    return model, tok, layout


@torch.no_grad()
def between_loop_report(model, tok, layout: LoopLayout, prompts: list[str]) -> dict:
    """First measurements: how much each pass changes the state, and how similar passes are."""
    import torch.nn.functional as F

    step, cos_updates, cos_states = [], [], []
    for p in prompts:
        ids = tok(p, return_tensors="pt").to(model.device)
        out = model(**ids, output_hidden_states=True)
        starts, ends = loop_states(out.hidden_states, layout)
        starts, ends = starts.float(), ends.float()
        upd = ends - starts
        # relative size of each pass's update
        step.append((upd.norm(dim=-1) / starts.norm(dim=-1).clamp_min(1e-8)).mean((1, 2)).cpu())
        # do consecutive passes write in the same direction? end up in the same place?
        cos_updates.append(F.cosine_similarity(upd[:-1], upd[1:], dim=-1).mean((1, 2)).cpu())
        cos_states.append(F.cosine_similarity(ends[:-1], ends[1:], dim=-1).mean((1, 2)).cpu())
    mean = lambda xs: [round(v, 4) for v in torch.stack(xs).mean(0).tolist()]
    return {
        "n_passes": layout.n_passes,
        "relative_update_size_per_pass": mean(step),
        "cosine_between_consecutive_pass_updates": mean(cos_updates),
        "cosine_between_consecutive_pass_end_states": mean(cos_states),
    }
