"""Inkling 2 Mini (thinkingmachines/Inkling-2-Mini): between-loop readouts.

NOT YET RUN. Written from the Hugging Face Transformers documentation page for
``inkling2_loop`` (docs v5.24.1), without access to the weights.

What the documentation says, and what it means here:

* 24 layers. Layers 6..17 run ``loop_num_passes`` (3) times, so a token makes
  6 + 3*12 + 6 = 48 layer visits. Config: ``loop_layer_index_start=6``,
  ``loop_layer_index_end=18``, ``loop_num_passes=3``.
* ``output_hidden_states=True`` returns one entry per layer VISIT (48), which
  gives the state at every loop boundary without any hooks.
* Passes are NOT linked only through the residual stream. A learned
  message-passing mechanism (``loop_gate_rank=64``) mixes the previous pass's
  residuals into the attention and MoE inputs of each loop layer. So the
  loop-boundary state is not the whole interface between passes. Any
  between-loop analysis of this model has to account for that side channel.
* It is a prelude / looped core / coda model. The plain logit lens on a
  loop-end state skips the 6 coda layers and should be treated as a rough
  readout only.
* Needs a recent Transformers (the docs are v5.24.1). The Ouro card pins
  transformers<4.56, so use a separate virtual environment for each model.
* The checkpoint is quantised (NVFP4 / MXFP8) and Transformers dequantises it
  on load. At bfloat16 that is roughly 53 GB for 26.4B parameters, which will
  not fit in 48 GB of memory. The documentation gives no memory figure, so
  check before downloading. The MLX builds fit, but need their own hooks.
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
    ``starts[p]`` is the input to the first core layer in pass p and
    ``ends[p]`` is the output of the last core layer in pass p.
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
    starts = torch.stack([out_of(v - 1) for v in layout.pass_start_visits()])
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
