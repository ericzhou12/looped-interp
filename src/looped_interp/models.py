"""Model loading. Everything downstream only needs a ``LoopedHandle``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch
from torch import nn


@dataclass
class LoopedHandle:
    model: nn.Module          # callable on input_ids, returns logits or an object with .logits
    layers: list              # the looped block, in order
    final_norm: nn.Module     # norm applied before the output head
    unembed: nn.Module        # output head
    n_loops: int
    tokenizer: Any = None
    name: str = "looped"

    @property
    def device(self):
        return next(self.model.parameters()).device


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# --------------------------------------------------------------------------
# Toy model: a carry-loop transformer small enough to train in the tests.
# It has the same shape of interface as the real models (layers / norm / head).
# --------------------------------------------------------------------------
class _Block(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        t = x.shape[1]
        mask = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), 1)
        h = self.n1(x)
        x = x + self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.n2(x))


class ToyLoopedLM(nn.Module):
    """Tiny looped LM. The prompt enters once; the whole stack runs ``n_loops`` times."""

    def __init__(self, vocab=64, d=48, n_layers=2, heads=4, n_loops=4, max_len=64):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)
        self.layers = nn.ModuleList(_Block(d, heads) for _ in range(n_layers))
        self.norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.n_loops = n_loops

    def forward(self, input_ids):
        x = self.embed(input_ids) + self.pos(torch.arange(input_ids.shape[1], device=input_ids.device))
        for _ in range(self.n_loops):
            for layer in self.layers:
                x = layer(x)
        return self.lm_head(self.norm(x))


def load_toy(seed: int = 0, **kw) -> LoopedHandle:
    torch.manual_seed(seed)
    m = ToyLoopedLM(**kw).eval()
    return LoopedHandle(m, list(m.layers), m.norm, m.lm_head, m.n_loops, name="toy")


# --------------------------------------------------------------------------
# Ouro (ByteDance/Ouro-1.4B, Ouro-2.6B and the -Thinking variants)
# --------------------------------------------------------------------------
def load_ouro(
    name: str = "ByteDance/Ouro-1.4B",
    device: Optional[str] = None,
    dtype: Optional[torch.dtype] = None,
    n_loops: Optional[int] = None,
) -> LoopedHandle:
    """Load an Ouro checkpoint.

    NOT YET RUN: this was written from the model card, without access to the
    weights. The card asks for transformers<4.56 (4.54.1 recommended) and
    exposes ``total_ut_steps`` (default 4) and ``early_exit_threshold`` in the
    config. We keep the threshold at 1.0 so every loop always runs.

    The attribute lookup below guesses the usual Hugging Face layout
    (``model.model.layers``, ``model.model.norm``, ``model.lm_head``). If Ouro's
    remote code names things differently, ``verify_handle`` will say so; fix the
    three attribute paths here and nothing else needs to change.
    """
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    device = device or pick_device()
    dtype = dtype or (torch.float32 if device == "cpu" else torch.float16)

    cfg = AutoConfig.from_pretrained(name, trust_remote_code=True)
    if n_loops is not None:
        cfg.total_ut_steps = n_loops
    cfg.early_exit_threshold = 1.0
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        name, config=cfg, trust_remote_code=True, torch_dtype=dtype
    ).to(device).eval()

    base = getattr(model, "model", model)
    layers = getattr(base, "layers", None) or getattr(base, "h", None)
    norm = getattr(base, "norm", None) or getattr(base, "ln_f", None)
    head = getattr(model, "lm_head", None)
    if layers is None or norm is None or head is None:
        raise AttributeError(
            "Could not find layers / final norm / lm_head on the Ouro model. "
            "Print the model and update the attribute paths in load_ouro()."
        )
    handle = LoopedHandle(model, list(layers), norm, head, cfg.total_ut_steps, tok, name)
    verify_handle(handle)
    return handle


@torch.no_grad()
def verify_handle(handle: LoopedHandle, atol: float = 1e-2) -> None:
    """Check the assumptions the rest of the code makes about a model.

    1. The layer list is called exactly ``n_loops`` times per forward pass.
    2. ``unembed(final_norm(last loop end))`` reproduces the model's own logits.

    If (2) fails, the model does something between the last loop and the head
    that we are not modelling (Ouro may apply its norm at every loop boundary,
    for example), and the per-loop lens needs adjusting before you trust it.
    """
    from .hooks import LoopTap

    ids = torch.randint(0, 50, (1, 8), device=handle.device)
    logits, tap = LoopTap.run(handle, ids)
    if tap.n_loops != handle.n_loops:
        raise RuntimeError(
            f"{handle.name}: expected {handle.n_loops} loops, the layer list ran {tap.n_loops} times."
        )
    recon = handle.unembed(handle.final_norm(tap.ends[-1]))
    err = (recon.float() - logits.float()).abs().max().item()
    if err > atol:
        raise RuntimeError(
            f"{handle.name}: final-loop readout differs from the model's logits by {err:.3g}. "
            "The lens does not match how this model reads out its state."
        )
