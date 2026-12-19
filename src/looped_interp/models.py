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
    # Module applied to a loop's output before the NEXT loop reads it, or None if the
    # next loop reads the output as is. Ouro applies its final norm at every loop
    # boundary, so for Ouro this is the same module as ``final_norm``.
    between_loops: Optional[nn.Module] = None

    @property
    def device(self):
        return next(self.model.parameters()).device

    def state(self, ends: torch.Tensor) -> torch.Tensor:
        """Loop-end outputs (what ``LoopTap.ends`` holds) -> the state the next loop reads.

        In Li et al.'s notation for Ouro: ``ends`` is C(h_{k-1}) and this returns
        h_k = N(C(h_{k-1})). Persistence is defined on h_k, updates on C(h_{k-1}) - h_{k-1}.
        """
        return ends if self.between_loops is None else self.between_loops(ends)


def pick_device() -> str:
    import os

    if os.environ.get("LOOPED_INTERP_DEVICE"):          # e.g. "cpu" for dry runs while the GPU is busy
        return os.environ["LOOPED_INTERP_DEVICE"]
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

    First run on 2026-12-19 (Ouro-1.4B, transformers 4.54.1, MPS); see docs/MAC_LOG.md.

    What Ouro's modelling code does, which the rest of this repo relies on:

    * ``model.model.layers`` (24 layers) runs ``total_ut_steps`` times. Every loop
      always runs; nothing is skipped.
    * ``model.model.norm`` is applied after EVERY loop and the next loop reads the
      normed state: h_k = N(C(h_{k-1})). So ``LoopTap.ends`` (the last layer's output)
      is pre-norm, and ``handle.state(ends)`` gives what the next loop reads.
    * The per-loop readout is ``lm_head(h_k)``, i.e. ``lm_head(norm(ends[k]))``: the
      norm is applied once, not twice.
    * ``early_exit_threshold`` only selects WHICH loop's state is read out, per token
      (first loop where the cumulative exit probability reaches the threshold). At 1.0
      that is the last loop unless rounding trips it early; ``verify_handle`` checks
      the output against the last loop's readout.
    """
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    device = device or pick_device()
    # float32 everywhere: Ouro-1.4B is 5.7 GB in float32. Measured against float32 on MPS
    # (133 tokens, 2026-12-19): float16 keeps top-1 at 100% with 0.2% state error, bfloat16
    # (the checkpoint's own dtype) drops top-1 to 97-98.5% with 1.5% state error.
    dtype = dtype or torch.float32

    cfg = AutoConfig.from_pretrained(name, trust_remote_code=True)
    if n_loops is not None:
        cfg.total_ut_steps = n_loops
    cfg.early_exit_threshold = 1.0
    # Analysis runs are full-sequence forwards and need no KV cache. With the pinned
    # transformers 4.54.1 the cache also cannot be built: Ouro's
    # UniversalTransformerCache assigns `self.key_cache`, which is a read-only
    # property on `Cache` in 4.54/4.55 (see docs/MAC_LOG.md, 2026-12-19).
    cfg.use_cache = False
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
    _patch_ouro_cache(model)
    handle = LoopedHandle(model, list(layers), norm, head, cfg.total_ut_steps, tok, name, between_loops=norm)
    verify_handle(handle)
    return handle


def _patch_ouro_cache(model) -> None:
    """Make Ouro's own KV cache usable on transformers 4.54/4.55, the versions its card recommends.

    There ``Cache.key_cache`` / ``value_cache`` are read-only properties and
    ``Cache.get_mask_sizes`` indexes ``self.layers``, which Ouro's
    ``UniversalTransformerCache`` leaves empty. We shadow the two properties and add the
    mask-size method. Checked on 2026-12-19: cached greedy decoding then returns the same
    tokens as uncached full-sequence decoding (3 GSM8K prompts, 40 tokens each, 6 loops).
    """
    import sys

    cache_cls = getattr(sys.modules.get(type(model).__module__), "UniversalTransformerCache", None)
    if cache_cls is None or getattr(cache_cls, "_looped_interp_patched", False):
        return
    for name in ("key_cache", "value_cache"):
        if isinstance(getattr(cache_cls, name, None), property):
            setattr(cache_cls, name, None)

    def get_mask_sizes(self, cache_position, layer_idx=0):
        return self.get_seq_length(layer_idx) + cache_position.shape[0], 0

    cache_cls.get_mask_sizes = get_mask_sizes
    cache_cls._looped_interp_patched = True


@torch.no_grad()
def ouro_greedy(handle: LoopedHandle, input_ids: torch.Tensor, max_new_tokens: int, stop_ids=()) -> torch.Tensor:
    """Greedy decoding with Ouro's KV cache, one sequence. Returns prompt + answer ids."""
    import sys

    m = handle.model
    cache_cls = sys.modules[type(m).__module__].UniversalTransformerCache
    cache = cache_cls(m.config.num_hidden_layers * m.config.total_ut_steps)
    out = m(input_ids, past_key_values=cache, use_cache=True)
    new = []
    for _ in range(max_new_tokens):
        nxt = out.logits[0, -1].argmax().item()
        new.append(nxt)
        if nxt in stop_ids:
            break
        out = m(torch.tensor([[nxt]], device=input_ids.device), past_key_values=cache, use_cache=True)
    return torch.cat([input_ids, torch.tensor([new], device=input_ids.device)], dim=1)


@torch.no_grad()
def verify_handle(handle: LoopedHandle, atol: float = 1e-2) -> None:
    """Check the assumptions the rest of the code makes about a model.

    1. The layer list is called exactly ``n_loops`` times per forward pass.
    2. ``unembed(final_norm(last loop end))`` reproduces the model's own logits.
    3. Each loop reads ``handle.state(previous loop end)``: nothing else happens
       between two loops.

    If (2) fails, the model does something between the last loop and the head
    that we are not modelling, and the per-loop lens needs adjusting before you
    trust it. If (3) fails, ``between_loops`` is wrong and updates, persistence
    and edits are all measured against the wrong state.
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
    for t in range(tap.n_loops - 1):
        gap = (tap.starts[t + 1].float() - handle.state(tap.ends[t]).float()).abs().max().item()
        if gap > atol:
            raise RuntimeError(
                f"{handle.name}: loop {t + 1} does not start from handle.state(end of loop {t}) "
                f"(max difference {gap:.3g}). Check LoopedHandle.between_loops."
            )
