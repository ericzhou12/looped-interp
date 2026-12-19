"""Inkling 2 Mini on Apple silicon (MLX): read and edit what passes between loop passes.

Runs the official checkpoint through ``mlx-vlm`` (>= 0.8.5), which keeps the expert
weights in their native NVFP4 / MXFP8 form, so the model needs about 18 GB instead of
the 53 GB that the PyTorch loader's dequantised copy takes.

How the loop works. Checked on 2026-12-19 against both the Transformers reference
(``modeling_inkling2_loop.py``, transformers 5.27.1) and mlx-vlm 0.8.5, and confirmed
on the weights (docs/MAC_LOG.md):

* 24 layers. Layers 0-5 are the prelude, 6-17 the core, 18-23 the coda. The core runs
  ``num_passes`` (3) times: 48 layer visits per token.
* The residual stream is NOT carried from one pass to the next. Every pass restarts
  from the prelude output.
* A pass hands the next one a **message bank** only: per token, two vectors of width
  2304, the state halfway through the pass and the state at its end, each RMS-normed.
  Pass 3 reads pass 2's bank; it does not see pass 1's.
* In each core layer of passes 2 and 3, four learned queries (attention query, key,
  value, MLP input) each take a softmax-weighted mix of the two bank vectors. A
  rank-64 gate then blends that message into the sublayer input:
  ``(1 - tanh(.)) * x + tanh(.) * message``.
* Only the last pass's residual stream continues into the coda.

Consequences for interpretability, which make this model unlike Ouro:

* "The state between loops" is the bank, not a loop-boundary residual. SAEs, lenses
  and ablations for the between-pass interface belong on the bank.
* With the messages switched off, passes 2 and 3 repeat pass 1 exactly, so the model
  reduces to its own one-pass version. Everything looping adds flows through the gates.
* Stopping after pass p and running the coda is an exact truncation (``num_passes=p``),
  not a lens approximation, because a pass never depends on later passes. Inkling 2 Mini
  was only trained to answer after pass 3, so early readouts are off-distribution for it;
  the variable-loop research checkpoint was trained at 1 to 5 passes.

``traced_forward`` re-implements ``TextModel.__call__`` without a KV cache (full-sequence
forwards only) and is checked against the model's own output by ``verify``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import mlx.core as mx

# bank_fn(reading_pass, bank) -> new bank or None. ``reading_pass`` is the 0-based index
# of the pass about to READ the bank (1 or 2 for a three-pass model).
BankFn = Callable[[int, mx.array], Optional[mx.array]]
# layer_bank_fn(reading_pass, core_layer, bank) -> the bank THAT LAYER reads, or None.
# Lets an edit reach only some core layers (core_layer runs from 0 to 11).
LayerBankFn = Callable[[int, int, mx.array], Optional[mx.array]]


@dataclass
class Trace:
    prelude: mx.array = None                               # [B, S, d] state entering every pass
    pass_mid: list = field(default_factory=list)           # per pass: state halfway through the core
    pass_end: list = field(default_factory=list)           # per pass: state after the last core layer
    banks: list = field(default_factory=list)              # banks[i] is read by pass i + 1: [B, S, 2, d] float32
    message_weights: list = field(default_factory=list)    # per reading pass: [n_core, B, S, 4, 2] softmax weights
    exit_logits: list = field(default_factory=list)        # per pass: logits if the model stopped after that pass
    logits: mx.array = None                                # the model's output (after the last pass)


def load(name: str = "thinkingmachines/Inkling-2-Mini"):
    """Returns ``(model, tokenizer)``. Needs about 18 GB of memory."""
    from mlx_vlm import load as _load

    model, processor = _load(name)
    return model, getattr(processor, "tokenizer", processor)


def load_varloop(name: str = "thinkingmachines/TML-d24-varloop-research", num_passes: int = 3,
                 shim_root: str = "runs/shims"):
    """Load the variable-loop research checkpoint, which mlx-vlm 0.8.5 refuses to load.

    mlx-vlm's config check rejects ``loop_config.is_varloop``. The Transformers reference
    implementation has no special case for it: the checkpoint is the same architecture,
    trained at 1 to 5 passes, and the pass count is just ``loop_num_passes``. So this
    builds a directory of symlinks to the cached checkpoint with a config whose flag is
    cleared, and loads that. ``traced_forward(num_passes=...)`` then runs any pass count
    on the loaded model.

    This is this repo's workaround, not a supported path. Check the model's behaviour
    (a sensible answer at 3 passes) before trusting numbers from it.
    """
    import json
    import os

    from huggingface_hub import snapshot_download

    src = snapshot_download(name, allow_patterns=["*.json", "*.jinja", "*.safetensors", "tiktoken/*"])
    shim = os.path.join(shim_root, name.replace("/", "__"))
    os.makedirs(shim, exist_ok=True)
    for root, _, files in os.walk(src):
        rel = os.path.relpath(root, src)
        os.makedirs(os.path.join(shim, rel), exist_ok=True)
        for f in files:
            dst = os.path.join(shim, rel, f)
            if f == "config.json" and rel == ".":
                continue
            if not os.path.lexists(dst):
                os.symlink(os.path.realpath(os.path.join(root, f)), dst)
    cfg = json.load(open(os.path.join(src, "config.json")))
    cfg["text_config"]["loop_config"]["is_varloop"] = False
    cfg["text_config"]["loop_config"]["num_passes"] = num_passes
    with open(os.path.join(shim, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2)
    return load(shim)


def _coda_logits(lm, x, blocks):
    """Run the coda and the output head from a pass-end state. Does not mutate ``blocks``."""
    tm, loop = lm.model, lm.model.loop
    blocks = list(blocks)
    for index in range(loop.core_end, len(tm.layers)):
        x = tm.layers[index](x, blocks, None, None)
    h = tm.final_input(blocks, x)[..., 0, :]
    return lm._logits_from_norm(tm.norm(h))


def traced_forward(
    model,
    input_ids: mx.array,
    *,
    messages: bool = True,
    bank_fn: Optional[BankFn] = None,
    layer_bank_fn: Optional[LayerBankFn] = None,
    num_passes: Optional[int] = None,
    exits: bool = False,
    record_weights: bool = False,
    inputs_embeds: Optional[mx.array] = None,
) -> Trace:
    """One full-sequence forward pass of the text model, recording the between-pass interface.

    messages:    False drops every message, which makes all passes repeat pass 1.
    bank_fn:     edit the bank a pass is about to read (see ``BankFn``).
    num_passes:  run this many passes instead of the configured number.
    exits:       also compute the logits the model would give if it stopped after each pass.
    """
    lm = model.language_model
    tm, loop = lm.model, lm.model.loop
    n_pass = loop.num_passes if num_passes is None else num_passes
    core = range(loop.core_start, loop.core_end)
    tr = Trace()

    x = tm.embed(input_ids) if inputs_embeds is None else inputs_embeds
    blocks: list = []
    for index in range(loop.core_start):
        x = tm.layers[index](x, blocks, None, None)
    prelude, prelude_blocks = x, blocks.copy()
    tr.prelude = prelude

    bank = None
    for p in range(n_pass):
        x, blocks = prelude, prelude_blocks.copy()
        weights = []
        for index in core:
            msg = None
            if bank is not None and messages:
                bk = bank
                if layer_bank_fn is not None:
                    alt = layer_bank_fn(p, index - loop.core_start, bank)
                    bk = bank if alt is None else alt
                query = tm.message_queries[index - loop.core_start]
                scores = (query @ bk.swapaxes(-1, -2)) * x.shape[-1] ** -0.5
                w = mx.softmax(scores, axis=-1)
                msg = w @ bk
                if record_weights:
                    weights.append(w)
            x = tm.layers[index](x, blocks, None, msg)
        # blocks is now [.., prelude partial, mid-pass state]; the layers append to it in place
        mid = blocks[len(prelude_blocks) + 1 :]
        tr.pass_mid.append(mid[0] if mid else None)
        tr.pass_end.append(x)
        if record_weights and weights:
            tr.message_weights.append(mx.stack(weights))
        if exits or p == n_pass - 1:
            lg = _coda_logits(lm, x, blocks)
            if exits:
                tr.exit_logits.append(lg)
            if p == n_pass - 1:
                tr.logits = lg
        if p < n_pass - 1:
            bank = mx.fast.rms_norm(mx.stack([*mid, x], axis=-2).astype(mx.float32), None, 1e-6)
            if bank_fn is not None:
                new = bank_fn(p + 1, bank)
                if new is not None:
                    bank = new
            tr.banks.append(bank)
    return tr


def verify(model, input_ids: mx.array, atol: float = 0.0) -> dict:
    """Check ``traced_forward`` against the model's own forward pass, and the claims in the docstring.

    Raises if the traced logits differ from the model's by more than ``atol``.
    """
    lm = model.language_model
    ref = model(input_ids).logits
    tr = traced_forward(model, input_ids, exits=True)
    off = traced_forward(model, input_ids, messages=False)
    one = traced_forward(model, input_ids, num_passes=1)
    mx.eval(ref, tr.logits, off.logits, one.logits, *tr.exit_logits)
    gap = float(mx.abs(ref.astype(mx.float32) - tr.logits.astype(mx.float32)).max())
    if gap > atol:
        raise RuntimeError(f"traced_forward differs from the model's own logits by {gap:.3g}")
    f32 = lambda a: a.astype(mx.float32)
    return {
        "max_abs_logit_difference_vs_model": gap,
        # with messages off every pass repeats pass 1, so the output equals the one-pass model's
        "messages_off_equals_one_pass": float(mx.abs(f32(off.logits) - f32(one.logits)).max()),
        "pass_ends_equal_with_messages_off": [
            float(mx.abs(f32(off.pass_end[0]) - f32(e)).max()) for e in off.pass_end
        ],
        # exit after pass 1 must equal the one-pass model; exit after the last pass is the model
        "exit_after_pass1_equals_one_pass": float(mx.abs(f32(tr.exit_logits[0]) - f32(one.logits)).max()),
        "bank_shape": list(tr.banks[0].shape),
        "n_banks": len(tr.banks),
    }


class GateTap:
    """Record, or override, the gates that blend messages into the core layers.

    Each core layer has four ``MessageController`` modules (attention query, key, value
    and MLP input). A controller computes two gates from the sublayer input x and the
    message m, each a vector of width d in (-1, 1):

        out = (1 - forget) * x + gain * m

    Inside ``with GateTap(model) as tap:`` every controller call is recorded in
    ``tap.gates[(reading_pass, core_layer, name)] = (forget, gain)``. Pass ``use=`` a
    dict of that shape (from an earlier run) to compute the blend with THOSE gates
    instead, while x and m stay whatever the current run produces. That separates what a
    bank edit does through the gates from what it does through the message itself.

    ``reading_pass`` counts controller calls, so use it with one ``traced_forward`` call
    per ``with`` block.
    """

    NAMES = ("attn", "k", "v", "mlp")

    def __init__(self, model, use: Optional[dict] = None, record: bool = True):
        self.tm = model.language_model.model
        self.use, self.record = use, record
        self.gates: dict = {}
        self._orig = []

    def _wrap(self, ctrl, core_layer, name):
        tap, calls = self, [0]

        def call(x, message):
            rp = calls[0] + 1
            calls[0] += 1
            pair = mx.concatenate([mx.fast.rms_norm(v, None, ctrl.eps) for v in (x, message)], axis=-1)
            hidden = (pair.astype(ctrl.down_weight.dtype) @ ctrl.down_weight.T).astype(mx.float32)
            forget = mx.tanh(hidden @ ctrl.forget_weight.T)
            gain = mx.tanh(hidden @ ctrl.gain_weight.T)
            key = (rp, core_layer, name)
            if tap.record:
                tap.gates[key] = (forget, gain)
            if tap.use is not None and key in tap.use:
                forget, gain = tap.use[key]
            return (1 - forget) * x + gain * message

        return call

    def __enter__(self):
        loop = self.tm.loop
        for index in range(loop.core_start, loop.core_end):
            ctrls = self.tm.layers[index].controllers
            for name in self.NAMES:
                self._orig.append((ctrls, name, ctrls[name]))
                ctrls[name] = self._wrap(ctrls[name], index - loop.core_start, name)
        return self

    def __exit__(self, *exc):
        for ctrls, name, orig in self._orig:
            ctrls[name] = orig
        self._orig = []
