"""How does the constant "final pass" vector in Inkling 2 Mini's message bank act?

Follows scripts/inkling_pass_counter.py, which found that adding the mean of
(bank 2 - bank 1) to the bank read by pass 2 makes a 2-pass model nearly as good as
the 3-pass one. All conditions here are on the 2-pass model, with the shift measured on
calibration passages and applied to held-out ones.

1. Dose: the shift scaled by alpha. Is the effect graded or a threshold?
2. Layers: the shift given only to the first or the second half of the core.
3. Gates or content: each core layer blends a message m into its input x as
   ``(1 - forget) * x + gain * m``, where the gates depend on x and m. The shift can act
   by changing the gates, by changing m itself, or both.
   - ``gates_only``: unshifted bank, but the gates taken from the shifted run.
   - ``content_only``: shifted bank, but the gates taken from the unshifted run.

4. Coordinates: Goodfire's early write-up on this model (20 Nov 2026,
   goodfire.com/research/interpreting-inkling-2-mini) reports that coordinate 2027 of the
   state leaving the core is strongly positive after passes 1 and 2 and strongly negative
   after pass 3, "presumably because the model does not expect any future loops". They
   ran no interventions. Here: is the shift concentrated on a few coordinates, and does
   the single largest one carry the effect?
   - ``shift_top1_coord_only`` / ``shift_top5_coords_only``: the shift restricted to its
     largest coordinates. ``shift_without_top1_coord``: everything except the largest.

    python scripts/inkling_mode_switch.py --calib 20 --eval 30 --out runs/inkling_mode_switch.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import mlx.core as mx

sys.path.insert(0, os.path.dirname(__file__))
from inkling_first_look import ce, cos, wikitext_paragraphs  # noqa: E402

from looped_interp.inkling_mlx import GateTap, load, traced_forward  # noqa: E402

SKIP = 4
ALPHAS = [-1.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--calib", type=int, default=20)
    ap.add_argument("--eval", type=int, default=30)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    model, tok = load(args.model)
    mx.set_cache_limit(2 * 1024**3)
    paras = wikitext_paragraphs(args.calib + args.eval)
    enc = [tok.encode(p)[: args.tokens] for p in paras]
    enc = [e for e in enc if len(e) >= 64]
    calib = enc[:: max(1, len(enc) // args.calib)][: args.calib]
    held = [e for e in enc if e not in calib]

    d = model.language_model.config.hidden_size
    s_delta, s_b1, s_b2, s_e3, n = mx.zeros((2, d)), mx.zeros((d,)), mx.zeros((d,)), mx.zeros((d,)), 0
    for e in calib:
        tr = traced_forward(model, mx.array([e]))
        e3n = mx.fast.rms_norm(tr.pass_end[2][0, SKIP:].astype(mx.float32), None, 1e-6)
        v = [(tr.banks[1][0, SKIP:] - tr.banks[0][0, SKIP:]).sum(0), tr.banks[0][0, SKIP:, 1].sum(0),
             tr.banks[1][0, SKIP:, 1].sum(0), e3n.sum(0)]
        mx.eval(v)
        s_delta, s_b1, s_b2, s_e3, n = s_delta + v[0], s_b1 + v[1], s_b2 + v[2], s_e3 + v[3], n + len(e) - SKIP
        del tr
    shift = s_delta / n
    mx.eval(shift)

    # Which coordinates carry the shift (end-of-pass slot)? Bank vectors are RMS-normed, so a
    # value of 1 is an average coordinate and the squared values of a vector sum to d = 2304.
    import numpy as np

    sh, b1, b2, e3m = (np.array(x.astype(mx.float32)) for x in (shift[1], s_b1 / n, s_b2 / n, s_e3 / n))
    order = np.argsort(-np.abs(sh))
    top = [int(i) for i in order[:8]]
    coords = {
        "top_coordinates_of_shift": top,
        "their_share_of_shift_squared_norm": [round(float(sh[i] ** 2 / (sh**2).sum()), 4) for i in top],
        "shift_value": [round(float(sh[i]), 2) for i in top],
        "mean_bank1_end_value": [round(float(b1[i]), 2) for i in top],
        "mean_bank2_end_value": [round(float(b2[i]), 2) for i in top],
        "mean_normed_pass3_end_value": [round(float(e3m[i]), 2) for i in top],
        "coordinate_2027": {"shift": round(float(sh[2027]), 2), "bank1_end": round(float(b1[2027]), 2),
                            "bank2_end": round(float(b2[2027]), 2), "normed_pass3_end": round(float(e3m[2027]), 2),
                            "rank_in_shift": int(np.where(order == 2027)[0][0]) + 1},
    }
    print(json.dumps(coords, indent=2), flush=True)

    def masked(keep_idx=None, drop_idx=None):
        m = np.zeros(d, np.float32) if keep_idx is not None else np.ones(d, np.float32)
        if keep_idx is not None:
            m[keep_idx] = 1
        if drop_idx is not None:
            m[drop_idx] = 0
        part = shift * mx.array(m)
        return lambda rp, b: b + part if rp == 1 else None

    def add(alpha):
        return lambda rp, b: b + alpha * shift if rp == 1 else None

    # The gate tap must not change anything when it only records.
    ids0 = mx.array([held[0]])
    plain_logits = traced_forward(model, ids0, num_passes=2).logits
    with GateTap(model) as chk:
        tapped_logits = traced_forward(model, ids0, num_passes=2).logits
        mx.eval(plain_logits, tapped_logits)
    gap = float(mx.abs(plain_logits.astype(mx.float32) - tapped_logits.astype(mx.float32)).max())
    print(f"gate tap check: max logit difference with recording only = {gap:.3g}; {len(chk.gates)} gates recorded", flush=True)
    if gap > 1e-3 or len(chk.gates) != 48:
        raise RuntimeError("GateTap changes the forward pass or missed controllers; fix it before trusting gate results")
    del chk

    def only_layers(lo, hi):
        return lambda rp, layer, b: b + shift if (rp == 1 and lo <= layer < hi) else None

    names = (["exit_pass2", "exit_pass3(model)"] + [f"alpha={a}" for a in ALPHAS]
             + ["shift_core_layers_0-5_only", "shift_core_layers_6-11_only", "gates_only", "content_only",
                "shift_top1_coord_only", "shift_top5_coords_only", "shift_without_top1_coord"])
    loss = {k: [] for k in names}
    cos3 = {k: [] for k in names if k != "exit_pass3(model)"}
    gate_stats = {k: [] for k in ["mean|gain| unshifted", "mean|gain| shifted", "mean|forget| unshifted", "mean|forget| shifted"]}
    t0 = time.time()
    for i, e in enumerate(held):
        ids = mx.array([e])
        tr = traced_forward(model, ids, exits=True)
        e3 = tr.pass_end[2]
        v = [ce(tr.exit_logits[1], ids), ce(tr.exit_logits[2], ids), cos(tr.pass_end[1], e3)]
        mx.eval(v, e3)
        loss["exit_pass2"].append(float(v[0])); loss["exit_pass3(model)"].append(float(v[1])); cos3["exit_pass2"].append(float(v[2]))
        del tr

        def run(name, **kw):
            r = traced_forward(model, ids, num_passes=2, **kw)
            v = [ce(r.logits, ids), cos(r.pass_end[1], e3)]
            mx.eval(v)
            loss[name].append(float(v[0])); cos3[name].append(float(v[1]))

        for a in ALPHAS:
            run(f"alpha={a}", bank_fn=add(a))
        run("shift_top1_coord_only", bank_fn=masked(keep_idx=top[:1]))
        run("shift_top5_coords_only", bank_fn=masked(keep_idx=top[:5]))
        run("shift_without_top1_coord", bank_fn=masked(drop_idx=top[:1]))
        run("shift_core_layers_0-5_only", layer_bank_fn=only_layers(0, 6))
        run("shift_core_layers_6-11_only", layer_bank_fn=only_layers(6, 12))

        # gates from each run, then cross them
        with GateTap(model) as plain:
            mx.eval(traced_forward(model, ids, num_passes=2).logits)
            mx.eval(*[g for pair in plain.gates.values() for g in pair])
        with GateTap(model) as shifted:
            mx.eval(traced_forward(model, ids, num_passes=2, bank_fn=add(1.0)).logits)
            mx.eval(*[g for pair in shifted.gates.values() for g in pair])
        st = [mx.stack([mx.abs(g[1]).mean() for g in plain.gates.values()]).mean(),
              mx.stack([mx.abs(g[1]).mean() for g in shifted.gates.values()]).mean(),
              mx.stack([mx.abs(g[0]).mean() for g in plain.gates.values()]).mean(),
              mx.stack([mx.abs(g[0]).mean() for g in shifted.gates.values()]).mean()]
        mx.eval(st)
        for k, x in zip(gate_stats, st):
            gate_stats[k].append(float(x))
        with GateTap(model, use=shifted.gates, record=False):
            run("gates_only")
        with GateTap(model, use=plain.gates, record=False):
            run("content_only", bank_fn=add(1.0))
        del plain, shifted
        mx.clear_cache()
        if (i + 1) % 5 == 0 or i == 0:
            print(f"{i + 1}/{len(held)}  {time.time() - t0:.0f}s  "
                  + "  ".join(f"{k}={sum(x) / len(x):.3f}" for k, x in loss.items()), flush=True)

    mean = lambda xs: round(sum(xs) / len(xs), 4)
    L = {k: mean(v) for k, v in loss.items()}
    gap = L["exit_pass2"] - L["exit_pass3(model)"]
    out = {
        "model": args.model, "data": "wikitext-103-raw-v1 test paragraphs",
        "n_calibration_passages": len(calib), "n_eval_passages": len(held), "n_eval_tokens": sum(len(e) for e in held),
        "coordinates": coords,
        "next_token_loss": L,
        "share_of_pass2_to_pass3_gain_recovered": {k: round((L["exit_pass2"] - v) / gap, 3) for k, v in L.items()
                                                   if k not in ("exit_pass2", "exit_pass3(model)")},
        "cos_of_pass_end_with_real_pass3_end": {k: mean(v) for k, v in cos3.items()},
        "gates": {k: mean(v) for k, v in gate_stats.items()},
        "seconds": round(time.time() - t0),
    }
    print(json.dumps(out, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
