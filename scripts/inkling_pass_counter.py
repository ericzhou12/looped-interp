"""Does Inkling 2 Mini's message bank tell a pass which pass it is?

Background (scripts/inkling_first_look.py, 2026-12-19): the same weights compute every
pass, and a pass sees only the prelude state plus the bank left by the previous pass.
Pass 2 reads bank 1 (written by pass 1) and pass 3 reads bank 2. Yet pass 3 ends in a
state nearly orthogonal to where passes 1 and 2 end, and the model is far better after
pass 3 than after pass 2. So whatever makes pass 3 special is in bank 2 minus bank 1.

This script splits that difference into a part that is the same for every token (the
mean of bank 2 minus bank 1, a candidate "pass counter") and the token-specific rest:

* ``two_pass + mean shift``: a 2-pass model whose bank gets the mean difference added.
  If a constant vector is what switches a pass into "final pass" mode, this should
  recover much of the 3-pass loss without running a third pass.
* ``three_pass - mean shift``: the 3-pass model with that vector removed from bank 2.
  If the constant part is necessary, this should fall back towards the 2-pass loss.
* ``two_pass + random``: control, a random vector of the same norm.
* 4 and 5 passes: what the model does beyond its training depth.

The mean difference is measured on calibration passages and applied to held-out ones.

    python scripts/inkling_pass_counter.py --calib 20 --eval 40 --out runs/inkling_pass_counter.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import mlx.core as mx
import mlx.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
from inkling_first_look import ce, cos, load_passages  # noqa: E402

from looped_interp.inkling_mlx import load, load_varloop, traced_forward  # noqa: E402

SKIP = 4


def kl_from(ref_logp, logits, skip):
    """Mean KL(full model || this condition) over positions from ``skip``: 0 means identical predictions."""
    lp = nn.log_softmax(logits[0, skip:].astype(mx.float32), axis=-1)
    return (mx.exp(ref_logp) * (ref_logp - lp)).sum(-1).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--calib", type=int, default=20)
    ap.add_argument("--eval", type=int, default=40)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", choices=["wikitext", "gsm8k_chat"], default="wikitext")
    ap.add_argument("--varloop", action="store_true",
                    help="load a variable-loop checkpoint through the config shim (see inkling_mlx.load_varloop)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    model, tok = load_varloop(args.model) if args.varloop else load(args.model)
    mx.set_cache_limit(2 * 1024**3)
    items = load_passages(tok, args.data, args.calib + args.eval, args.tokens)
    # interleave so calibration and evaluation passages come from all over the split
    step = max(1, len(items) // args.calib)
    calib_idx = set(range(0, len(items), step)[: args.calib])
    calib = [items[i][0] for i in sorted(calib_idx)]
    held_items = [items[i] for i in range(len(items)) if i not in calib_idx]
    held = [e for e, _ in held_items]

    # --- calibration: mean of bank 2 - bank 1, per slot ---------------------------------
    d = model.language_model.config.hidden_size
    s_delta, s_sq, s_b1, s_b2, n = mx.zeros((2, d)), 0.0, mx.zeros((2, d)), mx.zeros((2, d)), 0
    cos_b = [0.0, 0.0]
    for e in calib:
        tr = traced_forward(model, mx.array([e]))
        b1, b2 = tr.banks[0][0, SKIP:], tr.banks[1][0, SKIP:]          # [S, 2, d] float32
        dl = b2 - b1
        vals = [dl.sum(0), (dl * dl).sum((0, 2)), b1.sum(0), b2.sum(0),
                cos(b1[:, 0], b2[:, 0]), cos(b1[:, 1], b2[:, 1])]
        mx.eval(vals)
        s_delta, s_b1, s_b2 = s_delta + vals[0], s_b1 + vals[2], s_b2 + vals[3]
        s_sq = s_sq + vals[1]
        cos_b = [cos_b[0] + float(vals[4]), cos_b[1] + float(vals[5])]
        n += b1.shape[0]
        del tr
    mean_delta = s_delta / n                                           # [2, d]
    mx.eval(mean_delta)
    mean_sq = s_sq / n                                                 # [2]: mean |delta|^2 per slot
    const_share = [(float((mean_delta[s] ** 2).sum()) / float(mean_sq[s])) for s in range(2)]
    key = mx.random.key(args.seed)
    rnd = mx.random.normal((2, d), key=key)
    rnd = rnd / mx.sqrt((rnd**2).sum(-1, keepdims=True)) * mx.sqrt((mean_delta**2).sum(-1, keepdims=True))
    mx.eval(rnd)

    out = {
        "model": args.model,
        "data": {"wikitext": "wikitext-103-raw-v1 test paragraphs",
                 "gsm8k_chat": "GSM8K test questions + reference solutions in chat format; loss on the answer only"}[args.data],
        "n_calibration_passages": len(calib), "n_calibration_tokens": n,
        "n_eval_passages": len(held), "n_eval_tokens": sum(len(e) for e in held),
        "bank_vector_norm_by_construction": round(d**0.5, 2),          # bank vectors are RMS-normed: |v| = sqrt(d)
        "mean_delta_norm_by_slot[mid,end]": [round(float(mx.sqrt((mean_delta[s] ** 2).sum())), 2) for s in range(2)],
        "rms_delta_norm_by_slot[mid,end]": [round(float(mean_sq[s]) ** 0.5, 2) for s in range(2)],
        "share_of_delta_that_is_constant_across_tokens[mid,end]": [round(c, 3) for c in const_share],
        "cos_bank1_bank2_by_slot[mid,end]": [round(c / len(calib), 4) for c in cos_b],
    }
    print(json.dumps(out, indent=2), flush=True)

    add_mean = lambda rp, b: b + mean_delta if rp == 1 else None
    add_rand = lambda rp, b: b + rnd if rp == 1 else None
    sub_mean = lambda rp, b: b - mean_delta if rp == 2 else None
    # only the end-of-pass slot (index 1) shifted
    end_only_delta = mx.stack([mx.zeros((d,)), mean_delta[1]])
    add_mean_end = lambda rp, b: b + end_only_delta if rp == 1 else None
    # Controls with no token-specific content at all: every token reads the average bank.
    # First run (2026-12-19): both are WORSE than no messages (3.57 and 4.01 against 3.13),
    # so the constant vector helps only on top of real per-token messages. These are not a
    # valid stand-in for "one pass in final mode".
    mean_b1, mean_b2 = s_b1 / n, s_b2 / n
    const_b2 = lambda rp, b: mx.broadcast_to(mean_b2, b.shape) if rp == 1 else None
    const_b1 = lambda rp, b: mx.broadcast_to(mean_b1, b.shape) if rp == 1 else None

    conds = ["exit_pass1", "exit_pass2", "exit_pass3(model)", "two_pass+mean_shift", "two_pass+mean_shift_end_slot_only",
             "two_pass+random", "three_pass-mean_shift", "four_pass", "five_pass",
             "token_free_bank(mean of bank 2)", "token_free_bank(mean of bank 1)"]
    loss = {k: [] for k in conds}
    kl = {k: [] for k in conds}          # KL(full 3-pass model || condition), on the same positions as the loss
    geo = {k: [] for k in ["cos(end2,end3)", "cos(two_pass+mean_shift end, end3)", "cos(two_pass+mean_shift end, end2)",
                           "cos(three_pass-mean_shift end, end3)", "cos(three_pass-mean_shift end, end2)",
                           "cos(end3,end4)", "cos(end4,end5)", "cos(end2,end4)"]}
    weights, t0 = [], time.time()
    for i, (e, start) in enumerate(held_items):
        ids = mx.array([e])
        _ce = ce
        ce_ = lambda l, x: _ce(l, x, skip=max(start - 1, SKIP))      # position start-1 predicts the first answer token
        sk = max(start - 1, SKIP)
        tr = traced_forward(model, ids, exits=True)
        base = [ce_(l, ids) for l in tr.exit_logits]
        ref = nn.log_softmax(tr.exit_logits[2][0, sk:].astype(mx.float32), axis=-1)
        base_kl = [kl_from(ref, l, sk) for l in tr.exit_logits]
        e2, e3 = tr.pass_end[1], tr.pass_end[2]
        mx.eval(base, base_kl, ref, e2, e3)
        del tr
        row, g = [float(b) for b in base], {}
        krow = [float(b) for b in base_kl]

        a = traced_forward(model, ids, num_passes=2, bank_fn=add_mean)
        v = [ce_(a.logits, ids), cos(a.pass_end[1], e3), cos(a.pass_end[1], e2), kl_from(ref, a.logits, sk)]; mx.eval(v)
        row.append(float(v[0])); krow.append(float(v[3]))
        g["cos(two_pass+mean_shift end, end3)"] = float(v[1]); g["cos(two_pass+mean_shift end, end2)"] = float(v[2])
        del a
        for fn in (add_mean_end, add_rand):
            lg = traced_forward(model, ids, num_passes=2, bank_fn=fn).logits
            v = [ce_(lg, ids), kl_from(ref, lg, sk)]; mx.eval(v); row.append(float(v[0])); krow.append(float(v[1]))
        b = traced_forward(model, ids, bank_fn=sub_mean)
        v = [ce_(b.logits, ids), cos(b.pass_end[2], e3), cos(b.pass_end[2], e2), kl_from(ref, b.logits, sk)]; mx.eval(v)
        row.append(float(v[0])); krow.append(float(v[3]))
        g["cos(three_pass-mean_shift end, end3)"] = float(v[1]); g["cos(three_pass-mean_shift end, end2)"] = float(v[2])
        del b
        f5 = traced_forward(model, ids, num_passes=5, exits=True)
        v = [ce_(f5.exit_logits[3], ids), ce_(f5.exit_logits[4], ids), cos(f5.pass_end[2], f5.pass_end[3]),
             cos(f5.pass_end[3], f5.pass_end[4]), cos(f5.pass_end[1], f5.pass_end[3]), cos(e2, e3),
             kl_from(ref, f5.exit_logits[3], sk), kl_from(ref, f5.exit_logits[4], sk)]
        mx.eval(v)
        row += [float(v[0]), float(v[1])]; krow += [float(v[6]), float(v[7])]
        g["cos(end3,end4)"], g["cos(end4,end5)"], g["cos(end2,end4)"], g["cos(end2,end3)"] = (float(x) for x in v[2:6])
        del f5
        for fn in (const_b2, const_b1):
            lg = traced_forward(model, ids, num_passes=2, bank_fn=fn).logits
            v = [ce_(lg, ids), kl_from(ref, lg, sk)]; mx.eval(v); row.append(float(v[0])); krow.append(float(v[1]))
        for k, x in zip(conds, row):
            loss[k].append(x)
        for k, x in zip(conds, krow):
            kl[k].append(x)
        for k in geo:
            geo[k].append(g[k])
        weights.append(len(e))
        mx.clear_cache()
        if (i + 1) % 10 == 0 or i == 0:
            print(f"{i + 1}/{len(held)}  {time.time() - t0:.0f}s  "
                  + "  ".join(f"{k}={sum(x) / len(x):.3f}" for k, x in loss.items()), flush=True)

    mean = lambda xs: round(sum(xs) / len(xs), 4)
    L = {k: mean(v) for k, v in loss.items()}
    gap = L["exit_pass2"] - L["exit_pass3(model)"]
    out["next_token_loss"] = L
    out["share_of_pass2_to_pass3_gain"] = {
        "recovered_by_adding_mean_shift_to_two_pass": round((L["exit_pass2"] - L["two_pass+mean_shift"]) / gap, 3),
        "recovered_by_adding_mean_shift_end_slot_only": round((L["exit_pass2"] - L["two_pass+mean_shift_end_slot_only"]) / gap, 3),
        "recovered_by_adding_random_vector": round((L["exit_pass2"] - L["two_pass+random"]) / gap, 3),
        "lost_by_removing_mean_shift_from_three_pass": round((L["three_pass-mean_shift"] - L["exit_pass3(model)"]) / gap, 3),
    }
    out["kl_full_model_vs_condition"] = {k: mean(v) for k, v in kl.items()}
    out["geometry"] = {k: mean(v) for k, v in geo.items()}
    out["seconds"] = round(time.time() - t0)
    print(json.dumps({k: out[k] for k in ("next_token_loss", "kl_full_model_vs_condition", "share_of_pass2_to_pass3_gain", "geometry", "seconds")}, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
