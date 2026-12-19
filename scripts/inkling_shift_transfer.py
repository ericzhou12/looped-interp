"""Is Inkling 2 Mini's "final pass" vector the same on different text, and how sure are we?

Background (scripts/inkling_pass_counter.py, 2026-12-19): adding the token-averaged
difference between bank 2 and bank 1 to the bank of a 2-pass run recovers most of the
3-pass model's loss. That was measured separately on WikiText and on chat-formatted
GSM8K, each with its own vector, one random-vector control and no error bars. This
script closes those three gaps:

* **Same vector?** Cosine between the vectors measured on each pair of datasets, next
  to the split-half cosine inside each dataset (the ceiling that sampling noise alone
  allows).
* **Does it transfer?** Each dataset's held-out passages are run with their own vector
  and with every other dataset's vector, and with the two parts of their own vector
  that lie along and across each other one.
* **Controls.** ``--controls`` random vectors of the same norm per slot, and as many
  vectors with the same coordinates in shuffled order (same norm and same heavy tail).
* **Error bars.** 95% intervals from resampling held-out passages.

Loss is the mean over passages of the per-passage next-token loss, as in the earlier
scripts; on GSM8K it is taken on the answer only. ``gsm8k_generated`` is the model's
own greedy answers and needs ``scripts/inkling_generate.py`` to have run; on that text
the loss is low by construction, so read the KL column.

    python scripts/inkling_shift_transfer.py --out runs/inkling_shift_transfer.json
    python scripts/inkling_shift_transfer.py --datasets wikitext,gsm8k_chat,gsm8k_generated --tokens 320 ...
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from inkling_first_look import ce, load_passages  # noqa: E402
from inkling_pass_counter import SKIP, kl_from  # noqa: E402

from looped_interp.inkling_mlx import load, traced_forward  # noqa: E402

DESCRIBE = {
    "wikitext": "wikitext-103-raw-v1 test paragraphs",
    "gsm8k_chat": "GSM8K test questions + reference solutions in chat format; loss on the answer only",
    "gsm8k_generated": "GSM8K test questions + the model's own greedy answers in chat format; loss on the answer only",
}
BASE = ("exit_pass1", "exit_pass2", "model")


def split(items, n_calib):
    """Calibration passages spread over the list, the rest held out (same rule as inkling_pass_counter)."""
    step = max(1, len(items) // n_calib)
    idx = set(range(0, len(items), step)[:n_calib])
    return [items[i] for i in sorted(idx)], [items[i] for i in range(len(items)) if i not in idx]


def mean_shift(model, calib):
    """Token mean of bank 2 - bank 1 per slot, ``[2, d]``, and the same from each half of the passages."""
    sums, counts = [], []
    for e, _ in calib:
        tr = traced_forward(model, mx.array([e]))
        s = (tr.banks[1][0, SKIP:] - tr.banks[0][0, SKIP:]).sum(0)
        mx.eval(s)
        sums.append(np.array(s, dtype=np.float64))
        counts.append(len(e) - SKIP)
        del tr
        mx.clear_cache()
    sums, counts = np.stack(sums), np.array(counts)
    halves = [sums[h::2].sum(0) / counts[h::2].sum() for h in (0, 1)]
    return sums.sum(0) / counts.sum(), halves, int(counts.sum())


def cos_by_slot(a, b):
    return [round(float((a[s] * b[s]).sum() / (np.linalg.norm(a[s]) * np.linalg.norm(b[s]) + 1e-12)), 4)
            for s in range(a.shape[0])]


def along_and_across(v, ref):
    """Split ``v`` per slot into its projection on ``ref`` and the remainder."""
    coef = (v * ref).sum(-1, keepdims=True) / ((ref * ref).sum(-1, keepdims=True) + 1e-12)
    return coef * ref, v - coef * ref


def control_vectors(v, n, seed):
    rng = np.random.default_rng(seed)
    out = {}
    for i in range(n):
        g = rng.standard_normal(v.shape)
        out[f"random_{i}"] = g / np.linalg.norm(g, axis=-1, keepdims=True) * np.linalg.norm(v, axis=-1, keepdims=True)
        out[f"shuffled_{i}"] = np.stack([rng.permutation(v[s]) for s in range(v.shape[0])])
    return out


def evaluate(model, held, vectors, label):
    """Per-passage loss and KL(full model || condition): exits 1-3, then a 2-pass run with each vector added."""
    names = list(BASE) + list(vectors)
    loss, kl = {k: [] for k in names}, {k: [] for k in names}
    mxv = {k: mx.array(v.astype(np.float32)) for k, v in vectors.items()}
    t0 = time.time()
    for i, (e, start) in enumerate(held):
        ids, sk = mx.array([e]), max(start - 1, SKIP)      # position start-1 predicts the first answer token
        tr = traced_forward(model, ids, exits=True)
        ref = nn.log_softmax(tr.exit_logits[2][0, sk:].astype(mx.float32), axis=-1)
        v = [ce(lg, ids, skip=sk) for lg in tr.exit_logits] + [kl_from(ref, lg, sk) for lg in tr.exit_logits]
        mx.eval(v, ref)
        del tr
        for k, x, y in zip(BASE, v[:3], v[3:]):
            loss[k].append(float(x))
            kl[k].append(float(y))
        for k, vec in mxv.items():
            lg = traced_forward(model, ids, num_passes=2,
                                bank_fn=lambda rp, b, vec=vec: b + vec if rp == 1 else None).logits
            v = [ce(lg, ids, skip=sk), kl_from(ref, lg, sk)]
            mx.eval(v)
            loss[k].append(float(v[0]))
            kl[k].append(float(v[1]))
        mx.clear_cache()
        if (i + 1) % 10 == 0 or i == 0:
            show = [k for k in names if not k.startswith(("random_", "shuffled_"))]
            print(f"{label} {i + 1}/{len(held)}  {time.time() - t0:.0f}s  "
                  + "  ".join(f"{k}={np.mean(loss[k]):.3f}" for k in show), flush=True)
    return loss, kl


def summarise(loss, kl, n_boot, seed):
    """Means, the share of the pass-2 to pass-3 gap each vector recovers, and passage-bootstrap 95% intervals."""
    L = {k: np.array(v) for k, v in loss.items()}
    K = {k: np.array(v) for k, v in kl.items()}
    n = len(L["model"])
    boot = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))

    def share(k, idx):
        e2 = L["exit_pass2"][idx].mean(-1)
        return (e2 - L[k][idx].mean(-1)) / (e2 - L["model"][idx].mean(-1))

    def kl_cut(k, idx):
        return 1 - K[k][idx].mean(-1) / K["exit_pass2"][idx].mean(-1)

    ci = lambda x: [round(float(np.percentile(x, q)), 3) for q in (2.5, 97.5)]
    every = slice(None)
    out = {}
    for k in L:
        row = {"loss": round(float(L[k].mean()), 4), "kl_to_full_model": round(float(K[k].mean()), 4)}
        if k not in BASE:
            row |= {
                "share_of_loss_gap_recovered": round(float(share(k, every)), 3),
                "share_ci95": ci(share(k, boot)),
                "kl_reduction_vs_exit_pass2": round(float(kl_cut(k, every)), 3),
                "kl_reduction_ci95": ci(kl_cut(k, boot)),
            }
        out[k] = row
    for kind in ("random", "shuffled"):
        ks = [k for k in L if k.startswith(kind + "_")]
        if ks:
            s = [out[k]["share_of_loss_gap_recovered"] for k in ks]
            c = [out[k]["kl_reduction_vs_exit_pass2"] for k in ks]
            out[f"{kind}_controls"] = {
                "n": len(ks),
                "share_of_loss_gap_recovered[min,mean,max]": [round(min(s), 3), round(float(np.mean(s)), 3), round(max(s), 3)],
                "kl_reduction_vs_exit_pass2[min,mean,max]": [round(min(c), 3), round(float(np.mean(c)), 3), round(max(c), 3)],
            }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--datasets", default="wikitext,gsm8k_chat", help="comma-separated, from: " + ", ".join(DESCRIBE))
    ap.add_argument("--calib", type=int, default=30)
    ap.add_argument("--eval", type=int, default=60)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--controls", type=int, default=5, help="random and shuffled control vectors, each")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    DATASETS = tuple(args.datasets.split(","))
    assert len(DATASETS) >= 2 and all(d in DESCRIBE for d in DATASETS), DATASETS
    model, tok = load(args.model)
    mx.set_cache_limit(2 * 1024**3)
    t0 = time.time()

    held, vec, halves, n_calib = {}, {}, {}, {}
    for name in DATASETS:
        calib, held[name] = split(load_passages(tok, name, args.calib + args.eval, args.tokens), args.calib)
        vec[name], halves[name], tokens = mean_shift(model, calib)
        n_calib[name] = {"passages": len(calib), "tokens": tokens}
        print(f"{name}: vector from {len(calib)} passages, {tokens} tokens, {time.time() - t0:.0f}s", flush=True)

    out = {
        "model": args.model,
        "datasets": {d: DESCRIBE[d] for d in DATASETS},
        "max_tokens_per_passage": args.tokens,
        "calibration": n_calib,
        "vector_norm_by_slot[mid,end]": {d: [round(float(np.linalg.norm(vec[d][s])), 2) for s in range(2)] for d in DATASETS},
        "cosine_between_datasets[mid,end]": {f"{a} | {b}": cos_by_slot(vec[a], vec[b])
                                             for i, a in enumerate(DATASETS) for b in DATASETS[i + 1:]},
        "split_half_cosine_within_dataset[mid,end]": {d: cos_by_slot(*halves[d]) for d in DATASETS},
    }
    print(json.dumps(out, indent=2), flush=True)

    for name in DATASETS:
        vectors = {"own_vector": vec[name]}
        for other in DATASETS:
            if other != name:
                along, across = along_and_across(vec[name], vec[other])
                vectors |= {f"vector_from_{other}": vec[other], f"own_part_along_{other}": along,
                            f"own_part_across_{other}": across}
        vectors |= control_vectors(vec[name], args.controls, args.seed)
        loss, kl = evaluate(model, held[name], vectors, name)
        out[name] = {
            "n_eval_passages": len(held[name]),
            "n_eval_tokens": sum(len(e) for e, _ in held[name]),
            "conditions": summarise(loss, kl, args.boot, args.seed),
            "per_passage": {"loss": loss, "kl": kl},
        }
        brief = {k: v for k, v in out[name]["conditions"].items() if not k.startswith(("random_", "shuffled_")) or k.endswith("controls")}
        print(json.dumps({name: brief}, indent=2), flush=True)

    out["seconds"] = round(time.time() - t0)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=2)
        np.savez(os.path.splitext(args.out)[0] + "_vectors.npz", **{d: vec[d] for d in DATASETS})
    print(f"done in {out['seconds']}s")


if __name__ == "__main__":
    main()
