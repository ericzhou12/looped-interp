"""Loss recovered when SAE reconstructions replace every loop's update inside Ouro.

Li et al. (arXiv 2612.21288), Section 3.2:

    LR = (CE_mean - CE_SAE) / (CE_mean - CE_orig)

CE_orig is the next-token loss of the unmodified model, CE_SAE the loss with all four
updates replaced by their SAE reconstructions, CE_mean the loss with each update
replaced by its mean. Published for Ouro-1.4B on 1,000 held-out FineWeb-Edu documents:
0.810 with one shared SAE, 0.782 with four per-loop SAEs.

The first four positions are left untouched and excluded from the loss, as in the
paper's other text analyses.

    python scripts/loss_recovered.py --sae runs/sae/ouro-1.4b --skip 16000 --docs 1000
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from cache_updates_docs import stream_docs  # noqa: E402

from looped_interp.hooks import LoopTap  # noqa: E402
from looped_interp.models import load_ouro  # noqa: E402
from looped_interp.sae import TopKSAE  # noqa: E402

SKIP = 4


def load_sae(path, device):
    ck = torch.load(path, map_location="cpu")
    sae = TopKSAE(ck["d"], ck["n_features"], ck["k"])
    sae.load_state_dict(ck["state"])
    return sae.to(device).eval(), [m.to(device) for m in ck["mean"]], [s.to(device) for s in ck["scale"]]


def splice(saes, means, scales):
    """update_fn that replaces update k by the reconstruction of ``saes[k]`` (positions >= SKIP)."""

    def fn(k, u):
        z = (u.float() - means[k]) / scales[k]
        rec = saes[k](z)[0] * scales[k] + means[k]
        out = u.clone()
        out[:, SKIP:] = rec[:, SKIP:].to(u.dtype)
        return out

    return fn


def mean_ablate(means):
    def fn(k, u):
        out = u.clone()
        out[:, SKIP:] = means[k].to(u.dtype)
        return out

    return fn


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-1.4B")
    ap.add_argument("--sae", required=True, help="directory written by sae_repro.py")
    ap.add_argument("--skip", type=int, default=16000)
    ap.add_argument("--docs", type=int, default=1000)
    ap.add_argument("--max-tokens", type=int, default=512)
    args = ap.parse_args()

    handle = load_ouro(args.model)
    tok, T, dev = handle.tokenizer, handle.n_loops, handle.device
    conds = {}
    shared_path = os.path.join(args.sae, "shared.pt")
    if os.path.exists(shared_path):
        sae, means, scales = load_sae(shared_path, dev)
        conds["shared"] = splice([sae] * T, means, scales)
    if all(os.path.exists(os.path.join(args.sae, f"per_loop{k}.pt")) for k in range(T)):
        loaded = [load_sae(os.path.join(args.sae, f"per_loop{k}.pt"), dev) for k in range(T)]
        means, scales = loaded[0][1], loaded[0][2]
        conds["per_loop"] = splice([l[0] for l in loaded], means, scales)
    if not conds:
        raise SystemExit(f"no SAEs found in {args.sae}: expected shared.pt and/or per_loop0..{T - 1}.pt")
    conds["mean"] = mean_ablate(means)

    tot = {k: 0.0 for k in ["orig", *conds]}
    n_tok = 0
    for i, text in enumerate(stream_docs(args.skip, args.docs)):
        ids = tok(text, truncation=True, max_length=args.max_tokens, return_tensors="pt").input_ids.to(dev)
        if ids.shape[1] <= SKIP + 8:
            continue
        tgt = ids[0, SKIP + 1 :]

        def loss(update_fn=None):
            logits, _ = LoopTap.run(handle, ids, update_fn=update_fn, store=False)
            return F.cross_entropy(logits[0, SKIP:-1].float(), tgt, reduction="sum").item()

        tot["orig"] += loss()
        for name, fn in conds.items():
            tot[name] += loss(fn)
        n_tok += tgt.numel()
        if (i + 1) % 100 == 0:
            print(f"{i + 1} docs  " + "  ".join(f"{k}={v / n_tok:.4f}" for k, v in tot.items()), flush=True)

    ce = {k: v / n_tok for k, v in tot.items()}
    out = {"model": args.model, "n_docs": args.docs, "n_tokens": n_tok, "cross_entropy": {k: round(v, 4) for k, v in ce.items()},
           "loss_recovered": {k: round((ce["mean"] - ce[k]) / (ce["mean"] - ce["orig"]), 4) for k in conds if k != "mean"},
           "paper": {"shared": 0.810, "per_loop": 0.782}}
    print(json.dumps(out, indent=2))
    with open(os.path.join(args.sae, "loss_recovered.json"), "w") as fh:
        json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
