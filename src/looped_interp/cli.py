"""Command line entry point.

    python -m looped_interp.cli lens   --model toy
    python -m looped_interp.cli sae    --model toy
    python -m looped_interp.cli causal --model toy

Swap ``--model toy`` for ``--model ouro`` (or a Hugging Face id) on a machine
that has the weights. ``--text-file`` takes one prompt per line.
"""

from __future__ import annotations

import argparse
import json

import torch

from .causal import ablation_effects, persistence
from .hooks import LoopTap
from .lens import decision_iteration, kl_to_final, loop_logits, step_sizes
from .models import load_ouro, load_toy
from .sae import cross_loop_fvu

DEFAULT_PROMPTS = [
    "The capital of France is",
    "If Alice is older than Bob and Bob is older than Carol, then the oldest is",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    "Water boils at 100 degrees Celsius, which in Fahrenheit is",
    "The opposite of hot is cold. The opposite of up is",
    "She put the keys in her bag and later looked for them in her",
]


def _load(args):
    if args.model == "toy":
        return load_toy()
    name = "ByteDance/Ouro-1.4B" if args.model == "ouro" else args.model
    return load_ouro(name, n_loops=args.loops)


def _batches(handle, args):
    if handle.tokenizer is None:  # toy model: random token ids
        g = torch.Generator().manual_seed(0)
        for _ in range(args.n_batches):
            yield torch.randint(0, 64, (16, 24), generator=g)
        return
    prompts = DEFAULT_PROMPTS
    if args.text_file:
        with open(args.text_file) as f:
            prompts = [line.rstrip("\n") for line in f if line.strip()]
    for p in prompts:
        yield handle.tokenizer(p, return_tensors="pt").input_ids.to(handle.device)


def cmd_lens(args):
    handle = _load(args)
    dec, kls, steps = [], [], []
    for ids in _batches(handle, args):
        _, tap = LoopTap.run(handle, ids.to(handle.device))
        ends = tap.stacked_ends()
        logits = loop_logits(handle, ends)
        dec.append(decision_iteration(logits).flatten().cpu())
        kls.append(kl_to_final(logits).cpu())
        steps.append(step_sizes(ends).cpu())
    dec = torch.cat(dec)
    out = {
        "model": handle.name,
        "n_loops": handle.n_loops,
        "share_of_tokens_decided_at_loop": [
            round((dec == t).float().mean().item(), 4) for t in range(handle.n_loops)
        ],
        "kl_final_vs_loop": [round(v, 4) for v in torch.stack(kls).mean(0).tolist()],
        "relative_step_size": [round(v, 4) for v in torch.stack(steps).mean(0).tolist()],
    }
    print(json.dumps(out, indent=2))
    return out


def cmd_sae(args):
    handle = _load(args)
    ups = []
    for ids in _batches(handle, args):
        _, tap = LoopTap.run(handle, ids.to(handle.device))
        u = tap.stacked_updates()                       # [T, B, S, d]
        ups.append(u.reshape(u.shape[0], -1, u.shape[-1]).float().cpu())
    updates = torch.cat(ups, dim=1)                     # [T, N, d]
    res = cross_loop_fvu(updates, n_features=args.features, k=args.k, steps=args.steps)
    T = handle.n_loops
    own = sum(res["per_loop"][i][i] for i in range(T)) / T
    cross = sum(res["per_loop"][i][j] for i in range(T) for j in range(T) if i != j) / (T * T - T)
    out = {
        "model": handle.name,
        "n_samples_per_loop": updates.shape[1],
        "fvu_per_loop_sae[train_loop][eval_loop]": [[round(v, 4) for v in r] for r in res["per_loop"]],
        "fvu_shared_sae[eval_loop]": [round(v, 4) for v in res["shared"]],
        "mean_own_fvu": round(own, 4),
        "mean_cross_fvu": round(cross, 4),
    }
    print(json.dumps(out, indent=2))
    return out


def cmd_causal(args):
    handle = _load(args)
    ids = next(iter(_batches(handle, args))).to(handle.device)
    _, tap = LoopTap.run(handle, ids)
    g = torch.Generator().manual_seed(0)
    d = tap.ends[0].shape[-1]
    random_dir = torch.randn(d, generator=g)
    # A direction the model actually uses: the top principal direction of the
    # loop-0 end states. Replace with an SAE decoder direction for real work.
    flat = tap.ends[0].reshape(-1, d).float().cpu()
    used_dir = torch.pca_lowrank(flat - flat.mean(0), q=1)[2][:, 0]
    out = {"model": handle.name}
    for label, direction in [("top_pc", used_dir), ("random", random_dir)]:
        out[label] = {
            "persistence_after_one_loop": [
                round(persistence(handle, ids, direction, loop=t), 4)
                for t in range(handle.n_loops - 1)
            ],
            **{
                k: ([round(x, 6) for x in v] if isinstance(v, list) else round(v, 4))
                for k, v in ablation_effects(handle, ids, direction).items()
            },
        }
    print(json.dumps(out, indent=2))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog="looped_interp")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in [("lens", cmd_lens), ("sae", cmd_sae), ("causal", cmd_causal)]:
        s = sub.add_parser(name)
        s.add_argument("--model", default="toy", help="toy, ouro, or a Hugging Face model id")
        s.add_argument("--loops", type=int, default=None, help="override the loop count (Ouro)")
        s.add_argument("--text-file", default=None)
        s.add_argument("--n-batches", type=int, default=8, help="toy model only")
        s.add_argument("--features", type=int, default=1024)
        s.add_argument("--k", type=int, default=16)
        s.add_argument("--steps", type=int, default=500)
        s.set_defaults(fn=fn)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    main()
