"""Cache Ouro's per-loop updates on FineWeb-Edu to disk, for SAE training.

Follows Li et al. (arXiv 2612.21288), Appendix B: the first 512 tokens of each
document, the first four positions dropped, half of the remaining positions kept at
random. The update of loop k is the loop's output minus its input,
U_k = C(h_{k-1}) - h_{k-1}, taken before the RMSNorm that ends the loop.

Writes, under ``--out``:

    updates_loop{k}.f16   float16 memmap [n_kept, d_model], one file per loop
    tokens.i32            int32 memmap [n_kept]: the token at each kept position
    doc.i32               int32 memmap [n_kept]: index of the document it came from
    meta.json             shapes, counts, and the exact settings

The paper uses 16,000 training documents and 1,000 held-out ones. Documents are taken
in file order from the first shard of the ``sample/10BT`` subset; ``--skip`` starts
further in, so a held-out set is ``--skip 16000 --docs 1000``.

    python scripts/cache_updates.py --docs 16000 --out runs/cache/ouro-1.4b/train
    python scripts/cache_updates.py --skip 16000 --docs 1000 --keep 1.0 --out runs/cache/ouro-1.4b/heldout
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cache_updates_docs import stream_docs  # noqa: E402

from looped_interp.hooks import LoopTap  # noqa: E402
from looped_interp.models import load_ouro  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-1.4B")
    ap.add_argument("--loops", type=int, default=None)
    ap.add_argument("--docs", type=int, default=16000)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--drop-first", type=int, default=4)
    ap.add_argument("--keep", type=float, default=0.5, help="share of the remaining positions kept")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    handle = load_ouro(args.model, n_loops=args.loops)
    tok, T = handle.tokenizer, handle.n_loops
    d = handle.unembed.in_features
    os.makedirs(args.out, exist_ok=True)

    cap = int(args.docs * (args.max_tokens - args.drop_first) * args.keep * 1.02) + 4096
    ups = [np.lib.format.open_memmap(os.path.join(args.out, f"updates_loop{k}.f16.npy"), mode="w+",
                                     dtype=np.float16, shape=(cap, d)) for k in range(T)]
    toks = np.lib.format.open_memmap(os.path.join(args.out, "tokens.i32.npy"), mode="w+", dtype=np.int32, shape=(cap,))
    docs = np.lib.format.open_memmap(os.path.join(args.out, "doc.i32.npy"), mode="w+", dtype=np.int32, shape=(cap,))
    g = torch.Generator().manual_seed(args.seed)

    n, n_docs, n_tok_seen, t0, batch = 0, 0, 0, time.time(), []

    def flush():
        nonlocal n, n_tok_seen
        lens = [len(x) for _, x in batch]
        S = max(lens)
        # right padding is safe: with causal attention a pad cannot affect earlier positions
        ids = torch.full((len(batch), S), tok.eos_token_id, dtype=torch.long)
        for i, (_, x) in enumerate(batch):
            ids[i, : len(x)] = torch.tensor(x)
        _, tap = LoopTap.run(handle, ids.to(handle.device))
        upd = tap.stacked_updates().float()                              # [T, B, S, d]
        pos = torch.arange(S)[None, :]
        valid = (pos >= args.drop_first) & (pos < torch.tensor(lens)[:, None])
        keep = valid & (torch.rand(valid.shape, generator=g) < args.keep)
        bi, si = keep.nonzero(as_tuple=True)
        m = len(bi)
        sel = upd[:, bi.to(upd.device), si.to(upd.device)].to(torch.float16).cpu().numpy()   # [T, m, d]
        for k in range(T):
            ups[k][n : n + m] = sel[k]
        toks[n : n + m] = ids[bi, si].numpy()
        docs[n : n + m] = np.array([batch[b][0] for b in bi.tolist()], dtype=np.int32)
        n += m
        n_tok_seen += sum(lens)
        batch.clear()

    for text in stream_docs(args.skip, args.docs):
        x = tok(text, truncation=True, max_length=args.max_tokens).input_ids
        if len(x) <= args.drop_first + 8:
            continue
        batch.append((args.skip + n_docs, x))
        n_docs += 1
        if len(batch) == args.batch:
            flush()
            if (n_docs // args.batch) % 25 == 0:
                el = time.time() - t0
                print(f"{n_docs}/{args.docs} docs  {n} vectors kept  {n_tok_seen / el:.0f} tokens/s  {el:.0f}s", flush=True)
    if batch:
        flush()

    for a in ups + [toks, docs]:
        a.flush()
    meta = {"model": args.model, "n_loops": T, "d_model": d, "n_vectors": n, "n_docs": n_docs,
            "n_tokens_seen": n_tok_seen, "capacity": cap, "dataset": "HuggingFaceFW/fineweb-edu sample/10BT/000_00000.parquet (file order)",
            "skip": args.skip, "max_tokens": args.max_tokens, "drop_first": args.drop_first, "keep": args.keep,
            "seed": args.seed, "dtype": "float16", "seconds": round(time.time() - t0)}
    with open(os.path.join(args.out, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
