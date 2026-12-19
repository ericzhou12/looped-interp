"""Cache Inkling 2 Mini's message bank to disk, for SAEs on the between-pass interface.

The bank is everything a pass hands to the next one: per token, the RMS-normed state
halfway through the pass and at its end (see looped_interp/inkling_mlx.py). This writes
both slots of every bank, so an SAE can be trained on what pass 2 reads (bank 1), on
what pass 3 reads (bank 2), or on both together.

Text and position selection follow the Ouro cache (scripts/cache_updates.py), so the two
models see the same kind of data: the first 512 tokens of each document, the first four
positions dropped, a random half of the rest kept.

    bank{b}_{slot}.f16.npy   float16 [n_kept, 2304]   b in 1..num_passes-1, slot in mid / end
    tokens.i32.npy, doc.i32.npy, meta.json

About 430 tokens/s on an M5 Pro, so 16,000 documents take roughly five hours and
150 GB at both slots. Start with ``--docs 1200`` (about 20 minutes, 11 GB).

    python scripts/inkling_cache_bank.py --data wikitext --docs 1200 --out runs/cache/inkling-2-mini/pilot
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import mlx.core as mx
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from looped_interp.inkling_mlx import load, traced_forward  # noqa: E402


def docs(data: str, skip: int, n: int):
    if data == "fineweb":
        from cache_updates_docs import stream_docs      # same documents, same order, as the Ouro cache

        yield from stream_docs(skip, n)
    else:  # wikitext-103 train, already in the local Hugging Face cache
        import glob

        import pyarrow.parquet as pq

        files = sorted(glob.glob(os.path.expanduser(
            "~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-*.parquet")))
        seen, buf = 0, []
        for f in files:
            for row in pq.read_table(f).column("text").to_pylist():
                t = row.strip()
                if t.startswith("= ") and not t.startswith("= ="):      # a new article
                    if len(" ".join(buf)) >= 1500:
                        if seen >= skip:
                            yield "\n".join(buf)
                        seen += 1
                        if seen >= skip + n:
                            return
                    buf = []
                elif t:
                    buf.append(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--data", choices=["wikitext", "fineweb"], default="wikitext")
    ap.add_argument("--docs", type=int, default=1200)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--drop-first", type=int, default=4)
    ap.add_argument("--keep", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model, tok = load(args.model)
    mx.set_cache_limit(2 * 1024**3)
    loop = model.language_model.model.loop
    d = model.language_model.config.hidden_size
    n_banks = loop.num_passes - 1
    os.makedirs(args.out, exist_ok=True)
    cap = int(args.docs * (args.max_tokens - args.drop_first) * args.keep * 1.05) + 4096
    mm = lambda name, dtype, shape: np.lib.format.open_memmap(os.path.join(args.out, name), mode="w+", dtype=dtype, shape=shape)
    banks = {(b, s): mm(f"bank{b + 1}_{s}.f16.npy", np.float16, (cap, d)) for b in range(n_banks) for s in ("mid", "end")}
    toks, docid = mm("tokens.i32.npy", np.int32, (cap,)), mm("doc.i32.npy", np.int32, (cap,))
    rng = np.random.default_rng(args.seed)

    n, n_docs, n_seen, t0 = 0, 0, 0, time.time()
    for text in docs(args.data, args.skip, args.docs):
        ids = tok.encode(text)[: args.max_tokens]
        if len(ids) <= args.drop_first + 8:
            continue
        tr = traced_forward(model, mx.array([ids]))
        keep = np.nonzero((np.arange(len(ids)) >= args.drop_first) & (rng.random(len(ids)) < args.keep))[0]
        sel = mx.array(keep)
        arrs = [tr.banks[b][0][sel].astype(mx.float16) for b in range(n_banks)]       # [m, 2, d]
        mx.eval(arrs)
        m = len(keep)
        for b in range(n_banks):
            a = np.array(arrs[b])
            banks[(b, "mid")][n : n + m] = a[:, 0]
            banks[(b, "end")][n : n + m] = a[:, 1]
        toks[n : n + m] = np.array(ids)[keep]
        docid[n : n + m] = args.skip + n_docs
        n, n_docs, n_seen = n + m, n_docs + 1, n_seen + len(ids)
        del tr, arrs
        mx.clear_cache()
        if n_docs % 100 == 0:
            el = time.time() - t0
            print(f"{n_docs}/{args.docs} docs  {n} vectors  {n_seen / el:.0f} tokens/s  {el:.0f}s", flush=True)

    for a in [*banks.values(), toks, docid]:
        a.flush()
    meta = {"model": args.model, "data": args.data, "n_vectors": n, "n_docs": n_docs, "n_tokens_seen": n_seen,
            "d_model": d, "n_banks": n_banks, "slots": ["mid", "end"], "capacity": cap, "skip": args.skip,
            "max_tokens": args.max_tokens, "drop_first": args.drop_first, "keep": args.keep, "seed": args.seed,
            "dtype": "float16", "seconds": round(time.time() - t0)}
    with open(os.path.join(args.out, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
