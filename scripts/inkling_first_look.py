"""First measurements of Inkling 2 Mini's between-pass message channel (MLX, Apple silicon).

    python scripts/inkling_first_look.py --n 40 --tokens 256 --out runs/inkling_first_look.json

What it measures, on WikiText-103 test paragraphs:

1. ``verify``: the traced forward equals the model's own; messages off equals one pass.
2. Whether gradients flow through the MLX model (needed for attribution methods).
3. Next-token loss if the model stopped after pass 1, 2 or 3 (exact truncations).
4. The same loss under edits to the message bank a pass reads:
   - ``shift``: every token reads its left neighbour's bank (right message type, wrong token)
   - ``mid_only`` / ``end_only``: both bank slots hold the mid-pass or the end-of-pass state
5. How similar the pass-end states are, and where the message queries put their weight.

The model is a chat model and WikiText is plain prose, so absolute losses are high.
Compare conditions with each other, not with a language-modelling benchmark.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time

import mlx.core as mx
import mlx.nn as nn

from looped_interp.inkling_mlx import load, traced_forward, verify


def wikitext_paragraphs(n: int, min_chars: int = 600) -> list[str]:
    import pyarrow.parquet as pq

    files = glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/test-*.parquet"
    ))
    rows = pq.read_table(files[0]).column("text").to_pylist()
    paras = [r.strip() for r in rows if len(r.strip()) >= min_chars and not r.strip().startswith("=")]
    step = max(1, len(paras) // n)          # spread over the split instead of taking one article
    return paras[::step][:n]


def gsm8k_chat(tok, n: int, max_tokens: int, seed: int = 0) -> list[tuple[list[int], int]]:
    """GSM8K test questions with their reference solutions, in the model's chat format.

    Returns ``(token ids, index of the first answer token)`` per problem, so the loss can
    be taken on the assistant's turn only. This is text in the format the model was
    trained on, unlike raw WikiText.
    """
    import random

    import pyarrow.parquet as pq

    files = glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/datasets--openai--gsm8k/snapshots/*/main/test-*.parquet"
    ))
    rows = pq.read_table(files[0]).to_pylist()
    random.Random(seed).shuffle(rows)
    out = []
    for r in rows:
        user = [{"role": "user", "content": r["question"]}]
        ids = lambda x: list(x["input_ids"] if hasattr(x, "keys") else x)
        prompt = ids(tok.apply_chat_template(user, tokenize=True, add_generation_prompt=True))
        full = ids(tok.apply_chat_template(user + [{"role": "assistant", "content": r["answer"]}], tokenize=True))
        # the answer starts where the two tokenisations stop agreeing
        start = next((i for i, (a, b) in enumerate(zip(prompt, full)) if a != b), len(prompt))
        full = full[:max_tokens]
        if len(full) - start >= 32:
            out.append((full, start))
        if len(out) == n:
            break
    return out


def gsm8k_generated(n: int, max_tokens: int, path: str = "runs/inkling_generations.json") -> list[tuple[list[int], int]]:
    """The model's own greedy answers to GSM8K questions, written by ``scripts/inkling_generate.py``."""
    import json

    with open(path) as fh:
        items = json.load(fh)["items"]
    out = [(it["ids"][:max_tokens], it["start"]) for it in items]
    return [(ids, start) for ids, start in out if len(ids) - start >= 32][:n]


def load_passages(tok, data: str, n: int, max_tokens: int) -> list[tuple[list[int], int]]:
    """``(token ids, first position whose next-token loss counts)`` for ``wikitext``, ``gsm8k_chat``
    or ``gsm8k_generated``."""
    if data == "gsm8k_chat":
        return gsm8k_chat(tok, n, max_tokens)
    if data == "gsm8k_generated":
        return gsm8k_generated(n, max_tokens)
    enc = [tok.encode(p)[:max_tokens] for p in wikitext_paragraphs(n)]
    return [(e, 4) for e in enc if len(e) >= 64]


def ce(logits, ids, skip: int = 4):
    """Mean next-token cross-entropy, ignoring the first ``skip`` positions."""
    lg = logits[:, skip:-1].astype(mx.float32)
    return nn.losses.cross_entropy(lg, ids[:, skip + 1 :], reduction="mean")


def cos(a, b):
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    return ((a * b).sum(-1) / (mx.sqrt((a * a).sum(-1)) * mx.sqrt((b * b).sum(-1)) + 1e-8)).mean()


def shift(_, bank):                       # token s reads token s-1's bank
    return mx.concatenate([bank[:, :1], bank[:, :-1]], axis=1)


def mid_only(_, bank):
    return mx.stack([bank[..., 0, :], bank[..., 0, :]], axis=-2)


def end_only(_, bank):
    return mx.stack([bank[..., 1, :], bank[..., 1, :]], axis=-2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    model, tok = load(args.model)
    # Keep MLX's buffer cache small: this machine has 48 GB and the weights take 18.
    mx.set_cache_limit(2 * 1024**3)
    paras = wikitext_paragraphs(args.n)
    enc = [tok.encode(p)[: args.tokens] for p in paras]
    enc = [e for e in enc if len(e) >= 64]
    out = {"model": args.model, "data": "wikitext-103-raw-v1 test paragraphs", "n_passages": len(enc),
           "max_tokens": args.tokens, "n_tokens": sum(len(e) for e in enc),
           "first_tokens": [tok.decode([t]) for t in enc[0][:6]]}

    ids0 = mx.array([enc[0][:96]])
    out["verify"] = verify(model, ids0, atol=1e-3)
    print(json.dumps(out, indent=2), flush=True)

    # --- gradients -------------------------------------------------------------------
    try:
        emb = model.language_model.model.embed(ids0[:, :24])

        def f(e):
            return traced_forward(model, ids0[:, :24], inputs_embeds=e).logits[0, -1].max()

        g = mx.grad(f)(emb)
        mx.eval(g)
        out["gradients"] = {"ok": True, "grad_norm": float(mx.sqrt((g.astype(mx.float32) ** 2).sum()))}
    except Exception as e:  # a failure here is the answer to the question
        out["gradients"] = {"ok": False, "error": repr(e)[:400]}
    print(json.dumps({"gradients": out["gradients"]}), flush=True)

    # --- message channel -------------------------------------------------------------
    names = ["exit_pass1", "exit_pass2", "exit_pass3(model)", "bank_shift", "bank_mid_only", "bank_end_only"]
    loss = {k: [] for k in names}
    agree = {"pass1_top1_equals_final": [], "pass2_top1_equals_final": [], "decided_at_pass1": []}
    kl = {"pass1": [], "pass2": []}
    geom = {"cos_end1_end2": [], "cos_end2_end3": [], "cos_end1_end3": [], "cos_prelude_end3": [],
            "norm_prelude": [], "norm_end": [[], [], []]}
    wts = []          # [reading pass, core layer, message type, bank slot]
    weight = []
    t0 = time.time()
    for i, e in enumerate(enc):
        ids = mx.array([e])
        # Evaluate one forward pass at a time and keep only scalars. Building several
        # passes into one lazy graph holds all their activations at once (it pushed this
        # machine 27 GB into swap on 2026-12-19).
        tr = traced_forward(model, ids, exits=True, record_weights=True)
        vals = [ce(l, ids) for l in tr.exit_logits]
        top = [l[0, 4:].argmax(-1) for l in tr.exit_logits]
        a1, a2 = (top[0] == top[2]), (top[1] == top[2])
        lp = [nn.log_softmax(l[0, 4:].astype(mx.float32), axis=-1) for l in tr.exit_logits]
        kls = [(mx.exp(lp[2]) * (lp[2] - lp[p])).sum(-1).mean() for p in (0, 1)]
        g = [cos(tr.pass_end[0], tr.pass_end[1]), cos(tr.pass_end[1], tr.pass_end[2]),
             cos(tr.pass_end[0], tr.pass_end[2]), cos(tr.prelude, tr.pass_end[2])]
        norms = [mx.sqrt((x.astype(mx.float32) ** 2).sum(-1)).mean() for x in [tr.prelude, *tr.pass_end]]
        w = mx.stack(tr.message_weights).mean((2, 3))          # [reading pass, core layer, 4, 2]
        mx.eval(vals, a1, a2, kls, g, norms, w)
        del tr, top, lp
        for fn in (shift, mid_only, end_only):
            v = ce(traced_forward(model, ids, bank_fn=fn).logits, ids)
            mx.eval(v)
            vals.append(v)
        for k, v in zip(names, vals):
            loss[k].append(float(v))
        agree["pass1_top1_equals_final"].append(float(a1.astype(mx.float32).mean()))
        agree["pass2_top1_equals_final"].append(float(a2.astype(mx.float32).mean()))
        agree["decided_at_pass1"].append(float((a1 & a2).astype(mx.float32).mean()))
        kl["pass1"].append(float(kls[0])); kl["pass2"].append(float(kls[1]))
        for k, v in zip(list(geom)[:4], g):
            geom[k].append(float(v))
        geom["norm_prelude"].append(float(norms[0]))
        for p in range(3):
            geom["norm_end"][p].append(float(norms[p + 1]))
        wts.append(w); weight.append(len(e))
        mx.clear_cache()
        if (i + 1) % 10 == 0 or i == 0:
            print(f"{i + 1}/{len(enc)}  {time.time() - t0:.0f}s  peak {mx.get_peak_memory() / 1024**3:.1f} GB  "
                  + "  ".join(f"{k}={sum(v) / len(v):.3f}" for k, v in loss.items()), flush=True)

    mean = lambda xs: round(sum(xs) / len(xs), 4)
    W = mx.stack(wts).mean(0)                                 # [2, 12, 4, 2]
    out["next_token_loss"] = {k: mean(v) for k, v in loss.items()}
    out["readout_vs_final"] = {**{k: mean(v) for k, v in agree.items()},
                               "kl_final_vs_pass1": mean(kl["pass1"]), "kl_final_vs_pass2": mean(kl["pass2"])}
    out["geometry"] = {**{k: mean(v) for k, v in list(geom.items())[:4]},
                       "norm_prelude": mean(geom["norm_prelude"]),
                       "norm_pass_end": [mean(v) for v in geom["norm_end"]]}
    # share of each message's weight on the END-of-pass bank slot (the other slot is mid-pass)
    out["message_weight_on_end_slot"] = {
        f"read_by_pass{p + 2}": {
            name: [round(float(W[p, l, m, 1]), 3) for l in range(W.shape[1])]
            for m, name in enumerate(["attn_query", "attn_key", "attn_value", "mlp"])
        }
        for p in range(W.shape[0])
    }
    out["seconds"] = round(time.time() - t0)
    print(json.dumps({k: out[k] for k in ("next_token_loss", "readout_vs_final", "geometry",
                                          "message_weight_on_end_slot", "seconds")}, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
