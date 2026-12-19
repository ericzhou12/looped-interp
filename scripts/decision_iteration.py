"""When is each token decided? Reproduces Lens 2 of Olszowiec et al. (arXiv 2610.18127) on Ouro.

Their protocol, from Section 3.1, 4.2 and Appendix A/B of the paper:

* Ouro is run with T = 6 loops (its training depth is 4).
* The model generates an answer greedily. All per-loop quantities are then read in
  ONE full-sequence pass over prompt + answer.
* Position s predicts token s + 1. With prompt length P, positions s < P - 1 are
  "prompt" positions (the next token is given) and s >= P - 1 are "answer"
  positions (the next token is the one the model wrote).
* The decision iteration of a position is the first loop from which its top-1
  token equals the top-1 token of the last loop.

Published for Ouro-1.4B at T = 6 (their Table 4): answer tokens decided at loop 1:
GSM8K 85%, arithmetic 82%, MATH 82%, harmful/benign 70%; prompt tokens decided at
loop 1 (mean over sets): 66%.

Not specified in the paper, so chosen here and reported in the output: the prompt
format (``--format chat`` uses the tokenizer's chat template, ``raw`` the bare
question), the answer length (``--max-new-tokens``), and the random draw of GSM8K
problems and arithmetic operands (``--seed``).

    python scripts/decision_iteration.py --set gsm8k --n 300 --loops 6 --out runs/decision_gsm8k.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import time

import torch

from looped_interp.hooks import LoopTap
from looped_interp.lens import decision_iteration, loop_logits
from looped_interp.models import load_ouro, ouro_greedy


def gsm8k_prompts(n: int, seed: int) -> list[str]:
    import pyarrow.parquet as pq

    pattern = os.path.expanduser(
        "~/.cache/huggingface/hub/datasets--openai--gsm8k/snapshots/*/main/test-*.parquet"
    )
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError("GSM8K test split not in the Hugging Face cache; download openai/gsm8k first")
    rows = pq.read_table(files[0]).to_pylist()
    random.Random(seed).shuffle(rows)
    return [r["question"] for r in rows[:n]]


def arithmetic_prompts(n: int, seed: int) -> list[str]:
    """'What is a o b?' with 1-, 2- and 3-digit operands in the paper's 120:120:60 proportion."""
    rng = random.Random(seed)
    counts = {1: round(n * 0.4), 2: round(n * 0.4)}
    counts[3] = n - counts[1] - counts[2]
    out = []
    for digits, k in counts.items():
        lo, hi = (0 if digits == 1 else 10 ** (digits - 1)), 10**digits - 1
        for _ in range(k):
            a, b, op = rng.randint(lo, hi), rng.randint(lo, hi), rng.choice(["+", "-", "*"])
            out.append(f"What is {a} {op} {b}?")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-1.4B")
    ap.add_argument("--set", choices=["gsm8k", "arithmetic"], default="gsm8k")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--loops", type=int, default=6)
    ap.add_argument("--format", choices=["chat", "raw"], default="chat")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    handle = load_ouro(args.model, n_loops=args.loops)
    tok = handle.tokenizer
    prompts = gsm8k_prompts(args.n, args.seed) if args.set == "gsm8k" else arithmetic_prompts(args.n, args.seed)
    stop_ids = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}

    T = handle.n_loops
    dec = {"prompt": [], "answer": []}
    flips = {"prompt": [], "answer": []}
    n_answer_tokens, examples, t0 = [], [], time.time()
    for i, q in enumerate(prompts):
        if args.format == "chat":
            text = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
        else:
            text = q
        ids = tok(text, return_tensors="pt").input_ids.to(handle.device)
        P = ids.shape[1]
        full = ouro_greedy(handle, ids, args.max_new_tokens, stop_ids)
        # one pass over prompt + answer; the last position has no target, drop it
        logits, tap = LoopTap.run(handle, full[:, :-1])
        top = loop_logits(handle, tap.stacked_ends()).argmax(-1)          # [T, 1, S]
        # the final loop's top-1 at an answer position must be the token the model wrote
        assert torch.equal(top[-1, 0, P - 1 :], full[0, P:]), "analysis pass disagrees with generation"
        agree = top == top[-1]
        settled = torch.flip(torch.cumprod(torch.flip(agree, [0]).int(), 0), [0]).bool()
        d = settled.int().argmax(0)[0].cpu()                              # [S], 0-based
        f = (top[1:] != top[:-1]).sum(0)[0].cpu()
        dec["prompt"].append(d[: P - 1]); dec["answer"].append(d[P - 1 :])
        flips["prompt"].append(f[: P - 1]); flips["answer"].append(f[P - 1 :])
        n_answer_tokens.append(full.shape[1] - P)
        if i < 3:
            examples.append({"prompt": q[:200], "answer": tok.decode(full[0, P:])[:300]})
        if (i + 1) % 25 == 0:
            a = torch.cat(dec["answer"])
            print(f"{i + 1}/{len(prompts)}  answer tokens decided at loop 1: {(a == 0).float().mean():.3f}"
                  f"  ({time.time() - t0:.0f}s)", flush=True)

    def summary(kind):
        d = torch.cat(dec[kind]); fl = torch.cat(flips[kind]).float()
        cum = [(d <= t).float().mean().item() for t in range(T)]
        return {
            "n_tokens": int(d.numel()),
            "share_decided_at_loop": [round((d == t).float().mean().item(), 4) for t in range(T)],
            "share_decided_by_loop": [round(c, 4) for c in cum],
            "loop_by_which_90pct_decided_1based": next(t + 1 for t, c in enumerate(cum) if c >= 0.9),
            "mean_decision_loop_1based": round(d.float().mean().item() + 1, 3),
            "top1_flips_per_token": round(fl.mean().item(), 3),
        }

    out = {
        "model": args.model, "set": args.set, "n_prompts": len(prompts), "n_loops": T,
        "format": args.format, "max_new_tokens": args.max_new_tokens, "seed": args.seed,
        "mean_answer_tokens": round(sum(n_answer_tokens) / len(n_answer_tokens), 1),
        "share_answers_hitting_length_limit": round(sum(n >= args.max_new_tokens for n in n_answer_tokens) / len(n_answer_tokens), 3),
        "answer": summary("answer"), "prompt": summary("prompt"),
        "examples": examples, "seconds": round(time.time() - t0),
    }
    print(json.dumps(out, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
