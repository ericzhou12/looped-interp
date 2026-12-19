"""Greedy answers from Inkling 2 Mini to GSM8K test questions, saved with their exact token ids.

The mode-switch experiments so far ran on text the model was handed (WikiText, GSM8K
reference solutions). The text a deployed model processes is its own output, so this
script writes that once and the other scripts read it back with ``--data gsm8k_generated``
(``inkling_first_look.load_passages``). Questions are drawn in the same order as
``gsm8k_chat``.

Self-check on the first question: generating from the prompt string (mlx-vlm's own
template path) and from the token ids this script builds must give the same tokens.

    python scripts/inkling_generate.py --n 90 --max-new-tokens 160 --out runs/inkling_generations.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import time

import mlx.core as mx


def gsm8k_questions(n: int, seed: int = 0) -> list[str]:
    import pyarrow.parquet as pq

    files = glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/datasets--openai--gsm8k/snapshots/*/main/test-*.parquet"
    ))
    rows = pq.read_table(files[0]).to_pylist()
    random.Random(seed).shuffle(rows)          # same order as inkling_first_look.gsm8k_chat
    return [r["question"] for r in rows[:n]]


def greedy(model, processor, max_new_tokens, *, prompt="", input_ids=None):
    from mlx_vlm import stream_generate

    kw = {} if input_ids is None else {"input_ids": mx.array([input_ids])}
    last = None
    for last in stream_generate(model, processor, prompt, max_tokens=max_new_tokens, temperature=0.0, **kw):
        pass
    return list(last.token_ids or []), last.finish_reason, last.prompt_tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--n", type=int, default=90)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/inkling_generations.json")
    args = ap.parse_args()

    from mlx_vlm import load
    from mlx_vlm.prompt_utils import apply_chat_template

    model, processor = load(args.model)
    tok = getattr(processor, "tokenizer", processor)
    mx.set_cache_limit(2 * 1024**3)
    as_ids = lambda x: list(x["input_ids"] if hasattr(x, "keys") else x)

    items, t0, n_new, check = [], time.time(), 0, None
    for i, q in enumerate(gsm8k_questions(args.n, args.seed)):
        prompt_ids = as_ids(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=True,
                                                    add_generation_prompt=True))
        new, why, n_prompt = greedy(model, processor, args.max_new_tokens, input_ids=prompt_ids)
        if i == 0:
            ref, _, ref_prompt = greedy(model, processor, args.max_new_tokens,
                                        prompt=apply_chat_template(processor, model.config, q))
            check = {"same_generated_tokens_as_prompt_string_path": ref == new,
                     "prompt_tokens[ids path, string path]": [n_prompt, ref_prompt]}
            print(json.dumps(check), flush=True)
            print("first answer:", repr(tok.decode(new)[:400]), flush=True)
        items.append({"question": q, "ids": prompt_ids + new, "start": len(prompt_ids),
                      "finish_reason": why, "text": tok.decode(new)})
        n_new += len(new)
        mx.clear_cache()
        if (i + 1) % 10 == 0:
            el = time.time() - t0
            print(f"{i + 1}/{args.n}  {el:.0f}s  {n_new / el:.1f} new tokens/s", flush=True)

    out = {
        "model": args.model, "data": "GSM8K test questions (shuffle seed %d), chat format, greedy" % args.seed,
        "max_new_tokens": args.max_new_tokens, "n": len(items), "n_generated_tokens": n_new,
        "n_stopped_by_length": sum(it["finish_reason"] == "length" for it in items),
        "self_check": check, "seconds": round(time.time() - t0), "items": items,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "items"}, indent=2))


if __name__ == "__main__":
    main()
