"""Can Inkling 2 Mini run on this Mac, and can we read its loop states?

Loads the official checkpoint with mlx-vlm (expert weights stay in their native
NVFP4 / MXFP8 form), then reports

* load time and memory after load
* a full-sequence forward pass with the state captured at every pass boundary
* peak memory and tokens per second at a few sequence lengths
* a short greedy generation as a sanity check

Run inside ``.venv-inkling``:

    python scripts/inkling_mlx_probe.py [--model thinkingmachines/Inkling-2-Mini]

Nothing here is a finding about the model. It is a feasibility measurement.
"""

from __future__ import annotations

import argparse
import json
import resource
import time

import mlx.core as mx

GB = 1024**3


def mem() -> dict:
    return {
        "active_gb": round(mx.get_active_memory() / GB, 2),
        "peak_gb": round(mx.get_peak_memory() / GB, 2),
        "cache_gb": round(mx.get_cache_memory() / GB, 2),
        # ru_maxrss is in bytes on macOS
        "process_max_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / GB, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--lengths", default="64,512,2048")
    ap.add_argument("--batch", type=int, default=4)
    args = ap.parse_args()

    from mlx_vlm import load

    out = {"model": args.model, "mlx": mx.__version__ if hasattr(mx, "__version__") else None}
    t0 = time.time()
    model, processor = load(args.model)
    out["load_seconds"] = round(time.time() - t0, 1)
    out["after_load"] = mem()
    print(json.dumps(out, indent=2), flush=True)

    tok = getattr(processor, "tokenizer", processor)
    lm = model.language_model
    cfg = lm.config
    loop = cfg.loop_config
    visits = cfg.layer_indices
    core = loop.core_end - loop.core_start
    # capture_layer_ids[v] is the state ENTERING layer visit v; len(visits) is the final normed state.
    # Every pass restarts from the prelude output, so the state entering passes 2 and 3 is that
    # reset state, NOT the previous pass's end. Only the last pass's end is visible this way
    # (it enters the coda). For the other pass ends use looped_interp.inkling_mlx.traced_forward.
    pass_starts = [loop.core_start + p * core for p in range(loop.num_passes)]
    coda_start = loop.core_start + loop.num_passes * core
    capture = sorted(set(pass_starts + [coda_start, len(visits)]))
    out["layout"] = {
        "n_layers": cfg.num_hidden_layers,
        "layer_visits": len(visits),
        "core": [loop.core_start, loop.core_end],
        "num_passes": loop.num_passes,
        "gate_rank": loop.gate_rank,
        "hidden_size": cfg.hidden_size,
        "capture_visits": capture,
    }

    text = (
        "The mitochondrion is an organelle found in the cells of most eukaryotes. It generates most of "
        "the cell's supply of adenosine triphosphate, which is used as a source of chemical energy. "
    )
    base_ids = tok.encode(text * 80)

    # --- captures on a short input -------------------------------------------------
    ids = mx.array([base_ids[:64]])
    mx.reset_peak_memory()
    t = time.time()
    res = model(ids, capture_layer_ids=capture)
    mx.eval(res.logits, *res.hidden_states)
    states = dict(zip(capture, res.hidden_states))
    out["capture_check"] = {
        "seconds_first_call": round(time.time() - t, 2),
        "logits_shape": list(res.logits.shape),
        "state_shape": list(states[capture[0]].shape),
        "state_dtype": str(states[capture[0]].dtype),
        "state_norm_by_visit": {
            str(v): round(float(mx.sqrt((s.astype(mx.float32) ** 2).sum(-1)).mean()), 3) for v, s in states.items()
        },
        # the reset: pass 2 and 3 should start from the same state as pass 1 (the prelude output)
        "pass_start_states_identical": [
            bool(mx.array_equal(states[pass_starts[0]], states[s])) for s in pass_starts
        ],
        "top_next_token": tok.decode([int(res.logits[0, -1].argmax())]),
        "mem": mem(),
    }
    print(json.dumps(out["capture_check"], indent=2), flush=True)

    # --- throughput and peak memory ------------------------------------------------
    out["throughput"] = []
    for n in [int(x) for x in args.lengths.split(",")]:
        for b in sorted({1, args.batch}):
            ids = mx.array([base_ids[:n]] * b)
            try:
                mx.reset_peak_memory()
                times = []
                for _ in range(2):
                    t = time.time()
                    res = model(ids, capture_layer_ids=capture)
                    mx.eval(res.logits, *res.hidden_states)
                    times.append(time.time() - t)
                row = {
                    "batch": b,
                    "seq": n,
                    "seconds": round(min(times), 2),
                    "tokens_per_second": round(b * n / min(times)),
                    **mem(),
                }
            except Exception as e:  # report and keep going: a failure here is itself an answer
                row = {"batch": b, "seq": n, "error": repr(e)[:300]}
            out["throughput"].append(row)
            print(json.dumps(row), flush=True)
            del res
            mx.clear_cache()

    # --- generation sanity check ---------------------------------------------------
    try:
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template

        prompt = apply_chat_template(processor, model.config, "What is the capital of France? Answer in one word.")
        t = time.time()
        gen = generate(model, processor, prompt, max_tokens=64, temperature=0.0, verbose=False)
        out["generation"] = {
            "seconds": round(time.time() - t, 2),
            "text": getattr(gen, "text", str(gen))[:400],
            "generation_tps": getattr(gen, "generation_tps", None),
            "prompt_tps": getattr(gen, "prompt_tps", None),
            "peak_memory_reported_gb": getattr(gen, "peak_memory", None),
        }
    except Exception as e:
        out["generation"] = {"error": repr(e)[:500]}
    out["final"] = mem()
    print(json.dumps({"generation": out["generation"], "final": out["final"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
