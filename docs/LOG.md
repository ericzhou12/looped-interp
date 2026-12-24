# Build log

Newest entry first. Each overnight check-in adds one entry: what was built, what was measured, what looks most worth doing next.

Real-model runs are in [MAC_LOG.md](MAC_LOG.md), which has its own index. Entries here:

- [2026-12-19, Inkling 2 Mini reader](#2026-12-19-inkling-2-mini-reader)
- [2026-12-19, initial scaffold](#2026-12-19-initial-scaffold)

## Constraints of the build machine

- 2 CPU cores, no GPU.
- Cannot reach Hugging Face, so no real model weights. Everything here is tested on toy models only.
- Not connected to GitHub (sign-in token invalid), so the repo is a local git repository delivered as a zip.

## 2026-12-19, Inkling 2 Mini reader

Built: `inkling.py` with the loop layout (layers 6..17, 3 passes, 48 layer visits), a reader that takes loop-boundary states from `output_hidden_states`, and a first between-loop report (update size per pass, cosine between consecutive passes).

Not run: no weights and no GPU on the build machine.

Two things to settle before trusting any result on this model:

1. Passes are also linked by a learned message gate (`loop_gate_rank=64`) that mixes the previous pass's residuals into each loop layer's attention and MoE inputs. The loop-boundary residual is not the whole between-pass interface.
2. Memory. Transformers dequantises the checkpoint on load; at bfloat16 that is about 53 GB, more than a 48 GB Mac has. Options: an MLX build (needs MLX-side hooks), disk offload (slow), or a rented GPU.

## 2026-12-19, initial scaffold

Built: loop tap, per-loop lens, TopK SAE with shared-vs-per-loop comparison, persistence and ablation metrics, CLI, Ouro loader (unrun), 7 tests.

Sanity check on the untrained toy model: persistence of an edit is about 1.0 at every loop. Expected: a randomly initialised residual network has no reason to repair anything. This is the null result to compare a trained looped model against.

Next:

1. Train a small looped model on a task with known intermediate variables, so the pipeline has something real to find without needing Ouro.
2. Add an MLP transcoder.
3. Add a Huginn-style re-read toy (input re-injected every loop) to compare against the carry loop.
