# Handoff to Claude Code on the Mac

Written 2026-12-19 by a cloud Claude session that could not run real models: no GPU, and Hugging Face was blocked. You are on the owner's Mac with a terminal, the GPU and network access, so you can do what that session could not. Everything marked "unrun" below is yours to verify first.

## Goal

Test interpretability methods at the boundary between loops of looped transformers. First reproduce the known results on Ouro, then go where nobody has: the mechanism behind "loop repair", and Inkling 2 Mini.

## Machine

MacBook Pro, M5 Pro, 48 GB unified memory (as stated by the owner; confirm with `sysctl hw.memsize`). Use PyTorch on MPS with `PYTORCH_ENABLE_MPS_FALLBACK=1`. The repo lives in `~/Desktop/ai/looped-interp`. If Desktop syncs to iCloud, keep virtual environments and caches out of it or exclude them.

## State of the code

| Module | What it does | Verified? |
| --- | --- | --- |
| `hooks.py` | `LoopTap`: captures the state at each loop start and end by counting calls to the first and last looped layer; can edit loop ends | Yes, on the toy model |
| `lens.py` | Per-loop logits through the model's own norm and head, decision iteration, KL to final, step sizes | Yes, toy |
| `sae.py` | TopK SAE on per-loop updates, per-loop standardiser, shared-versus-per-loop FVU matrix | Yes, toy and synthetic sparse data |
| `causal.py` | Persistence of an edit after one loop; single-loop versus every-loop ablation | Runs on toy. **Definitions are this repo's own**, not checked against the papers |
| `models.py: load_ouro` | Loads Ouro, guesses `model.model.layers` / `.norm` / `lm_head` | **Unrun** |
| `inkling.py` | Loop layout and a reader over `output_hidden_states` | **Unrun**. Only the index arithmetic is tested |

`pytest` passes 8 tests. The toy model is randomly initialised, so none of its numbers mean anything.

## Tasks, in order

### 1. Get Ouro-1.4B loading (expect 30 to 60 minutes)

```bash
python3 -m venv .venv-ouro && source .venv-ouro/bin/activate
pip install -e ".[ouro,dev]" && pytest
PYTORCH_ENABLE_MPS_FALLBACK=1 python -m looped_interp.cli lens --model ouro
```

The model card asks for `transformers<4.56` (4.54.1 pinned in `pyproject.toml`), `trust_remote_code`, and exposes `total_ut_steps` (4) and `early_exit_threshold` in the config.

`load_ouro` ends with `verify_handle`, which checks two assumptions and tells you which failed:

1. The layer list runs exactly `n_loops` times per forward pass. If not, the looped block is a different attribute. Print the model and fix the three attribute paths.
2. `lm_head(norm(last loop end))` equals the model's logits. If not, Ouro does something between loops or before the head that the lens ignores (for example a norm at every loop boundary). Read Ouro's modelling code and make `loop_logits` match it. Do not loosen the tolerance to make the check pass.

Done when: `lens` prints per-loop numbers and `verify_handle` passes untouched.

### 2. Reproduce three published numbers on Ouro-1.4B

| Check | Command | Published value | Source |
| --- | --- | --- | --- |
| Share of answer tokens decided at loop 1 | `cli lens` on a few hundred prompts via `--text-file` | 76 to 89% across Ouro, Parcae, Rec-OLMo | Olszowiec et al., arXiv 2610.18127 |
| SAE FVU, own loop versus other loops | `cli sae --features 32768 --k 64` | 0.262 own, 0.500 cross | Li et al., arXiv 2612.21288 |
| Share of a concept removal left after the next loop | `cli causal` with SAE decoder directions | 23% | Li et al. |

Notes that matter:

- Li et al. train on each loop's **update** (end minus start), standardised per loop, on 16,000 FineWeb-Edu documents. `cli sae` does the update and standardisation but only has six built-in prompts. Add a proper data loader (streaming `HuggingFaceFW/fineweb-edu`, a few million tokens) and cache activations to disk in float16 before training.
- `cli causal` currently ablates the top principal direction and a random one. Swap in SAE decoder directions. Read Li et al. section 4 and make `persistence` match their definition, then note any difference in the log.
- They report loss recovered (0.810 shared, 0.782 per-loop). The repo does not compute loss recovered yet: splice the SAE reconstruction back in with `LoopTap(edit_fn=...)` and compare next-token loss against clean and zero-ablation.

Done when: each number is reproduced within a reasonable margin, or the gap is written up with a suspected cause.

### 3. New work, pick by interest

**a. Transcoder on the looped MLPs.** Li et al. find the repair runs mostly through the next loop's MLPs. Train a transcoder (sparse map from MLP input to MLP output) on the looped layers and find which features write removed information back. Nobody has published this.

**b. Features as a monitor.** Fine-tune Ouro with a LoRA to carry a hidden cue or a loop-count-conditioned behaviour, then test which reader detects it at which loop: raw probe, per-loop lens, SAE features. Report detection as a curve over loops.

**c. Inkling 2 Mini.** See the next section.

**d. Re-read versus carry.** Add Huginn-0125 (`tomg-group-umd/huggin-0125`, confirm the id) and compare. Its plain lens is known to mislead; decode through the coda.

### 4. Inkling 2 Mini (read `src/looped_interp/inkling.py` first)

Facts from the Transformers docs (`inkling2_loop`, docs v5.24.1), not yet checked against the model:

- 24 layers, layers 6 to 17 run 3 times, 48 layer visits per token. `output_hidden_states` returns one entry per visit, so loop-boundary states need no hooks.
- Passes are also linked by a learned message gate (`loop_gate_rank=64`) that mixes the previous pass's residuals into each loop layer's attention and MoE inputs. The loop-boundary residual is **not** the whole interface between passes. Characterising that gate is an open question and a good first result.
- There is a research checkpoint, `thinkingmachines/TML-d24-varloop-research`, that takes `text_config={"loop_num_passes": N}`. That allows loop-count sweeps.

Memory is the obstacle. The checkpoint is quantised and Transformers dequantises on load; at bfloat16 that is roughly 53 GB, over this machine's 48 GB. Options, best first:

1. An MLX build that fits (several exist on Hugging Face, for example the `kiteteam` q4a6 build for 32 GB and up, via `mlx-vlm`). MLX has no forward hooks, so capture states by wrapping the layer call or returning hidden states from the model code. Write this as `inkling_mlx.py`.
2. PyTorch with disk offload. Slow, but fine for a few hundred prompts.
3. A rented GPU.

Measure peak memory on a short prompt before committing to a route. Do not start a 50 GB download without checking free disk.

## Things that will bite

- **Edits get undone.** In Ouro a single-loop ablation mostly disappears by the next loop. Ablate at every loop, recomputing the feature from the updated state, before concluding a feature does not matter.
- **Decodable is not used.** Several papers find signals a probe can read that have no causal role. Pair every readout with an intervention.
- **One lens per loop.** A single lens across the whole depth fails at loop boundaries (Wang and Reid, arXiv 2609.01924).
- **Generation resets the tap.** With a KV cache each new token is its own forward pass. Call `tap.reset()` per token or use full-sequence forwards.
- **Half precision.** Compute norms, cosines and SAE training in float32; MPS float16 will lose small differences.
- **Extra loops.** Running Ouro beyond 4 loops is outside its training range. Results there are extrapolation.

## Background

A survey of the field as of 18 December 2026 is in the Claude doc "Interpretability of looped transformers: survey and research plan". The README has the short version and the open questions. Key papers: Li et al. 2612.21288 (SAEs and loop repair), Wang and Reid 2609.01924 (Jacobian lens), Olszowiec et al. 2610.18127 (label-free lenses), Blayney et al. 2604.11791 (fixed points), Azizi et al. 2610.15218 (refusal across loops). The cloud session read these as automatic summaries, not full text, so check exact numbers and definitions in the papers before relying on them.

## Who else is touching this repo

A cloud session runs up to six toy-model rounds until about 10:20 Alaska time on 2026-12-19, pushing to `main` and writing `docs/LOG.md`. It adds new files for toy training and may add a transcoder module. Pull before you start and before you push; if it has added a transcoder, build on it instead of writing a second one.
