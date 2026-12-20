# looped-interp

Interpretability experiments on looped (recurrent-depth) language models: read and edit the state at every loop boundary, train sparse dictionaries on what each loop writes, and test whether an edit survives the next loop.

## Status

As of 2026-12-19. Every real-model run is logged in `docs/MAC_LOG.md` with its command, data and numbers.

| Part | State |
| --- | --- |
| Loop tap, per-loop lens, TopK SAE, causal metrics | Tested on a small toy looped model (`pytest`, 10 tests) |
| Ouro loader (`load_ouro`) | Runs on Ouro-1.4B (transformers 4.54.1, MPS, float32). `verify_handle` passes |
| Ouro: published numbers | Decision iteration agrees with the paper on 100 GSM8K problems; loop repair on a sanity check only. The SAE numbers exist at pilot scale only (a quarter of the paper's data, 2,048 to 8,192 features): cross-loop FVU exceeds own-loop FVU as published, but the order of shared and per-loop loss recovered is the reverse of the paper's |
| Inkling 2 Mini on PyTorch (`inkling.py`) | Never run. Does not fit a 48 GB Mac (52.8 GB after the loader dequantises) |
| Inkling 2 Mini on MLX (`inkling_mlx.py`) | Runs on a 48 GB Mac in 18 to 29 GB. Traced forward pass verified exact against the model. Forward-only: no gradients |
| Inkling 2 Mini: first results | The loop passes a message bank, not a residual; a constant vector in that bank acts as a "final pass" signal, and the vector measured on one kind of text works on others (prose, GSM8K solutions, the model's own answers). Small samples; scored on given text, not by generating |

The toy model is randomly initialised, so its numbers mean nothing. It exists to prove the plumbing.

## Quick start

```bash
# Ouro (PyTorch). Python 3.12; transformers is pinned to 4.54.1, as the Ouro card asks.
uv venv --python 3.12 .venv-ouro && source .venv-ouro/bin/activate
uv pip install -e ".[ouro,dev]" pyarrow datasets
pytest                                   # toy model, under a minute
python -m looped_interp.cli lens   --model ouro
python -m looped_interp.cli causal --model ouro
python scripts/decision_iteration.py --set gsm8k --n 200 --loops 6

# Inkling 2 Mini (MLX, Apple silicon, about 20 GB download). Separate environment.
uv venv --python 3.12 .venv-inkling && source .venv-inkling/bin/activate
uv pip install torch mlx mlx-vlm pyarrow && uv pip install -e . --no-deps
python scripts/inkling_mlx_probe.py      # memory, speed, state capture
python scripts/inkling_first_look.py --n 60 --out runs/inkling_first_look.json
python scripts/inkling_pass_counter.py --out runs/inkling_pass_counter.json
```

Run one GPU job at a time on a 48 GB machine. Set `PYTORCH_ENABLE_MPS_FALLBACK=1` for the PyTorch commands.

## Would an SAE or a lens between each loop work?

Partly, and the basic version was published on 14 December 2026.

**SAEs.** [Li et al., "Looped Transformers Share One Feature Space and Repair Removed Features"](https://arxiv.org/abs/2612.21288) train TopK SAEs (32,768 features, k=64) on each loop's update in Ouro-1.4B.

- One shared dictionary is about as good as one per loop (loss recovered 0.810 shared, 0.782 per-loop). An SAE trained on one loop still transfers to the others, with error roughly doubling (FVU 0.26 own, 0.50 cross). In a standard model the same transfer mostly fails (0.12 own, 0.74 cross).
- Reading works. Intervening does not work the naive way: remove a concept at loop 1 and only 23% of the removal is left after loop 2, because the next loop writes it back, mostly through its MLPs. Ablating at every loop has 3.4 times the effect of the single-loop ablations added together.

**Lenses.** A lens with no trained parameters reads Ouro at every loop, because Ouro is trained to predict the next token at each loop. Two limits from earlier work:

- One lens for the whole depth fails across a loop boundary; fit one per loop ([Wang and Reid](https://arxiv.org/abs/2609.01924)).
- In re-read models such as Huginn the plain lens misleads and states are only readable near the exit ([Lu et al.](https://arxiv.org/abs/2507.02199)).

So the intuition is right for reading. The open part is making causal claims, since every single-loop intervention is partly undone.

## What is still open

1. **Transcoders on the looped MLPs.** The repair runs through the MLPs, and nobody has decomposed them. A transcoder (sparse map from MLP input to MLP output) would show which features do the rewriting.
2. **Features as a monitor.** No paper tests whether per-loop features detect anything a plain probe misses, or whether a monitor built on them survives the repair effect.
3. **Other architectures.** Li et al. cover Ouro and a protein model. Huginn (re-read loop) and Inkling 2 Mini (looped mixture-of-experts, open weights) are untouched.
4. **Replication.** No code link was visible for Li et al., and individual features only partly reproduce across seeds by their own account.

## Layout

```
src/looped_interp/
  hooks.py        LoopTap: capture loop starts/ends by counting layer calls; edit loop ends or updates
  models.py       LoopedHandle, toy model, Ouro loader and cached greedy decoder, verify_handle
  lens.py         per-loop logits, decision iteration, KL to final, step sizes
  sae.py          TopK SAE with the training recipe of Li et al., shared-vs-per-loop FVU matrix
  causal.py       persistence of an edit (Li et al., Equation 3), single-loop vs every-loop ablation
  inkling_mlx.py  Inkling 2 Mini on MLX: traced forward pass, message-bank edits, gate tap
  inkling.py      Inkling 2 Mini on PyTorch: loop layout and reader (never run, needs an 80 GB GPU)
  cli.py          lens / sae / causal commands
scripts/
  decision_iteration.py   Ouro: when is each token decided (Olszowiec et al., Lens 2)
  cache_updates.py        Ouro: cache per-loop updates on FineWeb-Edu
  cache_updates_docs.py   Ouro: the FineWeb-Edu document reader the cache and loss scripts share
  sae_repro.py            Ouro: per-loop and shared SAEs, own vs cross FVU (Li et al., Table 1)
  loss_recovered.py       Ouro: loss recovered with SAE reconstructions in place of the updates
  inkling_mlx_probe.py    Inkling: memory, speed, state capture
  inkling_first_look.py   Inkling: what the message channel is worth
  inkling_pass_counter.py Inkling: the constant "final pass" vector in the message bank
  inkling_mode_switch.py  Inkling: how that vector acts (dose, layers, gates vs content)
  inkling_generate.py     Inkling: greedy answers to GSM8K questions, saved with their token ids
  inkling_shift_transfer.py  Inkling: does the vector from one dataset work on another
  inkling_cache_bank.py   Inkling: cache the message bank for SAE training (not yet run)
tests/            toy-model tests
docs/MAC_LOG.md   every real-model run: command, data, numbers
docs/LOG.md       log of the earlier cloud session (toy models only)
```

## Experiments, in order

The plan, in short:

1. Ouro-1.4B: the share of answer tokens decided at loop 1 is reproduced on GSM8K ([Olszowiec et al.](https://arxiv.org/abs/2610.18127)); the arithmetic set is not run. Next, the own-versus-cross SAE FVU and loss recovered at the paper's size (pilot scale so far), then the repair and superadditivity numbers of [Li et al.](https://arxiv.org/abs/2612.21288).
2. Inkling 2 Mini: firm up the "final pass" vector in the message bank, then repeat on the base and variable-loop checkpoints, then an SAE on the bank.
3. The open items above, starting with the MLP transcoder.

`persistence` in `causal.py` follows Li et al.'s Equation 3. `ablation_effects` (superadditivity) is still this repo's own definition and is not comparable with the paper's ratio.
