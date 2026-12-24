# looped-interp

Interpretability on looped transformers: language models that run the same layers several times per token.

**The question.** When a model loops, does each pass do new work on the same representation, or does it change what the representation is for? And do the usual tools (logit lens, sparse autoencoders, ablations) still give trustworthy answers when the next loop can undo an edit? I am testing this on Ouro-1.4B, which carries its state from loop to loop, and Inkling 2 Mini, which restarts every pass and hands over only a message.

**First result, preliminary.** In Inkling 2 Mini, much of what separates the third pass from the second is a switch. Adding one constant vector to the message makes a 2-pass run predict almost what the full 3-pass model predicts, and a vector measured on one kind of text works on the others. On Ouro I have reproduced one published result and hit one disagreement at pilot scale ([numbers](#measured-so-far)). [Next](#next): SAEs at full size on Ouro, and generating with the steered 2-pass Inkling.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/final-pass-dark.svg">
  <img src="docs/figures/final-pass-light.svg" alt="KL divergence from the full 3-pass Inkling 2 Mini on three datasets. Stopping after pass 2 gives 0.52 to 0.62 nats; adding the final-pass vector gives 0.06 to 0.09; a random vector of the same size gives 0.55 to 0.64. A dose-response curve peaks at 1 times the measured vector.">
</picture>

<sub>Left three panels: 60 held-out passages per dataset, vector measured on 30 others; open circles use the vectors measured on the other two datasets, and the random row is the mean of 5 vectors of the same norm. Right: 30 held-out WikiText passages. Plotted from the tables in the log entries <a href="docs/MAC_LOG.md#2026-12-19-inkling-2-mini-the-final-pass-vector-carries-over-between-datasets">transfer</a> and <a href="docs/MAC_LOG.md#2026-12-19-inkling-2-mini-how-the-final-pass-vector-acts">how the vector acts</a>.</sub>

## Measured so far

Everything here is preliminary: small samples, mostly one seed, one laptop, all run on 19 December 2026. Commands, data and full tables are in [docs/MAC_LOG.md](docs/MAC_LOG.md).

| Model | Finding | Numbers | Sample |
| --- | --- | --- | --- |
| Inkling 2 Mini | A constant "final pass" vector stands in for most of pass 3 | loss 2.850 after pass 2, **2.380** with the vector, 2.320 for the full model; random vector 2.856 | 40 WikiText passages |
| Inkling 2 Mini | The vector transfers between datasets | a vector from other text removes **84% to 89%** of the KL to the full model; the dataset's own, 85% to 89% | 3 × 60 passages |
| Variable-loop checkpoint | A model trained at 1 to 5 passes has no such switch (predicted beforehand) | the vector moves the 2-pass loss by 0.013 nats, against 0.470 in Inkling 2 Mini | 40 WikiText passages |
| Ouro-1.4B | Most answer tokens are settled at loop 1, as published | **83.9%** here, 85% in [Olszowiec et al.](https://arxiv.org/abs/2610.18127) | 100 GSM8K problems |
| Ouro-1.4B | Loops 2 to 4 nearly share a dictionary; one trained on loop 1 does not carry over | unexplained variance 0.36 own loop, 0.43 across loops 2 to 4, 0.74 to 0.80 from loop 1 to the others | SAE pilot, 8,192 features |
| Ouro-1.4B | **Disagrees with the paper**: per-loop SAEs recover more loss than one shared SAE | 0.819 against 0.806 here; 0.782 against 0.810 in [Li et al.](https://arxiv.org/abs/2612.21288) at 32,768 features | same pilot, 100 documents |

What these do not show: the Inkling results are scored on given text, never by generating with the steered model. "Final pass" is my reading of a constant vector that may carry other things. The SAE pilot uses a quarter of the paper's data and a fifth of its training steps, so it is not a failed replication.

## Next

1. **Ouro:** SAEs at the paper's size, to see whether the disagreement survives; then the repair measurements with SAE features.
2. **Inkling 2 Mini:** generate with the steered 2-pass model; repeat on the base checkpoint; train an SAE on the message.
3. **MLP transcoder on Ouro.** Li et al. trace the repair of removed features to the looped MLPs. A sparse map from MLP input to MLP output should show which features do the rewriting.
4. **Features as a monitor.** Do per-loop features catch anything a plain probe misses, and does a monitor built on them survive the repair?

## How the two models loop, and where the tools attach

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/loops-dark.svg">
  <img src="docs/figures/loops-light.svg" alt="Diagram. Ouro runs the same 24 layers four times, with a norm between loops, and the state is carried round. Inkling 2 Mini runs layers 6 to 17 three times; every pass restarts from the prelude output and receives only a message from the pass before, blended in by gates. Numbered markers show where the tap, lens, SAE, edits and gate recorder attach.">
</picture>

The difference decides what "between loops" means. In Ouro it is the residual state, normed (N) and fed back in. In Inkling 2 Mini the residual is thrown away after each pass; what crosses is a bank of two vectors per token (the state halfway through the pass and at its end), read by learned queries and mixed in through gates. With the message switched off, every pass repeats pass 1 exactly.

These claims are checked in code. `load_ouro` ends with `verify_handle`, which confirms Ouro's loop count, that the lens reproduces the model's logits at the last loop, and that nothing else happens between loops. For Inkling, `inkling_mlx.verify` compares the traced forward pass with the model's own (maximum logit difference 0.0).

Tool status:

| Tool | Ouro | Inkling 2 Mini |
| --- | --- | --- |
| Tap, lens / exit | run | run |
| SAE | pilot scale | caching script written, not run |
| Edits | one-passage sanity check of loop repair | run |
| Gates | does not apply | run |

The Inkling route is MLX and forward-only, so methods that need gradients are out for now. A PyTorch reader (`inkling.py`) exists but has never been run: the weights take 52.8 GB once dequantised.

## The Ouro SAE pilot

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/ouro-dark.svg">
  <img src="docs/figures/ouro-light.svg" alt="Left: 4 by 4 heatmap of variance unexplained for SAEs trained on one Ouro loop and evaluated on another; the loop 1 SAE fails on loops 2 to 4. Right: loss recovered against dictionary size; per-loop SAEs lead the shared SAE at 2,048 to 8,192 features with a shrinking gap, while the published 32,768-feature result has the shared SAE ahead.">
</picture>

<sub>One seed, no error bars. FVU on 65,687 held-out vectors per loop; loss recovered on 43,152 tokens from 100 documents. Plotted from <a href="docs/MAC_LOG.md#2026-12-19-ouro-14b-sae-pilot-at-three-dictionary-sizes-fvu-and-loss-recovered">this log entry</a>.</sub>

The gap between per-loop and shared SAEs roughly halves with each doubling (0.048, 0.030, 0.014), so the order may flip near the paper's size. That is an extrapolation. The scale also flatters: with the SAEs spliced in, the loss still more than doubles, from 2.35 to between 5.2 and 6.0 nats.

## Background

- **SAEs.** Li et al. show that one dictionary serves every loop of Ouro about as well as one per loop, and that intervening is harder than reading: remove a concept at loop 1 and only 23% of the removal is left after loop 2, because the next loop writes it back. Ablating at every loop has 3.4 times the effect of the four single-loop ablations combined.
- **Lenses.** Ouro can be decoded at every loop with its own head. A single lens fitted across a loop boundary fails, so use one per loop ([Wang and Reid](https://arxiv.org/abs/2609.01924)). In Huginn, which re-reads its input every loop, readability depends heavily on the layer and the decoding method ([Lu et al.](https://arxiv.org/abs/2507.02199)).
- **Inkling 2 Mini.** Goodfire's [early write-up](https://goodfire.com/research/interpreting-inkling-2-mini) noticed the third pass ends in a different kind of state, without interventions. The causal test on the message is what I add.

## Run it

The toy model needs no download and runs on a CPU. It is randomly initialised, so its numbers mean nothing; it exists to test the plumbing.

```bash
pip install -e ".[dev]"
pytest                                          # 13 tests, a few minutes on 2 cores
python -m looped_interp.cli lens   --model toy  # also: causal, sae
```

Real models, each in its own environment because their dependencies conflict. These were run on a 48 GB M5 Pro.

```bash
# Ouro-1.4B (PyTorch on MPS). transformers is pinned to 4.54.1, as the model card asks.
uv venv --python 3.12 .venv-ouro && source .venv-ouro/bin/activate
uv pip install -e ".[ouro,dev]"
export PYTORCH_ENABLE_MPS_FALLBACK=1
python -m looped_interp.cli lens --model ouro
python scripts/decision_iteration.py --set gsm8k --n 100 --loops 6 --max-new-tokens 96

# Inkling 2 Mini (MLX, Apple silicon, about 20 GB download)
uv venv --python 3.12 .venv-inkling && source .venv-inkling/bin/activate
uv pip install torch mlx "mlx-vlm>=0.8.5" pyarrow && uv pip install -e . --no-deps
python scripts/inkling_mlx_probe.py
python scripts/inkling_pass_counter.py --out runs/inkling_pass_counter.json
```

The scripts read GSM8K (`openai/gsm8k`) and WikiText-103 (`Salesforce/wikitext`) from the local Hugging Face cache, so download those first. Run one GPU job at a time on a 48 GB machine.

To redraw the figures: `pip install -e ".[figures]" && python scripts/make_figures.py`. The script reads its numbers from the log's tables, so the plots cannot drift from the log.

## Layout

```
src/looped_interp/
  hooks.py        LoopTap: record and edit the state at every loop boundary by counting layer calls
  models.py       toy model, Ouro loader and cached greedy decoder, verify_handle
  lens.py         per-loop logits, decision iteration, KL to final, step sizes
  sae.py          TopK SAE with the training recipe of Li et al., shared-versus-per-loop comparison
  causal.py       persistence of an edit (Li et al., Equation 3), single-loop versus every-loop ablation
  inkling_mlx.py  Inkling 2 Mini on MLX: traced forward pass, message edits, gate recorder
  inkling.py      Inkling 2 Mini on PyTorch (never run)
  cli.py          lens / sae / causal commands
scripts/
  decision_iteration.py      Ouro: when is each token decided
  cache_updates.py           Ouro: cache per-loop updates on FineWeb-Edu (reader in cache_updates_docs.py)
  sae_repro.py               Ouro: per-loop and shared SAEs, own versus cross FVU
  loss_recovered.py          Ouro: loss with SAE reconstructions in place of the updates
  inkling_mlx_probe.py       Inkling: memory, speed, state capture
  inkling_first_look.py      Inkling: what the message channel is worth
  inkling_pass_counter.py    Inkling: the constant "final pass" vector
  inkling_mode_switch.py     Inkling: how it acts (dose, layers, gates versus content)
  inkling_generate.py        Inkling: greedy GSM8K answers, input for the transfer test
  inkling_shift_transfer.py  Inkling: does the vector from one dataset work on another
  inkling_cache_bank.py      Inkling: cache the message for SAE training (not run yet)
  make_figures.py            the figures above
docs/
  MAC_LOG.md      every real-model run: command, data, numbers, limits (indexed)
  LOG.md          build log from before the first real-model run
```

Raw outputs (`runs/`), activation caches and SAE weights are not in the repo; the log holds the numbers. `ablation_effects` in `causal.py` uses this repo's own definition of superadditivity and is not comparable with the 3.4 above.
