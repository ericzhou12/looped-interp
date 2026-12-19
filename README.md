# looped-interp

Interpretability experiments on looped (recurrent-depth) language models: read and edit the state at every loop boundary, train sparse dictionaries on what each loop writes, and test whether an edit survives the next loop.

## Status

| Part | State |
| --- | --- |
| Loop tap, per-loop lens, TopK SAE, causal metrics | Written and tested on a small toy looped model (`pytest`, 8 tests pass) |
| Ouro loader (`load_ouro`) | Written from the model card. **Never run**: the machine this was built on cannot reach Hugging Face. `verify_handle` checks its assumptions on first load |
| Inkling 2 Mini reader (`inkling.py`) | Written from the Transformers docs. **Never run**. Reads loop-boundary states from `output_hidden_states`; only the index arithmetic is tested |
| Results on a real model | None yet |

The toy model is randomly initialised, so its numbers mean nothing. It exists to prove the plumbing.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                                   # toy model, about 10 seconds

pip install -e ".[ouro]"                 # pins transformers==4.54.1, as the Ouro card asks
python -m looped_interp.cli lens   --model ouro
python -m looped_interp.cli sae    --model ouro --text-file prompts.txt --features 32768 --k 64 --steps 20000
python -m looped_interp.cli causal --model ouro
```

On an Apple-silicon Mac, set `PYTORCH_ENABLE_MPS_FALLBACK=1` if an operation is missing on the GPU backend.

If `load_ouro` raises, it will say which assumption failed. The fix is the three attribute paths in `models.py` (layer list, final norm, output head).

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
  hooks.py    LoopTap: capture loop starts/ends by counting layer calls; edit loop ends
  models.py   LoopedHandle, toy model, Ouro loader, verify_handle
  lens.py     per-loop logits, decision iteration, KL to final, step sizes
  sae.py      TopK SAE, per-loop standardiser, shared-vs-per-loop FVU matrix
  causal.py   persistence of an edit, single-loop vs every-loop ablation
  inkling.py  Inkling 2 Mini loader and between-loop report (unrun; read its docstring first)
  cli.py      lens / sae / causal commands
tests/        toy-model tests
docs/LOG.md   running log of what was built and what to do next
```

## First experiments, in order

1. `lens` on Ouro-1.4B: check the share of tokens decided at each loop against the roughly 80% at loop 1 reported by [Olszowiec et al.](https://arxiv.org/abs/2610.18127).
2. `sae` on a few million tokens: reproduce the own-versus-cross FVU gap.
3. `causal` with SAE decoder directions in place of the top principal direction: reproduce the repair and superadditivity numbers.
4. Then the open items above, starting with the MLP transcoder.

The definitions of persistence and superadditivity in `causal.py` are this repo's own and have not been checked against the papers' formulas. Do that before comparing numbers.
