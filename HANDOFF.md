# Handoff

Updated 2026-12-19 by Claude Code on the owner's Mac, replacing the cloud session's handoff of the same date. Real-model results and the commands behind them are in `docs/MAC_LOG.md`. Read that file's top note before starting anything on the GPU.

## Goal

Test interpretability methods at the boundary between loops of looped transformers. Reproduce the known results on Ouro, then go where nobody has: the mechanism behind loop repair, and Inkling 2 Mini.

## Machine

MacBook Pro, M5 Pro, 48 GB unified memory (confirmed), 740 GB free disk, macOS 26.6.2. Desktop is not synced to iCloud, so the environments live in the repo folder.

- `.venv-ouro`: Python 3.12, torch 2.16.0, transformers 4.54.1. Ouro runs in float32 on MPS; set `PYTORCH_ENABLE_MPS_FALLBACK=1`.
- `.venv-inkling`: Python 3.12, mlx 0.33.0, mlx-vlm 0.8.5, transformers 5.27.1. Inkling runs through MLX.
- **One GPU job at a time.** Two together pushed the machine 27 GB into swap and stalled both. Use the waiting time for code and design, not a second experiment.
- **Wrap unattended runs in `caffeinate -is`.** The Mac sleeps after one minute idle and suspends the job; a 35-minute run took 94 minutes that way.

## State of the code

| Module | What it does | Verified? |
| --- | --- | --- |
| `hooks.py` | `LoopTap`: loop starts and ends by counting layer calls; edits loop ends or loop updates | Toy, and Ouro-1.4B |
| `models.py: load_ouro` | Loads Ouro, patches its KV cache, `verify_handle` (three checks) | Runs on Ouro-1.4B |
| `lens.py` | Per-loop logits, decision iteration, KL to final, step sizes | Toy, and Ouro-1.4B |
| `causal.py` | `persistence` follows Li et al., Equation 3. `ablation_effects` is still this repo's own definition | Runs on Ouro-1.4B; one-passage sanity check only |
| `sae.py` | TopK SAE with the training recipe of Li et al. (auxiliary loss, schedule, variance-normalised loss) | Toy only. Not yet run on real activations |
| `inkling_mlx.py` | Inkling 2 Mini on MLX: traced forward pass, message-bank edits, gate tap, variable-loop loader | Traced forward exact against the model; gate tap checked (changes nothing when only recording). `load_varloop` is a workaround; through it the variable-loop model's 3-pass loss matches Inkling 2 Mini's on the same text |
| `inkling.py` | Inkling 2 Mini on PyTorch | Never run. Needs an 80 GB GPU |
| `scripts/cache_updates.py`, `scripts/sae_repro.py` | Ouro activation cache on FineWeb-Edu, SAE training and FVU | Run on Ouro-1.4B for timing (386 tokens/s; 0.70 s per SAE step at the paper's size) |
| `scripts/inkling_first_look.py`, `inkling_pass_counter.py`, `inkling_mode_switch.py` | What the message channel is worth; the "final pass" vector; how it acts | Run on Inkling 2 Mini (WikiText; the pass counter also on chat-formatted GSM8K) |
| `scripts/loss_recovered.py`, `scripts/inkling_cache_bank.py` | Ouro loss recovered; Inkling bank cache for SAEs | Written, unrun |

`pytest` passes 10 tests on the toy model.

## What was learned on 2026-12-19

**Ouro-1.4B.**

- It applies its final RMSNorm after every loop, and the next loop reads the normed state. The tap's loop ends are pre-norm; `handle.state()` gives what the next loop reads. This matches Li et al.'s definitions exactly.
- The model card recommends transformers 4.54.1, on which Ouro's own KV cache crashes. `load_ouro` works around it.
- bfloat16, the checkpoint's own format, changes 1 to 3% of top-1 predictions against float32. Use float32.
- The published "decided at loop 1" number is for generated answer tokens at 6 loops, not for prompts at 4 loops. `scripts/decision_iteration.py` follows the paper's protocol.

**Inkling 2 Mini.**

- It runs on this Mac through MLX: 18 GB after load, up to 29 GB in use, about 430 tokens/s for full-sequence forwards. PyTorch does not fit (52.8 GB after dequantisation). MLX gives no gradients.
- The loop is not a carried residual. Every pass restarts from the prelude output, and the previous pass reaches the next only through a message bank of two normalised vectors per token. With messages off the model is exactly its own one-pass version.
- First result: a single constant vector added to the bank makes a 2-pass model behave almost like the 3-pass one. It holds on WikiText prose and on chat-formatted GSM8K (KL to the 3-pass model drops by 86%; a random vector of the same size gives 10%). The effect is graded, acts in the second half of the core, and goes through both the gates and the message. It is a distributed direction: Goodfire's coordinate 2027 marks the result (it flips sign at the end of the final pass) but is not the trigger. Numbers and limits are in `docs/MAC_LOG.md`. Samples are 30 to 60 passages each; treat it as a solid lead that still needs the checks in task 2.
- The variable-loop research checkpoint, trained at 1 to 5 passes, has no such switch: all its passes end in the same kind of state and can be read out. So the switch is a product of training at one fixed depth. It also means "stop after pass 1" badly understates what one pass of Inkling 2 Mini computes.

## Tasks, in order

### 1. Finish the Ouro reproductions

| Check | State | Published value |
| --- | --- | --- |
| Answer tokens decided at loop 1 | **Reproduced on GSM8K: 83.9%** (100 prompts, 9,445 answer tokens). The arithmetic set is not run: `python scripts/decision_iteration.py --set arithmetic --n 100 --loops 6 --max-new-tokens 96`. About 20 s per prompt when the Mac stays awake | 85% GSM8K, 82% arithmetic (Olszowiec et al., Table 4) |
| SAE FVU, own loop versus other loops | Pilot only (2,400 documents, 6,000 steps, K 64; not the paper's setting): own / cross FVU 0.342 / 0.553 at 2,048 features, 0.330 / 0.543 at 4,096, 0.321 / 0.552 at 8,192. Same direction as the paper; the ratio rises slowly with dictionary size (1.62, 1.65, 1.72 against the paper's 1.91). Loop 1 is the odd one out and loops 2 to 4 nearly share a dictionary; a shared SAE matches four per-loop SAEs on FVU from 4,096 features up (0.319 against 0.321 at 8,192); see `docs/MAC_LOG.md`. The paper's setting takes about 35 hours on this Mac (cache 4.8 h, 6 h per SAE, 5 SAEs); run it on a rented 24 GB GPU instead, or accept the pilot scale. `sae_repro.py --reuse` re-scores saved SAEs without retraining | 0.262 own, 0.500 cross (Li et al., Table 1) |
| Loss recovered | Pilot only (100 documents; shared / per-loop): 0.776 / 0.824 at 2,048 features, 0.797 / 0.827 at 4,096, 0.806 / 0.819 at 8,192. **Order disagrees with the paper** (per-loop ahead here, shared ahead there); the gap halves with each doubling, so it may reverse by 32,768 features, untested. The baseline loss is 18.6 nats, so 0.8 still means the loss more than doubles (2.35 to 5.2-6.0). Next: add per-document losses to `scripts/loss_recovered.py` for error bars, and run the paper's size | 0.810 shared, 0.782 per-loop |
| Share of a concept removal left after the next loop | Sanity check only (random direction 0.02, published 0.03). Needs the SAEs, spaCy concept labels and the paper's eight-features-per-concept selection | 0.23 at loop 1 |

Details of the paper's protocol that matter are in the docstrings of `sae.py`, `causal.py`, `cache_updates.py` and `decision_iteration.py`.

### 2. Inkling 2 Mini: firm up the "final pass" result

1. Done: chat-formatted GSM8K (`--data gsm8k_chat`), the mode-switch run, and the transfer check (`scripts/inkling_generate.py`, then `scripts/inkling_shift_transfer.py`; results in `runs/inkling_shift_transfer.json`). The vector measured on one of WikiText, GSM8K reference solutions or the model's own GSM8K answers works on the other two (84% to 89% of the pass-2 KL removed, against 85% to 89% for a dataset's own vector); the part of each vector orthogonal to another dataset's does little. Still untested: generating with the steered two-pass model (everything so far is teacher-forced), and text that is neither prose nor GSM8K.
2. Done on WikiText: the variable-loop checkpoint has no final-pass switch (pass ends at cosine 0.95, every pass readable, adding the vector moves the loss by 0.013 nats). Still to do there: a task where passes should matter (multi-hop or long-context, per Thinking Machines' post), and chat-formatted text.
3. Repeat on `thinkingmachines/Inkling-2-Mini-Base` (20 GB download).
4. Per-layer and per-message-type versions of the edit (which of the four messages, which of core layers 6-11).
5. Then an SAE on the bank's end-of-pass slot, shared versus per pass, with and without the constant vector removed (`inkling_cache_bank.py`). About 2.6 hours to cache 4M tokens; throughput drops during long runs, so time a pilot first.

### 3. Other new work

- Transcoder on Ouro's looped MLPs (Li et al. find the repair runs through them).
- Features as a monitor: fine-tune Ouro with a LoRA to carry a hidden cue, test which reader detects it at which loop.
- Re-read versus carry: add Huginn-0125 and decode through the coda.

## Things that will bite

- **Edits get undone.** In Ouro a single-loop ablation mostly disappears by the next loop. Ablate at every loop, recomputing the feature from the updated state, before concluding a feature does not matter.
- **Decodable is not used.** Pair every readout with an intervention.
- **MLX is lazy.** Call `mx.eval` after each forward pass and keep only scalars, or several passes' activations are held at once.
- **Inkling's early readouts are off-distribution.** Inkling 2 Mini was only trained to answer after pass 3. "Stop after pass 2" understates what two passes can do, which is what the pass-counter result shows.
- **Generation resets the tap.** With a KV cache each new token is its own forward pass. Use full-sequence forwards for analysis.
- **Extra loops.** Ouro beyond 4 loops and Inkling beyond 3 passes are outside their training range. (The decision-iteration reproduction uses 6 loops only because the paper did.)

## Background

For Inkling 2 Mini, read two posts before designing anything: Thinking Machines' announcement (thinkingmachines.ai/news/inkling-2-mini), which documents the restart-plus-message loop, and Goodfire's early findings (goodfire.com/research/interpreting-inkling-2-mini), which report the sign flip of coordinate 2027 at the end of pass 3 and use lenses and weight analysis but no interventions. NDIF runs a Looped Lens Challenge on this model (ndif.us/looped-lens-challenge).

A survey of the field as of 18 December 2026 is in the Claude doc "Interpretability of looped transformers: survey and research plan". Key papers: Li et al. 2612.21288 (SAEs and loop repair), Wang and Reid 2609.01924 (Jacobian lens), Olszowiec et al. 2610.18127 (label-free lenses), Blayney et al. 2604.11791 (fixed points), Azizi et al. 2610.15218 (refusal across loops). Li et al. and Olszowiec et al. have now been read in full text for the definitions used here; the others have not.

## Who else is touching this repo

Nobody. The cloud session that wrote this stopped on 2026-12-19 and runs no scheduled work. `docs/LOG.md` is its log up to that point; keep your own in `docs/MAC_LOG.md`.
