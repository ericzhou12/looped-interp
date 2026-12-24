# Mac log: real-model runs

Every run on real weights, newest first: command, model, loop count, data, numbers, date. Machine: MacBook Pro M5 Pro, 48 GB (`hw.memsize` 51539607552), macOS 26.6.2. Toy-model numbers do not belong here.

## Index

Entries in the order they appear below, newest first. All were run on 2026-12-19.

| Entry | Model | Result |
| --- | --- | --- |
| [SAE pilot at three dictionary sizes](#2026-12-19-ouro-14b-sae-pilot-at-three-dictionary-sizes-fvu-and-loss-recovered) | Ouro-1.4B | A dictionary trained on loop 1 does not carry over, loops 2 to 4 nearly share one; loss-recovered order is the reverse of the published one |
| [Final-pass vector carries over between datasets](#2026-12-19-inkling-2-mini-the-final-pass-vector-carries-over-between-datasets) | Inkling 2 Mini | A vector measured on other text removes 84% to 89% of the KL to the 3-pass model |
| [Cost of the full SAE reproduction](#2026-12-19-ouro-14b-how-long-the-sae-reproduction-takes-here) | Ouro-1.4B | About 30 hours of SAE training on this machine, so scaled down to a pilot |
| [No final-pass switch](#2026-12-19-inkling-variable-loop-checkpoint-no-final-pass-switch) | Inkling variable-loop | The model trained at 1 to 5 passes has no such switch, as predicted before the run |
| [Decision iteration on GSM8K](#2026-12-19-ouro-14b-decision-iteration-reproduced-on-gsm8k) | Ouro-1.4B | 83.9% of answer tokens decided at loop 1; published value 85% |
| [How the final-pass vector acts](#2026-12-19-inkling-2-mini-how-the-final-pass-vector-acts) | Inkling 2 Mini | Graded then saturating; acts in the second half of the core, through both gates and message |
| [Pass-counter result on chat-formatted text](#2026-12-19-inkling-2-mini-the-pass-counter-result-on-chat-formatted-text) | Inkling 2 Mini | KL to the 3-pass model falls from 0.616 to 0.086 |
| [Is there a pass counter in the message bank?](#2026-12-19-inkling-2-mini-is-there-a-pass-counter-in-the-message-bank) | Inkling 2 Mini | One constant vector recovers 89% of the gain from pass 2 to pass 3 |
| [First look at the message channel](#2026-12-19-inkling-2-mini-first-look-at-the-message-channel) | Inkling 2 Mini | Looping is worth 0.83 nats here; messages are token-specific |
| [Does it run on this Mac?](#2026-12-19-inkling-2-mini-does-it-run-on-this-mac) | Inkling 2 Mini | Yes, through MLX: 18.2 GB loaded, forward-only |
| [Decision iteration, smoke test](#2026-12-19-ouro-14b-decision-iteration-smoke-test-only) | Ouro-1.4B | 8 prompts; superseded by the 100-prompt run |
| [Loop repair, sanity check](#2026-12-19-ouro-14b-loop-repair-sanity-check-only) | Ouro-1.4B | Same pattern as published, on one passage |
| [First load](#2026-12-19-ouro-14b-first-load) | Ouro-1.4B | Loader fixes, `verify_handle` passes, number formats compared |

## Machine notes

Two environments: `.venv-ouro` (Python 3.12, torch 2.16.0, transformers 4.54.1, huggingface-hub 0.36.2, datasets 5.0.1) and `.venv-inkling` (Python 3.12, mlx 0.33.0, mlx-vlm 0.8.5, transformers 5.27.1).

In `.venv-ouro`, keep `huggingface-hub<1.0`. Installing `datasets` without that pin upgraded the hub library to 2.8.0 and transformers 4.54.1 stopped importing (2026-12-19, fixed the same hour; `pyproject.toml` now carries the pin). No run in this log was made in the broken state.

**Keep the Mac awake for unattended runs.** It is set to sleep after one minute idle, and a sleeping Mac suspends the job. Start long jobs as `caffeinate -is python ...`, or attach to a running one with `caffeinate -is -w <pid>`.

**Run one GPU job at a time on this machine.** On 2026-12-19 an Ouro generation job and an Inkling job ran together, the machine went 27 GB into swap, and both stalled (the Ouro job finished fewer than 25 prompts in 27 minutes and was stopped). With MLX, evaluate one forward pass at a time: several passes built into one lazy graph hold all their activations at once.

## 2026-12-19, Ouro-1.4B: SAE pilot at three dictionary sizes (FVU and loss recovered)

**Pilot scale. Not the paper's setting; do not compare these with 0.262 / 0.500 as if they were a reproduction.**

Commands, for `N` in 2048, 4096, 8192 (the 8,192 run writes to `runs/sae/ouro-1.4b-pilot`, the others to `runs/sae/ouro-1.4b-pilot-N`):

    python scripts/cache_updates.py --docs 2400 --out runs/cache/ouro-1.4b/pilot_train        # and 150 further docs to pilot_heldout
    python scripts/sae_repro.py --train runs/cache/ouro-1.4b/pilot_train --heldout runs/cache/ouro-1.4b/pilot_heldout \
        --k 64 --steps 6000 --batch 4096 --features N --out runs/sae/<dir>

Ouro-1.4B, 4 loops, float32. FineWeb-Edu, up to 512 tokens per document, the first four positions dropped and every other position kept: 1,002,742 training vectors per loop (2,400 documents), 65,687 held-out vectors per loop (150 documents). TopK SAE, K 64, 6,000 steps of 4,096 vectors, seed 0: one SAE per loop (about 24 passes over that loop's data) and one shared SAE on all four loops (about 6 passes). The paper uses 32,768 features, about 4.1M vectors per loop (16,000 documents, half of the positions kept) and about 31,100 steps, which is 32 passes for a per-loop SAE and 8 for the shared one. The pilot therefore has a quarter of the paper's data and a fifth of its training steps.

All three runs trained their four per-loop SAEs and then crashed in the held-out evaluation (`fvu_on` converted an MPS tensor to float64, which MPS does not support). The queue's exit code hid this. Fixed in `sae_repro.py` (sums are now taken on the CPU), and a `--reuse` option was added that loads the saved SAEs; the numbers below come from re-running with `--which per --reuse` on the saved weights at 14:43.

| Features | Own-loop FVU | Cross-loop FVU | Cross / own | Own, loops 2-4 only | Cross, loops 2-4 only | Cross, pairs with loop 1 |
| --- | --- | --- | --- | --- | --- | --- |
| 2,048 | 0.342 | 0.553 | 1.62 | 0.387 | 0.443 | 0.663 |
| 4,096 | 0.330 | 0.543 | 1.65 | 0.370 | 0.427 | 0.659 |
| 8,192 | 0.321 | 0.552 | 1.72 | 0.362 | 0.425 | 0.678 |
| Li et al., 32,768 (full setting) | 0.262 | 0.500 ± 0.005 | 1.91 | not reported in the pages read | | |

FVU of the SAE trained on the row's loop, evaluated on the column's loop, 8,192 features (each loop standardised with its own training mean and scale):

| Trained on | Loop 1 | Loop 2 | Loop 3 | Loop 4 |
| --- | --- | --- | --- | --- |
| Loop 1 | 0.199 | 0.742 | 0.790 | 0.796 |
| Loop 2 | 0.340 | 0.371 | 0.415 | 0.413 |
| Loop 3 | 0.634 | 0.441 | 0.370 | 0.348 |
| Loop 4 | 0.766 | 0.541 | 0.394 | 0.344 |

- The direction of the published result holds at every size: an SAE reconstructs its own loop better than the others.
- Dictionary size barely moves either number here. Quadrupling it takes own-loop FVU from 0.342 to 0.321 and leaves cross-loop FVU where it was, so the ratio rises a little with size (1.62, 1.65, 1.72), towards the paper's 1.91. Three sizes, one seed.
- The cross-loop average hides structure. Loop 1 is the odd one out; loops 2 to 4 nearly share a dictionary (0.43 cross against 0.36 own at 8,192 features), and the loop-3 SAE reconstructs loop 4 better than its own loop. The relation is one-way for loop 1: the loop-2 SAE reconstructs loop 1 (0.340) better than its own loop, while the loop-1 SAE fails on loop 2 (0.742). I have not checked whether the paper reports per-pair numbers.
- Final training-batch losses at 8,192 features: 0.163, 0.331, 0.324, 0.292 for loops 1 to 4. No dead features in any of the twelve SAEs.

Not yet known: why own-loop FVU is 0.32 here against the paper's 0.262. Extrapolating the size trend (about 0.01 per doubling) to 32,768 features gives about 0.30, so size alone does not account for it; the pilot also has a fifth of the training steps and a quarter of the data. Untested.

### Shared SAE and loss recovered (finished 16:12)

Commands, for each size, run one after the other (`runs/queue2.log` records exit code 0 for all six steps):

    python scripts/sae_repro.py <same arguments> --features N --reuse --out runs/sae/<dir>     # reuses the per-loop SAEs, trains the shared one
    python scripts/loss_recovered.py --sae runs/sae/<dir> --skip 16150 --docs 100

Loss recovered uses 100 FineWeb-Edu documents not used above (43,152 scored tokens, up to 512 per document, first four positions untouched and unscored). All four updates are replaced at once, by SAE reconstructions or by their means, as in the paper.

| Features | Shared SAE, mean FVU | Four per-loop SAEs, mean own FVU | Loss with shared SAE | Loss with per-loop SAEs | Loss recovered, shared | Loss recovered, per-loop |
| --- | --- | --- | --- | --- | --- | --- |
| 2,048 | 0.355 | 0.342 | 5.977 | 5.196 | 0.776 | 0.824 |
| 4,096 | 0.334 | 0.330 | 5.643 | 5.155 | 0.797 | 0.827 |
| 8,192 | 0.319 | 0.321 | 5.501 | 5.275 | 0.806 | 0.819 |
| Li et al., 32,768 (full setting) | not reported | 0.262 | not reported | not reported | 0.810 | 0.782 |

Loss of the unmodified model 2.345 nats; with every update replaced by its mean 18.571. Shared-SAE FVU by loop at 8,192 features: 0.204, 0.365, 0.365, 0.342 (per-loop SAEs: 0.199, 0.371, 0.370, 0.344).

- On reconstruction, one shared dictionary matches four per-loop dictionaries of the same size each (four times the capacity) from 4,096 features up, and at 8,192 it is slightly better on loops 2 to 4. This is the paper's "one dictionary serves every iteration" at pilot scale. Caveat: the shared SAE trains on four times as many distinct vectors, which may matter when data is this short.
- **Disagreement with the paper on loss recovered.** The paper has the shared SAE ahead (0.810 against 0.782). Here the per-loop SAEs are ahead at every size (by 0.048, 0.030, 0.014). The gap halves with each doubling, so the two may cross near the paper's 32,768 features; that is an extrapolation, not a measurement. Also unexplained: our per-loop value (0.82) is above the paper's 0.782 although our dictionaries are 4 to 16 times smaller and reconstruct worse.
- What was checked: the definition matches the paper's Section 3.2 (all four updates replaced at once, mean-update baseline, first four positions left alone), and the cache drops the first four positions as the paper does. What was not: the paper gives no raw losses for Ouro, so the baseline cannot be compared; there are no error bars here (the script keeps totals, not per-document losses); the paper's ordering has not been tried at the paper's size.
- Read the loss-recovered scale with care. The mean-update baseline (18.6 nats) is far worse than guessing uniformly (10.8), so 0.8 "recovered" still means the loss more than doubles, from 2.35 to 5.2 to 6.0 nats. These pilot SAEs are not faithful enough to stand in for the model.
- Per-loop loss recovered does not improve with size (0.824, 0.827, 0.819) although FVU does. Unexplained; it may be noise.
- Time: shared SAE 417 s, 923 s and 1,867 s for the three sizes; loss recovered about 10 minutes each.

## 2026-12-19, Inkling 2 Mini: the final-pass vector carries over between datasets

Commands (both under `caffeinate -is`, one after the other):

    python scripts/inkling_generate.py --n 90 --max-new-tokens 160 --out runs/inkling_generations.json
    python scripts/inkling_shift_transfer.py --datasets wikitext,gsm8k_chat,gsm8k_generated --out runs/inkling_shift_transfer.json

Model `thinkingmachines/Inkling-2-Mini`, 3 passes, MLX. A 2-question, 2-passage smoke test of both scripts passed first (`runs/smoke/`).

**Generation** (598 s): greedy answers to 90 GSM8K test questions (shuffle seed 0, chat format), 14,253 generated tokens; 84 of 90 were cut off at the 160-token limit, so most are a thinking section plus the start of an answer. Self-check passed: the token-id path and mlx-vlm's prompt-string path produce the same tokens on the first question (60 prompt tokens both ways).

**Transfer** (1,417 s): three datasets, each with 30 calibration and 60 held-out passages of up to 256 tokens: WikiText-103 test paragraphs (12,761 held-out tokens), GSM8K reference solutions in chat format (11,054), and the model's own generated answers (14,066). The vector is the token mean of (message after pass 2 minus message after pass 1), per slot, added to the message that pass 2 reads in a two-pass run. Controls: 5 random vectors of the same norm and 5 coordinate-shuffled copies per dataset. Intervals are 95% passage bootstraps (2,000 draws).

Cosine between the vectors [mid-pass slot, end-of-pass slot]:

| Pair | Mid | End |
| --- | --- | --- |
| WikiText and GSM8K reference | 0.948 | 0.873 |
| WikiText and GSM8K generated | 0.950 | 0.856 |
| GSM8K reference and GSM8K generated | 0.980 | 0.961 |
| Two halves of one dataset's calibration set | 0.989 to 0.993 | 0.995 to 0.997 |

KL from the full model's next-token distribution (nats; lower is closer):

| Condition | WikiText | GSM8K reference | GSM8K generated |
| --- | --- | --- | --- |
| Stop after pass 1 | 0.865 | 0.970 | 0.773 |
| Stop after pass 2 | 0.572 | 0.616 | 0.516 |
| 2 passes + this dataset's vector | 0.084 | 0.086 | 0.057 |
| 2 passes + WikiText's vector | | 0.091 | 0.059 |
| 2 passes + GSM8K reference vector | 0.091 | | 0.059 |
| 2 passes + GSM8K generated vector | 0.091 | 0.083 | |
| 2 passes + own vector's part along another dataset's | 0.093, 0.094 | 0.091, 0.085 | 0.058, 0.058 |
| 2 passes + own vector's part orthogonal to another's | 0.475, 0.478 | 0.590, 0.657 | 0.410, 0.460 |
| 2 passes + random vector (mean of 5) | 0.601 | 0.643 | 0.547 |
| 2 passes + shuffled vector (mean of 5) | 0.591 | 0.638 | 0.527 |

- One vector serves all three kinds of text. A vector measured on another dataset removes 84% to 89% of the pass-2 KL, against 85% to 89% for the dataset's own vector (own: 85.2% [84.3, 86.2], 86.0% [84.0, 87.8], 88.9% [87.6, 90.3]).
- The part the datasets share does the work. The component of a dataset's vector along another dataset's vector does as well as the whole vector; the orthogonal remainder removes 17% of the KL on WikiText, 4% and -7% on GSM8K reference text, and 11% to 21% on generated text. So the vectors differ between datasets (cosine 0.86 to 0.98, against 0.99 within one), but the difference is mostly not what switches the mode.
- It holds on text the model wrote itself, which the earlier runs had not tested: 0.516 to 0.057. The evaluation is still teacher-forced on the saved tokens; nothing has been generated with the steered two-pass model.
- Controls do nothing or slight harm (KL change -11% to +6% across the 30 control runs).
- Checks against earlier runs: GSM8K reference with its own vector gives loss 1.350 and KL 0.086, the same as the pass-counter entry (same 30/60 split). WikiText own vector recovers 88.4% [86.7, 90.1] of the pass-2 to pass-3 loss gap on a new 30/60 sample, against 89% before.
- Oddity, unexplained: on GSM8K reference solutions the steered two-pass model has lower loss than the full model (1.350 with its own vector, 1.210 with WikiText's, against 1.408), so "share of the loss gap recovered" exceeds 100% there and KL is the measure to read. On the other two datasets loss and KL agree (losses: WikiText 2.843 after pass 2, 2.366 steered, 2.304 full; generated 0.624, 0.152, 0.095).

Limits: 60 held-out passages per dataset, one calibration split, one seed for the controls; two of the three datasets are GSM8K.

## 2026-12-19, Ouro-1.4B: how long the SAE reproduction takes here

Commands: `python scripts/cache_updates.py --docs 640 --out runs/cache/ouro-1.4b/bench_train`, then `python scripts/sae_repro.py --train <that> --heldout <that> --features 32768 --k 64 --steps 60 --batch 4096 --which per --out runs/sae/ouro-1.4b-timing` (timing only; outputs deleted).

Ouro-1.4B, 4 loops, float32, batches of 16 documents of up to 512 tokens.

| Measure | Value |
| --- | --- |
| Activation cache | 386 tokens/s (268,278 tokens, 640 documents, 695 s) |
| Mean document length after truncation to 512 | 419 tokens |
| SAE training at the paper's size (32,768 features, K 64, batch 4,096) | 0.70 s per step |
| Projected: cache 16,000 documents | about 4.8 hours |
| Projected: one SAE of 31,100 steps | about 6 hours |
| Projected: four per-loop SAEs and one shared | about 30 hours |

Li et al. report about half an hour per SAE on a 96 GB NVIDIA card. The full reproduction is a day and a half on this Mac, so it either goes to a rented GPU (Ouro-1.4B and these SAEs fit on a 24 GB card) or is scaled down. The SAE loss fell from 0.72 to 0.63 over the 60 timing steps, with per-loop scales of 0.48 to 0.59, so the pipeline works on real activations.

A first attempt at the cache stalled for ten minutes on `datasets` streaming (server-closed connections). `cache_updates_docs.py` now downloads the first FineWeb-Edu shard (2.15 GB, 726,000 documents) and reads it locally.

A scaled-down pilot was started at 08:50: 2,400 training documents with every position kept, 150 held-out documents, 8,192 features, 6,000 steps, then loss recovered on 100 further documents. Logs: `runs/pilot_*.log`; results: `runs/sae/ouro-1.4b-pilot/`. It is not the paper's setting and its numbers must not be compared with 0.262 / 0.500 as if it were.

## 2026-12-19, Inkling variable-loop checkpoint: no final-pass switch

Command: `caffeinate`-wrapped `python scripts/inkling_pass_counter.py --varloop --model thinkingmachines/TML-d24-varloop-research --calib 20 --eval 40 --out runs/inkling_pass_counter_varloop.json`

Model `thinkingmachines/TML-d24-varloop-research`: the same architecture, trained with 1 to 5 passes (sampled 1:2:6:2:1) and post-trained at 3. Loaded through `inkling_mlx.load_varloop`, this repo's workaround for mlx-vlm's refusal of `is_varloop` configs; its 3-pass loss (2.326) matches Inkling 2 Mini's on the same passages (2.320), which is the evidence that the workaround loads it correctly. Data and method as in the Inkling 2 Mini pass-counter entry: the same 20 calibration and 40 held-out WikiText passages (8,318 tokens). 177 s.

Prediction made before the run: a model trained at varying depth cannot know which pass is its last, so it should have no final-pass vector and its pass-end states should look alike.

| Condition | Variable-loop | Inkling 2 Mini (fixed 3 passes) |
| --- | --- | --- |
| Stop after pass 1 | 2.386 | 3.133 |
| Stop after pass 2 | 2.356 | 2.850 |
| 3 passes | 2.326 | 2.320 |
| 4 passes | 2.323 | 2.659 |
| 5 passes | 2.324 | 2.578 |
| 2 passes, mean shift added | 2.343 | 2.380 |
| 2 passes, random vector added | 2.355 | 2.856 |
| 3 passes, mean shift removed | 2.341 | 2.571 |
| Cosine, pass-2 end and pass-3 end | 0.949 | 0.181 |
| Cosine, pass-3 end and pass-4 end | 0.989 | 0.409 |
| Norm of the mean shift, end-of-pass slot | 6.1 | 9.2 |
| Share of bank 2 - bank 1 that is constant across tokens (end slot) | 14% | 27% |

- The prediction holds. Every pass of the variable-loop model ends in the same kind of state (cosines 0.95 to 0.99) and can be read out directly; passes beyond 3 neither help nor hurt. KL from its 3-pass output to its 1-pass and 2-pass outputs is 0.088 and 0.044 (0.97 and 0.62 for Inkling 2 Mini on GSM8K).
- A constant component still exists but is smaller and matters little: adding it moves the 2-pass loss by 0.013 nats, removing it moves the 3-pass loss by 0.015.
- It recalibrates what looping is worth on this text. Read out properly, one pass is within 0.06 nats of three (2.386 against 2.326). Inkling 2 Mini's 0.81-nat gap between "stop after pass 1" and the full model is therefore mostly the mode switch, in line with its steered 2-pass model reaching 2.380.

Limits: plain prose, where extra passes may simply have little to add (Thinking Machines report gains from passes on multi-hop and long-context tasks); 40 passages; the two checkpoints differ in their later training stages, and Thinking Machines caution against comparing them directly.

## 2026-12-19, Ouro-1.4B: decision iteration reproduced on GSM8K

Command: `python scripts/decision_iteration.py --set gsm8k --n 100 --loops 6 --max-new-tokens 96 --out runs/decision_gsm8k_T6.json`

Model `ByteDance/Ouro-1.4B`, 6 loops (the paper's setting; training depth is 4), float32, chat template, greedy decoding with the patched KV cache, one full-sequence pass over prompt plus answer for the readings. Data: 100 GSM8K test questions (shuffle seed 0): 9,445 answer tokens and 8,172 prompt tokens. 5,657 s.

| Measure | Here | Olszowiec et al. (arXiv 2610.18127) |
| --- | --- | --- |
| Answer tokens decided at loop 1 | 83.9% | 85% (GSM8K, Table 4) |
| Loop by which 90% of answer tokens are decided | 2 | 2 (GSM8K, Table 4) |
| Prompt tokens decided at loop 1 | 62.0% | 66% (mean over their sets, Table 4) |
| Mean decision loop, answer / prompt / all tokens | 1.39 / 2.17 / 1.75 | 1.79 (Table 5; the paper does not say which tokens) |
| Top-1 changes per token, answer / prompt | 0.26 / 0.73 | not given per set |

Answer tokens decided at loop 1, 2, ... 6: 83.9% / 6.9% / 3.0% / 1.3% / 2.0% / 2.9%. The running value was 85.4% after 25 prompts and 84.4% after 50.

Reproduced to within about one point. Remaining differences in protocol, none of which the paper specifies: 96% of answers were cut at the 96-token limit (the model opens with a `<think>` block or a step list), the paper used the first 300 of 500 shuffled problems and this run 100 with its own shuffle, and the prompt format is assumed to be the chat template. The arithmetic set (published 82%) has not been run.

The run took 94 minutes, not the 35 estimated from the smoke test. The cause was the Mac sleeping: `pmset -g log` shows it asleep for most of 07:31 to 08:16, waking for a couple of minutes at a time, with the job suspended in between. Compute speed was not the problem.

## 2026-12-19, Inkling 2 Mini: how the "final pass" vector acts

Command: `python scripts/inkling_mode_switch.py --calib 20 --eval 30 --out runs/inkling_mode_switch.json`

Same model. Data: WikiText-103 test paragraphs, shift measured on 20 passages, numbers on 30 others (6,387 tokens). 547 s. Every condition is the 2-pass model with an edit to the bank pass 2 reads. "Recovered" is the share of the gap between stopping after pass 2 (loss 2.884) and the full model (2.328) that the condition closes. The last column is the cosine between the condition's pass-end state and the real pass-3 end state (0.18 for an unedited pass 2).

| Condition | Loss | Recovered | Cosine with pass-3 end |
| --- | --- | --- | --- |
| shift x -1 | 3.321 | -79% | 0.08 |
| shift x 0.25 | 2.722 | 29% | 0.26 |
| shift x 0.5 | 2.515 | 66% | 0.46 |
| shift x 0.75 | 2.405 | 86% | 0.81 |
| shift x 1 | 2.388 | 89% | 0.91 |
| shift x 1.5 | 2.395 | 88% | 0.94 |
| shift x 2 | 2.421 | 83% | 0.92 |
| shift x 3 | 2.517 | 66% | 0.85 |
| shift given to core layers 0-5 only | 2.812 | 13% | 0.19 |
| shift given to core layers 6-11 only | 2.396 | 88% | 0.90 |
| gates from the shifted run, message unshifted | 2.540 | 62% | 0.51 |
| message shifted, gates from the unshifted run | 2.552 | 60% | 0.39 |
| shift on its largest coordinate (2027) only | 2.884 | 0% | 0.18 |
| shift on its five largest coordinates only | 2.849 | 6% | 0.19 |
| shift without coordinate 2027 | 2.388 | 89% | 0.91 |

- **Graded, then saturating.** The effect rises steeply between a quarter and three quarters of the measured vector, is flat from 1 to 1.5, and falls off beyond 2. Reversing the vector makes the 2-pass model worse than leaving it alone.
- **It acts in the second half of the core.** Core layers 6-11 (model layers 12-17) alone give the full effect; core layers 0-5 give 13%.
- **Through both the gates and the message.** Either route alone gives about 60%; together 89%. With the shift the gates let more of the message in (mean absolute gain 0.623 to 0.678) and keep more of the layer's own input (mean absolute forget 0.632 to 0.582).
- **It is a distributed direction, not one coordinate.** Coordinate 2027 is the largest entry of the shift but holds only 8% of its squared norm (the top eight hold 33%), and shifting it alone does nothing.
- **Goodfire's coordinate reproduces, as a marker of the result.** Coordinate 2027 averages +32.6 in bank 1's end-of-pass slot (they report +32.4), +30.0 in bank 2's, and -6.3 in the normed pass-3 end state. It flips when a pass ends in final mode; it is not what tells the pass to do so.
- The gate recorder was checked first: recording alone changes the logits by 0, and all 48 gates (12 layers x 4) are seen.

Limits: 30 passages, one dataset, and the gate/message split is an activation patch (gates recorded in one run and replayed in another), so the two routes are not independent quantities and need not add up.

## 2026-12-19, Inkling 2 Mini: the pass-counter result on chat-formatted text

Command: `python scripts/inkling_pass_counter.py --data gsm8k_chat --calib 30 --eval 60 --out runs/inkling_pass_counter_gsm8k_chat.json`

Same model and method as the entry below. Data: GSM8K test questions with their reference solutions in the model's chat format; the mean shift is measured on 30 problems (5,182 tokens) and the numbers are on 60 others (11,054 tokens, loss on the assistant's answer only). 822 s. New column: KL from the full model's next-token distribution to the condition's, which asks "does this behave like the 3-pass model" without leaning on the reference text.

| Condition | Loss | KL(full model, condition) |
| --- | --- | --- |
| Stop after pass 1 | 1.908 | 0.970 |
| Stop after pass 2 | 1.593 | 0.616 |
| Full model (3 passes) | 1.408 | 0 |
| 2 passes, mean shift added | 1.350 | 0.086 |
| same, end-of-pass slot only | 1.343 | 0.084 |
| 2 passes, random vector of the same norm | 1.577 | 0.557 |
| 3 passes, mean shift removed | 1.480 | 0.413 |
| 4 passes | 1.656 | 0.693 |
| 5 passes | 1.522 | 0.400 |
| 2 passes, every token reads the average bank 2 | 2.425 | 1.338 |
| 2 passes, every token reads the average bank 1 | 2.545 | 1.771 |

- The result holds. The constant vector takes the 2-pass model from KL 0.616 to 0.086 from the 3-pass model, an 86% reduction; a random vector gives 10%. The steered pass ends at cosine 0.89 with the real pass-3 end state (0.12 without the vector).
- On loss the steered 2-pass model is slightly better than the real 3-pass model here (1.350 against 1.408). Reference solutions are not what the model itself would write (it opens with a thinking block), so loss against them is a loose yardstick; the KL column is the one to read. Not investigated further.
- The vector looks the same as on WikiText: norm 8.9 on the end-of-pass slot (9.2 there), 27% of the squared bank-1-to-bank-2 difference (27% there), cosine between bank 1 and bank 2 of 0.936 (0.931 there). Whether the two vectors are the same direction has not been checked directly.
- A first attempt at this run (90 held-out problems, no KL column) was stopped at 10 problems and restarted with the KL column; its partial log is `runs/inkling_pass_counter_gsm8k_chat.partial_no_kl.log`.

## 2026-12-19, Inkling 2 Mini: is there a pass counter in the message bank?

Command: `python scripts/inkling_pass_counter.py --calib 20 --eval 40 --out runs/inkling_pass_counter.json`

Model `thinkingmachines/Inkling-2-Mini` (official checkpoint, native NVFP4/MXFP8 experts, via mlx-vlm), 3 passes unless stated. Data: WikiText-103 test paragraphs, first 256 tokens each; the mean shift is measured on 20 passages (4,214 tokens) and every number below is on 40 other passages (8,318 tokens). Loss is next-token cross-entropy in nats, first four positions skipped. The model is a chat model reading plain prose, so only differences between rows mean anything.

Question: the same weights compute every pass, and a pass sees only the prelude state and the bank left by the previous pass. Pass 2 reads bank 1, pass 3 reads bank 2. What in bank 2 makes pass 3 so much better than pass 2?

"Mean shift" is the average over tokens of (bank 2 minus bank 1): one constant vector per bank slot. Its norm is 9.2 on the end-of-pass slot (bank vectors have norm 48), and it accounts for 27% of the squared size of the bank-1-to-bank-2 difference on that slot (14% on the mid-pass slot).

| Condition | Loss |
| --- | --- |
| Stop after pass 1 | 3.133 |
| Stop after pass 2 | 2.850 |
| Full model (3 passes) | 2.320 |
| 2 passes, mean shift added to the bank pass 2 reads | 2.380 |
| same, shift added to the end-of-pass slot only | 2.380 |
| 2 passes, random vector of the same norm added | 2.856 |
| 3 passes, mean shift removed from the bank pass 3 reads | 2.571 |
| 4 passes | 2.659 |
| 5 passes | 2.578 |
| 2 passes, every token reads the average bank 2 (no token-specific content) | 3.574 |
| 2 passes, every token reads the average bank 1 | 4.009 |

- Adding one constant vector recovers 89% of the gain from pass 2 to pass 3 without running a third pass. A random vector of the same size recovers nothing (-1%).
- It also flips where the pass ends up. Cosine of the pass-end state with the real pass-3 end state: 0.18 for an ordinary pass 2, 0.91 with the shift added.
- Removing the vector from the 3-pass model loses 47% of that gain and moves the pass-3 end state back towards the pass-2 one (cosine 0.95 with pass 2's end, 0.32 with pass 3's).
- Past the training depth the model gets worse, not better: 4 passes 2.659, 5 passes 2.578. Pass 4 ends near where pass 2 does (cosine 0.85), not where pass 3 does (0.41).
- The vector is not helpful by itself. A bank with no token-specific content is worse than no messages at all (3.574 and 4.009 against 3.133 for one pass). The switch works only on top of the real per-token messages from pass 1. These two rows were first meant as "one pass, read out in final mode"; they are not a valid version of that, and a derived "gain per pass" block was removed from the results file.
- The run was repeated once with the two extra rows; all other numbers were identical to the first run.

Reading: on this text the third pass is mostly a mode switch ("this is the final pass, write the output representation") signalled by a constant direction in the bank, and only about a tenth of its benefit is further computation.

Limits: 40 passages of plain prose into a chat model (the entry above repeats it on chat-formatted text), one seed for the random control, and "pass counter" is an interpretation of a constant vector that may also carry other token-independent content. Not yet tried: the base checkpoint, the variable-loop checkpoint.

Prior work, checked the same day:

- The restart-plus-message design is documented by Thinking Machines (thinkingmachines.ai/news/inkling-2-mini): "Every pass starts with the output of the prelude", the previous pass's output is "the message", merged through a learned gate that "initially blocks the entire message". The post says nothing about passes having different roles.
- Goodfire's early write-up (goodfire.com/research/interpreting-inkling-2-mini, 20 Nov 2026; weights analysis and lenses, no interventions) reports that coordinate 2027 of the state leaving the core carries 46% of its squared norm, is strongly positive after passes 1 and 2, and strongly negative after pass 3, "presumably because the model does not expect any future loops". That single sign flip is probably most of the 0.18 cosine between the pass-2 and pass-3 end states measured here. What is new here is the causal test on the message. Whether the constant vector acts through that coordinate is the next thing to check (`scripts/inkling_mode_switch.py`).
- NDIF runs a "Looped Lens Challenge" on this model (ndif.us/looped-lens-challenge).

## 2026-12-19, Inkling 2 Mini: first look at the message channel

Command: `python scripts/inkling_first_look.py --n 60 --tokens 256 --out runs/inkling_first_look.json`

Same model. Data: 60 WikiText-103 test paragraphs, 12,612 tokens. 365 s.

Checks on the traced forward pass (`looped_interp/inkling_mlx.py`), all exact:

- Traced logits against the model's own: maximum difference 0.0.
- Messages switched off against a one-pass model: 0.0. With messages off, all three pass-end states are identical.
- Readout after pass 1 against a one-pass model: 0.0.
- Gradients do not work: `[Primitive::vjp] Not implemented for CustomKernel.` The MLX route is forward-only.

| Condition | Loss |
| --- | --- |
| Stop after pass 1 (the same as messages off) | 3.163 |
| Stop after pass 2 | 2.882 |
| Full model | 2.332 |
| Every token reads its left neighbour's bank | 3.057 |
| Both bank slots hold the mid-pass state | 3.136 |
| Both bank slots hold the end-of-pass state | 2.384 |

- Looping is worth 0.83 nats here; 0.55 of it arrives in the third pass.
- The end-of-pass state carries nearly all of the message. The mid-pass slot adds 0.05 nats.
- Messages are token-specific: reading a neighbour's bank loses 0.73 of the 0.83 nats.
- Top-1 token after pass 1 equals the final one at 58% of positions, after pass 2 at 67%; 54% are decided at pass 1 and never change. KL(final, pass 1) 0.88, KL(final, pass 2) 0.59.
- Pass-end states: cosine 0.93 between passes 1 and 2, 0.18 between passes 2 and 3, 0.10 between 1 and 3. Norms: prelude 406, pass ends 211 / 219 / 206.
- The learned message queries put most of their weight on the end-of-pass slot: on average 89% (attention query), 82% (key), 80% (value), 85% (MLP input) for pass 2, with the middle of the core at about 100% and the attention-value message in the third core layer as low as 24% (pass 3).

## 2026-12-19, Inkling 2 Mini: does it run on this Mac?

Command: `python scripts/inkling_mlx_probe.py --lengths 64,512 --batch 4`

Yes, through MLX. The official 19.5 GB checkpoint loads unconverted with released mlx-vlm 0.8.5.

| Measure | Value |
| --- | --- |
| Load time | 6.5 s |
| MLX memory after load | 18.2 GB |
| Peak, 1 x 512 tokens with states captured | 20.9 GB |
| Peak, 4 x 512 tokens | 22.4 GB |
| Peak while generating (mlx-vlm's figure) | 24.1 GB |
| Full-sequence forward, 1 x 512 | 335 tokens/s |
| Full-sequence forward, 4 x 512 | 433 tokens/s |
| Generation | 15.6 tokens/s |

Later scripts peak at 29 GB when several forward passes are evaluated together.

What does not work here:

- PyTorch. `Inkling2LoopDequantizeExperts` in transformers 5.27.1 expands the NVFP4 and MXFP8 expert weights to bfloat16 on load ("temporary ... until these formats can be loaded quantized"): 26.39B parameters x 2 bytes = 52.8 GB, more than this machine has.
- Released mlx-lm 0.32.2 has no Inkling 2 model (draft pull request ml-explore/mlx-lm#2086 only).
- mlx-vlm rejects `TML-d24-varloop-research` in a config check (`not loop.is_varloop`). The Transformers reference treats that checkpoint identically apart from the pass count, so this is probably a small patch. Untested.

Architecture, read from both implementations and confirmed on the weights (the state entering all three passes is identical): every pass restarts from the prelude output, and a pass hands the next one only a bank of two RMS-normed vectors per token (mid-pass and end-of-pass state), read by four learned queries per core layer and blended in by rank-64 gates. The docstring of `inkling_mlx.py` has the details. `inkling.py` assumed a carried residual and is wrong about the interface; `capture_layer_ids` at visits 18 and 30 returns the reset prelude state, not a pass end.

Modal prices read from modal.com/pricing on this date, for the PyTorch route (needs an 80 GB card because of the 52.8 GB dequantised weights): A100 80 GB $2.69/h, RTX PRO 6000 $3.39/h, H100 $4.29/h, H200 $4.99/h, B200 $7.49/h; L40S (48 GB, $1.99/h) is too small. CPU $0.047 per core-hour and memory $0.008 per GiB-hour are billed on top.

## 2026-12-19, Ouro-1.4B: decision iteration, smoke test only

Command: `python scripts/decision_iteration.py --set gsm8k --n 8 --loops 6 --max-new-tokens 64`

Model `ByteDance/Ouro-1.4B`, 6 loops (training depth is 4; Olszowiec et al. run 6), float32, chat template, greedy decoding. Data: 8 GSM8K test questions (seed 0), 512 answer tokens and 575 prompt tokens.

| Measure | Here (8 prompts) | Olszowiec et al., Table 4 |
| --- | --- | --- |
| Answer tokens decided at loop 1 | 84.4% | 85% (GSM8K) |
| Loop by which 90% of answer tokens are decided | 2 | 2 (GSM8K) |
| Prompt tokens decided at loop 1 | 64.4% | 66% (mean over their sets) |

Agrees, on a sample far too small to call a reproduction. The 100-prompt run is the entry "decision iteration reproduced on GSM8K" above.

Protocol points the handoff had wrong: the published number is for **generated** answer tokens at **6** loops, read in one pass over prompt plus answer. `cli lens` on prompts at 4 loops measures something else (it gave 54% on 80 prompt tokens). Without the chat template the model writes nothing (`\n<|im_end|>`), so the paper must have used it. The paper does not give the answer length, the GSM8K draw or the arithmetic operands.

## 2026-12-19, Ouro-1.4B: loop repair, sanity check only

Command: `python -m looped_interp.cli causal --model ouro --text-file <one 133-token passage>`

4 loops, float32. A direction is projected out of one loop's output; persistence is the paper's Equation 3 on post-norm states.

| Direction | Persistence after the next loop (edit at loop 1 / 2 / 3) | Li et al., Table 2 |
| --- | --- | --- |
| Random | 0.019 / 0.023 / 0.025 | random direction, loop 1: 0.03 |
| Top principal direction of loop-1 states | 0.149 / 0.029 / 0.021 | concept features: 0.23 / -0.03 / -0.04 |

Same pattern as the paper, but not the paper's experiment: one passage, a projection instead of an added vector, and no SAE features. The superadditivity ratio from `cli causal` (0.43 for the top principal direction, 1.36 random) uses KL over all positions and is not comparable with the paper's 3.4.

## 2026-12-19, Ouro-1.4B: first load

Command: `PYTORCH_ENABLE_MPS_FALLBACK=1 python -m looped_interp.cli lens --model ouro`

- First attempt failed inside Ouro's own code: `AttributeError: property 'key_cache' of 'UniversalTransformerCache' object has no setter`. On transformers 4.54.1, the version the model card recommends, `Cache.key_cache` is a read-only property. Fixes in `load_ouro`: analysis forwards run with `use_cache=False`, and `_patch_ouro_cache` makes the cache usable for generation. Cached greedy decoding then returns the same tokens as uncached decoding (3 GSM8K prompts, 40 tokens, 6 loops) at 4.9 tokens/s against 0.37 s per token uncached.
- `verify_handle` passes with its tolerance unchanged: the 24-layer list runs 4 times, and `lm_head(norm(last loop output))` equals the model's logits.
- New third check: each loop starts from `norm(previous loop's output)`, to 1.9e-6. Ouro applies its final norm after every loop and the next loop reads the normed state, so the tap's loop ends are pre-norm. `handle.state()` gives the post-norm state. This matches Li et al.'s h_k = N(C(h_{k-1})) and U_k = C(h_{k-1}) - h_{k-1}.
- The exit gate only chooses which loop's state is read out; all loops always run. At threshold 1.0 every one of 133 tokens was read from the last loop in all three number formats (largest gate probability 0.69).

Number formats, against float32 on the same 133 tokens:

| Format | Top-1 agreement per loop | Relative state error | KL to float32 |
| --- | --- | --- | --- |
| float16 | 100% | 0.2% | about 1e-5 |
| bfloat16 (the checkpoint's own) | 97.0 to 100% | 1.0 to 1.6% | 2e-4 to 5e-4 |

Everything runs in float32 from here (5.7 GB).

Lens on the six built-in prompts (80 tokens, 4 loops; prompt positions, so not the published quantity): decided at loop 1/2/3/4: 54% / 25% / 7.5% / 14%; KL(final, loop) 2.29 / 0.79 / 0.25 / 0; relative step size 0.58 / 0.48 / 0.28.
