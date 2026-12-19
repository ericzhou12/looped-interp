# looped-interp

Interpretability experiments on looped (recurrent-depth) language models. Read `HANDOFF.md` before doing anything; it has the current state, what is unverified, and the task list.

## Rules for this repo

- Run `pytest` before every commit. It uses a toy model and takes under a minute.
- Never present toy-model numbers as findings about real models. Label them "toy" wherever they are written down.
- Record every real-model run in `docs/MAC_LOG.md`: command, model, loop count, data, numbers, date. `docs/LOG.md` is the earlier cloud session's log; leave it as a record.
- `git pull --rebase` before pushing.
- Model weights stay in the Hugging Face cache, never in the repo.
- Ouro and Inkling need different Transformers versions. Keep one virtual environment per model (`.venv-ouro`, `.venv-inkling`).
- If a number disagrees with a paper, say so in the log and investigate before moving on. Do not tune until it matches.
