"""Record and edit the residual state at every loop boundary.

A looped model calls the same list of layers several times per forward pass.
We do not rely on any model-specific API for that. Instead we count calls:

* a pre-hook on the first looped layer sees the state at the START of each loop
* a hook on the last looped layer sees the state at the END of each loop

The n-th call within one forward pass is loop n. This works for any model whose
looped block is an ordered list of modules, which is why the same code runs on
the toy model in the tests and on Ouro.

Call ``tap.reset()`` before every forward pass (``tap.run`` does it for you).
During cached generation each new token is its own forward pass, so reset per
token if you tap ``generate``.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch
from torch import nn

# edit_fn(loop_index, state) -> new state, or None to leave it unchanged.
EditFn = Callable[[int, torch.Tensor], Optional[torch.Tensor]]
# update_fn(loop_index, update) -> new update, or None. The update is what the loop
# added to its input: loop output minus loop input (U_k in Li et al.).
UpdateFn = Callable[[int, torch.Tensor], Optional[torch.Tensor]]


def _first_tensor(x):
    return x[0] if isinstance(x, (tuple, list)) else x


class LoopTap:
    """Capture loop-start and loop-end states, and optionally edit loop ends.

    Parameters
    ----------
    layers:
        The looped block, in order (e.g. ``model.model.layers``).
    edit_fn:
        Called at the end of every loop with ``(loop_index, state)``. Return a
        tensor to replace the state that the next loop (or the output head)
        will read. Loop indices start at 0.
    store:
        Keep the captured states. Turn off when you only want to edit.
    update_fn:
        Called at the end of every loop with ``(loop_index, update)``, where the
        update is the loop's output minus its input. Return a tensor to replace the
        update (the loop's output becomes input + new update). Runs before ``edit_fn``.
        Use it to splice in SAE reconstructions or to remove features from an update.
    """

    def __init__(self, layers, edit_fn: Optional[EditFn] = None, store: bool = True,
                 update_fn: Optional[UpdateFn] = None):
        self.layers = list(layers)
        self.edit_fn = edit_fn
        self.update_fn = update_fn
        self.store = store
        self._cur_start = None
        self.starts: list[torch.Tensor] = []
        self.ends: list[torch.Tensor] = []
        self._n_end = 0
        self._handles = []

    # -- hook plumbing -----------------------------------------------------
    def _pre(self, module, args, kwargs):
        x = args[0] if args else kwargs.get("hidden_states")
        self._cur_start = x
        if self.store:
            self.starts.append(x.detach())

    def _post(self, module, args, output):
        idx = self._n_end
        self._n_end += 1
        state = _first_tensor(output)
        new = None
        if self.update_fn is not None:
            new_update = self.update_fn(idx, state - self._cur_start)
            if new_update is not None:
                new = state = self._cur_start + new_update.to(state.dtype)
        if self.edit_fn is not None:
            edited = self.edit_fn(idx, state)
            if edited is not None:
                new = state = edited
        if self.store:
            # Stored AFTER the edit: this is what the next loop actually reads.
            self.ends.append(state.detach())
        if new is None:
            return None
        if isinstance(output, tuple):
            return (new,) + tuple(output[1:])
        if isinstance(output, list):
            return [new] + list(output[1:])
        return new

    def __enter__(self):
        self.reset()
        self._handles = [
            self.layers[0].register_forward_pre_hook(self._pre, with_kwargs=True),
            self.layers[-1].register_forward_hook(self._post),
        ]
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles = []

    # -- public API --------------------------------------------------------
    def reset(self):
        self.starts, self.ends, self._n_end = [], [], 0

    @property
    def n_loops(self) -> int:
        return len(self.ends)

    def stacked_ends(self) -> torch.Tensor:
        """[n_loops, batch, seq, d_model]"""
        return torch.stack(self.ends)

    def stacked_updates(self) -> torch.Tensor:
        """What each loop added to the state: end_t - start_t."""
        if len(self.starts) != len(self.ends):
            raise RuntimeError(
                f"saw {len(self.starts)} loop starts but {len(self.ends)} loop ends; "
                "is the layer list really the looped block?"
            )
        return torch.stack([e - s for s, e in zip(self.starts, self.ends)])

    @staticmethod
    @torch.no_grad()
    def run(handle, input_ids, edit_fn: Optional[EditFn] = None, update_fn: Optional[UpdateFn] = None,
            store: bool = True, **fwd):
        """One forward pass. Returns ``(logits, tap)`` with the states filled in."""
        with LoopTap(handle.layers, edit_fn=edit_fn, update_fn=update_fn, store=store) as tap:
            out = handle.model(input_ids, **fwd)
        logits = out.logits if hasattr(out, "logits") else out
        return logits, tap


def project_out(direction: torch.Tensor):
    """Edit that removes one direction from the state."""
    d = direction / direction.norm()

    def _edit(state: torch.Tensor) -> torch.Tensor:
        dd = d.to(state.dtype).to(state.device)
        return state - (state @ dd).unsqueeze(-1) * dd

    return _edit


def at_loops(loops, edit: Callable[[torch.Tensor], torch.Tensor]) -> EditFn:
    """Apply ``edit`` only at the given loop indices (``"all"`` for every loop)."""

    def _fn(idx: int, state: torch.Tensor):
        if loops == "all" or idx in loops:
            return edit(state)
        return None

    return _fn
