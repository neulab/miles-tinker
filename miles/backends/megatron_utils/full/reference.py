"""The frozen reference policy behind the Tinker KL penalty (--tinker-kl-coef).

Full fine-tuning serves one set of weights: the rollout engines hold the latest
push, so no sampler can score with the weights training started from. The
reference therefore lives in the trainer. At startup the starting weights are
copied to pinned CPU memory under the "ref" tag (TensorBackuper, the store that
miles' --use-kl-loss keeps its reference in). For every forward_backward unit
the live weights are parked under "actor", the reference is swapped in for one
forward-only pass that scores the unit's tokens, and the live weights come back
before the unit's own forward/backward runs. Gradients are untouched: they live
in the grad buffers, not in the parameters, and the swap happens between passes.

The "actor" copy is refreshed only after the weights changed (an optimizer step
or a checkpoint load), not once per unit: within an optim window every unit sees
the same weights.

The reference is the weights the server built its model from (--hf-checkpoint,
or --load). A Tinker checkpoint loaded later (load_state, resume) changes the
live weights only, never the reference, so a resumed run keeps its KL anchor as
long as the server starts from the base model again.

Ported from neulab/miles-tinker xueqiao/amd-openhands (40e981ec2), with the
pass time accounted for the optim-window metrics.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import torch

REF_TAG = "ref"
ACTOR_TAG = "actor"


class ReferencePolicy:
    """Swap the frozen starting weights in for one scoring pass at a time."""

    def __init__(self, backuper: Any, set_active_tag: Callable[[str], None] | None = None) -> None:
        self._backuper = backuper
        self._set_active_tag = set_active_tag or (lambda _tag: None)
        backuper.backup(REF_TAG)
        self._actor_backup_current = False
        self._window = {"passes": 0, "seconds": 0.0, "swap_seconds": 0.0}

    def weights_changed(self) -> None:
        """The live weights moved (optimizer step, checkpoint load): re-park them before the next swap."""
        self._actor_backup_current = False

    def score(self, compute: Callable[[], Any]) -> Any:
        """Run ``compute`` with the reference weights loaded, then restore the live weights."""
        start = time.perf_counter()
        if not self._actor_backup_current:
            self._backuper.backup(ACTOR_TAG)
            self._actor_backup_current = True
        self._backuper.restore(REF_TAG)
        self._set_active_tag(REF_TAG)
        _sync()
        swapped_in = time.perf_counter()
        computed = swapped_in
        try:
            result = compute()
            _sync()
            computed = time.perf_counter()
            return result
        finally:
            self._backuper.restore(ACTOR_TAG)
            self._set_active_tag(ACTOR_TAG)
            _sync()
            end = time.perf_counter()
            self._window["passes"] += 1
            self._window["seconds"] += end - start
            self._window["swap_seconds"] += (swapped_in - start) + (end - computed)

    def pop_window_metrics(self) -> dict[str, float]:
        """The reference passes since the last call: count, wall seconds, and the part spent swapping weights."""
        window, self._window = self._window, {"passes": 0, "seconds": 0.0, "swap_seconds": 0.0}
        return {
            "kl_ref/passes": float(window["passes"]),
            "kl_ref/time_s": window["seconds"],
            "kl_ref/swap_time_s": window["swap_seconds"],
        }


def _sync() -> None:
    """Weight copies may be asynchronous; synchronize so the pass times are wall times."""
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.synchronize()
