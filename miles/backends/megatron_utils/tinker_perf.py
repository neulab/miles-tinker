"""MFU bookkeeping for the Tinker executors.

One optim window = every forward_backward unit since the previous optim_step
plus the step itself. Units time their forward/backward under the
``actor_train`` timer and record the unit's sequence lengths here; optim_step
drains both into the native ``perf/actor_train_*`` metrics. The driver reads
the first worker's metrics.
"""

import functools
import logging
from argparse import Namespace
from collections.abc import Iterable
from dataclasses import replace

import torch.distributed as dist

from miles.utils.args.configs.tinker import is_tinker_critic
from miles.utils.device_flops import local_peak_bf16_tflops
from miles.utils.flops_utils import ModelFlops, model_flops_from_hf_config
from miles.utils.hf_utils.config import load_hf_config
from miles.utils.timer import Timer

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=4)
def _cached_model_flops(hf_checkpoint: str) -> ModelFlops | None:
    try:
        return model_flops_from_hf_config(load_hf_config(hf_checkpoint))
    except Exception as error:
        logger.warning("MFU will not be reported, HF config %r could not be sized: %r", hf_checkpoint, error)
        return None


def fwd_tflops_per_gpu(seq_lens: Iterable[int], args: Namespace, world_size: int) -> float:
    hf_checkpoint = getattr(args, "hf_checkpoint", None)
    if not hf_checkpoint:
        return 0.0
    model_flops = _cached_model_flops(str(hf_checkpoint))
    if model_flops is None:
        return 0.0
    if is_tinker_critic(args):
        # Head-only uses a 1x multiplier, so include the weight gradient here alongside the projection.
        factor = 4 if args.tinker_critic_head_only else 2
        model_flops = replace(model_flops, lm_head=factor * args.backend.hidden_size * args.tinker_critic_num_bins)
    return model_flops.fwd_flops(seq_lens) / max(world_size, 1) / 1e12

ACTOR_TRAIN_TIMER = "actor_train"

_window_seq_lens: list[int] = []
_window_num_units = 0


def note_unit(seq_lens: Iterable[int]) -> None:
    """Record one trained unit's (padded, batch-global) sequence lengths."""
    global _window_num_units
    _window_seq_lens.extend(int(length) for length in seq_lens)
    _window_num_units += 1


def pop_window() -> tuple[list[int], int]:
    global _window_seq_lens, _window_num_units
    seq_lens, _window_seq_lens = _window_seq_lens, []
    num_units, _window_num_units = _window_num_units, 0
    return seq_lens, num_units


def perf_metrics(
    *,
    actor_train_time: float,
    total_fwd_tflops: float,
    num_tokens: int,
    peak_tflops: float | None,
    head_only: bool = False,
) -> dict[str, float]:
    """The native actor_train perf formulas over one optim window."""
    if actor_train_time <= 0:
        return {}
    multiplier = 1 if head_only else 3
    tflops = multiplier * total_fwd_tflops / actor_train_time
    metrics = {
        "actor_train_time": actor_train_time,
        "actor_train_tflops": tflops,
        "actor_train_tok_per_s": num_tokens / actor_train_time,
    }
    if peak_tflops:
        metrics["actor_train_mfu"] = tflops / peak_tflops
    return metrics


def pop_optim_window_metrics(args: Namespace) -> dict[str, float]:
    """Drain the actor_train timer and the window's units into perf metrics.
    ``num_tokens``/``num_datums`` count padded rows; the driver overwrites
    them with the exact per-slot counts."""
    timer_instance = Timer()
    actor_train_time = timer_instance.log_dict().get(ACTOR_TRAIN_TIMER, 0.0)
    timer_instance.reset(ACTOR_TRAIN_TIMER)
    seq_lens, num_units = pop_window()
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    total_fwd_tflops = fwd_tflops_per_gpu(seq_lens, args, world_size) if seq_lens else 0.0
    peak_tflops = getattr(args, "mfu_peak_tflops", None) or local_peak_bf16_tflops()
    metrics = perf_metrics(
        actor_train_time=actor_train_time,
        total_fwd_tflops=total_fwd_tflops,
        num_tokens=sum(seq_lens),
        peak_tflops=peak_tflops,
        head_only=is_tinker_critic(args) and args.tinker_critic_head_only,
    )
    return {**metrics, "num_tokens": sum(seq_lens), "num_datums": len(seq_lens), "num_units": num_units}
