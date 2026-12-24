"""Tinker full fine-tuning executor on top of TorchTitan's TitanTrainer.

Design invariants:
- Gradient accumulation across Tinker ``forward_backward`` units: unlike native
  RL training (which zeroes gradients every step), gradients stay accumulated
  across multiple ``forward_backward`` calls until ``optim_step`` or
  ``discard_grads`` clears them.
- Exact datum-sum loss scaling: ``loss_function(..., apply_megatron_loss_scaling=False)``
  multiplies the Tinker datum sum by ``intra_dp.size`` (``dp_replicate * dp_shard``),
  and ``TitanTrainer.configure_loss_reduction()`` sets ``grad_scale = 1 / (dp_replicate * dp_shard * cp)``.
  Combined with FSDP2 SUM gradient reduction and ``all_gather_single_autograd`` over CP,
  every rank computes the exact datum sum across all parallelism layouts.
- Per-step ``AdamParams`` + ``row_norm_projection`` (required by Inkling-2-Mini):
  Tinker sends optimizer hyperparameters on each ``optim_step``; gradients are
  clipped and checked for finiteness BEFORE stepping so non-finite windows are
  vetoed cleanly instead of corrupting weights.
"""

from argparse import Namespace
from collections.abc import Iterator
from contextlib import nullcontext
from functools import partial
import inspect
import json
import logging
import math
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from miles.backends.megatron_utils import tinker_perf
from miles.backends.training_utils.checkpoint.adapter.adapter_state import is_rank0
from miles.backends.training_utils.checkpoint.adapter.commit import UncommittedAdapterDir, write_adapter_dir
from miles.backends.training_utils.data.rollout import get_batch, get_data_iterator
from miles.backends.training_utils.loss.hub import fused_lm_head
from miles.backends.training_utils.loss.objective import loss_function
from miles.backends.training_utils.replay import routing_replay
from miles.backends.training_utils.tinker_numerics import finite_per_datum_reports
from miles.tinker.core.utils import FULL_CHECKPOINT_META_FILENAME
from miles.utils.timer import Timer, timer

logger = logging.getLogger(__name__)

TINKER_TRAIN_KEYS = [
    "tokens",
    "loss_masks",
    "multimodal_train_inputs",
    "total_lengths",
    "response_lengths",
    "max_seq_lens",
    "log_probs",
    "advantages",
    "returns",
    "ref_log_probs",
    "rollout_log_probs",
    "rollout_topk_token_ids",
    "rollout_topk_lengths",
    "rollout_topk_log_probs",
    "loss_weights",
    "target_tokens",
    "sample_indices",
]
SAMPLING_MASK_KEYS = ["rollout_sampling_mask_ids", "rollout_sampling_mask_offsets"]
DCP_SUBDIR = "dcp"

_state: dict[str, Any] = {
    "dirty": False,  # failed or non-finite unit in the current window -> optim_step vetoes
    "pristine": True,  # weights match the startup HF checkpoint -> reset_to_base is a no-op
    "num_updates": 0,
}


def reset_executor_state() -> None:
    """Reset module state (used by unit tests)."""
    _state["dirty"] = False
    _state["pristine"] = True
    _state["num_updates"] = 0


def _fetch_batches(
    args: Namespace,
    data_iterator,
    num_microbatches: int,
    keys: list[str],
    loss_fn: str,
    loss_fn_config: dict,
) -> Iterator[dict]:
    for _ in range(num_microbatches):
        batch = get_batch(
            data_iterator,
            keys,
            args.data_pad_size_multiplier,
            args.qkv_format,
            get_position_ids=True,
        )
        batch["loss_fn"] = loss_fn
        batch["loss_fn_config"] = loss_fn_config
        yield batch


def _tinker_loss_closure(
    args: Namespace,
    num_microbatches: int,
    forward_only: bool,
    logits: torch.Tensor,
    batch: dict,
):
    loss, _num_tokens, log_dict = loss_function(
        args,
        batch,
        num_microbatches,
        logits,
        apply_megatron_loss_scaling=False,
    )
    if forward_only:
        return log_dict
    return loss, log_dict


def _extract_metrics(losses_reduced: list[dict]) -> tuple[dict[str, float], list[dict]]:
    per_datum: list[dict] = []
    totals: dict[str, float] = {}
    for entry in losses_reduced:
        if "per_datum" in entry and entry["per_datum"]:
            per_datum.extend(entry["per_datum"])
        keys = entry.get("keys") or []
        values = entry.get("values")
        if keys and values is not None:
            # values[0] is sample/token count; values[1:] correspond to keys
            vals = values.detach().cpu().tolist() if isinstance(values, torch.Tensor) else list(values)
            for key, val in zip(keys, vals[1:], strict=False):
                totals[key] = totals.get(key, 0.0) + float(val)
    return totals, per_datum


def forward_backward(
    args: Namespace,
    batch_id: int,
    trainer,
    rollout_data: dict,
    *,
    forward_only: bool = False,
    output_store=None,
    max_samples_per_microbatch: int | None = None,
) -> dict:
    """Run one Tinker work unit through TorchTitan (accumulating grads when ``not forward_only``)."""
    loss_fn = rollout_data.get("loss_fn")
    loss_fn_config = rollout_data.get("loss_fn_config") or {}
    assert loss_fn is not None, "Tinker rollout_data must specify loss_fn"

    data_iterators, num_microbatches = get_data_iterator(
        args,
        trainer.model_parts,
        rollout_data,
        max_samples_per_microbatch=max_samples_per_microbatch,
    )
    assert len(num_microbatches) == 1, f"expected 1 Tinker unit step, got {len(num_microbatches)}"
    n_mbs = num_microbatches[0]
    data_iterator = data_iterators[0]
    data_iterator.reset()

    keys = TINKER_TRAIN_KEYS + SAMPLING_MASK_KEYS if getattr(args, "use_sampling_support_replay", False) else TINKER_TRAIN_KEYS
    use_r3 = bool(getattr(args, "use_rollout_routing_replay", False)) and "rollout_routed_experts" in rollout_data

    if use_r3:
        routing_replay.attach(
            args,
            data_iterators,
            num_microbatches,
            rollout_data,
            output_store=output_store,
            align=getattr(trainer, "align_token_side_channel", None),
        )
        stage = routing_replay.REPLAY_FORWARD if forward_only else routing_replay.REPLAY_BACKWARD
    else:
        stage = routing_replay.FALLTHROUGH

    for part in trainer.model_parts:
        part.eval() if forward_only else part.train()

    batches = _fetch_batches(args, data_iterator, n_mbs, keys, loss_fn, loss_fn_config)
    closure = partial(_tinker_loss_closure, args, n_mbs, forward_only)
    seq_lens = [int(length) for length in rollout_data.get("total_lengths") or []]

    try:
        with (
            routing_replay.stage(stage),
            fused_lm_head.maybe_activate(args, trainer.model_parts),
            timer(tinker_perf.ACTOR_TRAIN_TIMER) if not forward_only else nullcontext(),
        ):
            if forward_only:
                with torch.no_grad():
                    losses_reduced = trainer.run_forward(batches, closure)
            else:
                _state["pristine"] = False
                losses_reduced = trainer.run_forward_backward(batches, closure)
    except Exception:
        if not forward_only:
            _state["dirty"] = True
        raise
    finally:
        if use_r3:
            routing_replay.reset()

    metrics, per_datum = _extract_metrics(losses_reduced)
    per_datum_outputs, nonfinite_diagnostics = finite_per_datum_reports(per_datum)
    if nonfinite_diagnostics:
        if not forward_only:
            _state["dirty"] = True
        logger.warning(
            "batch %s (%s): non-finite per-datum outputs detected (%s); %s",
            batch_id,
            "forward_only" if forward_only else "forward_backward",
            nonfinite_diagnostics,
            "optim_step will veto" if not forward_only else "reported",
        )
    if not forward_only:
        tinker_perf.note_unit(seq_lens or Timer().seq_lens)
    return {"metrics": metrics, "per_datum": per_datum_outputs}


def _apply_adam_params(optimizers, adam_params: dict) -> None:
    lr = float(adam_params["learning_rate"])
    beta1 = float(adam_params["beta1"])
    beta2 = float(adam_params["beta2"])
    eps = float(adam_params["eps"])
    weight_decay = float(adam_params["weight_decay"])
    opt_list = getattr(optimizers, "optimizers", optimizers)
    for opt in opt_list:
        for group in opt.param_groups:
            group["lr"] = lr
            if "betas" in group:
                group["betas"] = (beta1, beta2)
            if "eps" in group:
                group["eps"] = eps
            if "weight_decay" in group:
                group["weight_decay"] = weight_decay


def _clip_grad_norm(trainer, max_norm: float) -> float:
    params = [p for part in trainer.model_parts for p in part.parameters() if p.grad is not None]
    if not params:
        return 0.0
    effective_max = max_norm if max_norm > 0.0 else float("inf")
    clip_fn = None
    try:
        from torchtitan.distributed.utils import clip_grad_norm_ as titan_clip_grad_norm_

        clip_fn = titan_clip_grad_norm_
    except ImportError:
        clip_fn = None

    if clip_fn is not None and hasattr(trainer, "parallelism"):
        pp_mesh = trainer.parallelism.get_optional_mesh("pp") if trainer.parallelism.pp_enabled else None
        clip_kwargs: dict[str, Any] = {"foreach": True, "pp_mesh": pp_mesh}
        if "ep_enabled" in inspect.signature(clip_fn).parameters:
            clip_kwargs["ep_enabled"] = bool(getattr(trainer.parallelism, "ep_enabled", False))
        norm_tensor = clip_fn(params, effective_max, **clip_kwargs)
    else:
        norm_tensor = torch.nn.utils.clip_grad_norm_(params, effective_max)
    if hasattr(norm_tensor, "full_tensor"):
        norm_tensor = norm_tensor.full_tensor()
    norm_val = float(norm_tensor.item())
    if dist.is_initialized():
        # Agree across all ranks whether the gradient norm is finite so veto decisions never diverge.
        finite_flag = torch.tensor(
            1 if math.isfinite(norm_val) else 0,
            dtype=torch.int32,
            device=norm_tensor.device if isinstance(norm_tensor, torch.Tensor) else None,
        )
        dist.all_reduce(finite_flag, op=dist.ReduceOp.MIN)
        if int(finite_flag.item()) == 0:
            return float("nan")
    return norm_val


def _project_row_norms(trainer) -> None:
    if getattr(getattr(trainer, "config", None), "row_norm_projection", False):
        for part in trainer.model_parts:
            part.project_row_norms()


def optim_step(args: Namespace, trainer, adam_params: dict) -> dict:
    """Apply Tinker AdamParams, clip/check grad norm, step optimizers, and clear accumulated grads."""
    lr = float(adam_params["learning_rate"])
    with timer(tinker_perf.ACTOR_TRAIN_TIMER):
        if _state["dirty"]:
            logger.warning("optim_step: discarding a window with a failed or non-finite forward_backward")
            discard_grads(trainer)
            grad_norm, skipped = 0.0, 1
        else:
            _apply_adam_params(trainer.optimizers, adam_params)
            clip_grad = float(adam_params.get("grad_clip_norm", 0.0) or 0.0)
            grad_norm = _clip_grad_norm(trainer, clip_grad)
            if not math.isfinite(grad_norm):
                logger.warning("optim_step: non-finite gradient norm (%s); step vetoed", grad_norm)
                discard_grads(trainer)
                skipped = 1
            else:
                _project_row_norms(trainer)
                trainer.optimizers.step()
                _project_row_norms(trainer)
                discard_grads(trainer)
                _state["pristine"] = False
                _state["num_updates"] += 1
                skipped = 0
    metrics = {
        "grad_norm": float(grad_norm) if math.isfinite(grad_norm) else 0.0,
        "skipped": int(skipped),
        "lr": lr,
        "num_updates": int(_state["num_updates"]),
    }
    return {**metrics, **tinker_perf.pop_optim_window_metrics(args)}


def discard_grads(trainer) -> None:
    """Zero accumulated gradients and clear the dirty window flag."""
    trainer.zero_grad()
    _state["dirty"] = False


def _is_optimizer_container(optimizers) -> bool:
    return hasattr(optimizers, "state_dict") and not isinstance(optimizers, torch.optim.Optimizer)


def _dcp_state_dict(trainer, *, include_optimizer: bool) -> dict[str, Any]:
    from torch.distributed.checkpoint.state_dict import get_model_state_dict, get_optimizer_state_dict

    state: dict[str, Any] = {
        f"model_{idx}": get_model_state_dict(part) for idx, part in enumerate(trainer.model_parts)
    }
    if include_optimizer:
        if _is_optimizer_container(trainer.optimizers):
            state["optim"] = trainer.optimizers.state_dict()
        else:
            opt_list = list(getattr(trainer.optimizers, "optimizers", trainer.optimizers))
            if len(trainer.model_parts) == 1:
                state["optim_0"] = get_optimizer_state_dict(trainer.model_parts[0], opt_list)
            else:
                for idx, (part, opt) in enumerate(zip(trainer.model_parts, opt_list, strict=True)):
                    state[f"optim_{idx}"] = get_optimizer_state_dict(part, opt)
    return state


def save_state(
    trainer,
    *,
    root: str,
    name: str,
    tenant_digest: str,
    parametrization_fields: dict,
) -> UncommittedAdapterDir:
    """Save full model + optimizer DCP checkpoint and Tinker metadata in an uncommitted adapter dir."""
    import torch.distributed.checkpoint as dcp

    meta = {"train_mode": "full", **parametrization_fields}
    with write_adapter_dir(Path(root), name, tenant_digest=tenant_digest) as written:
        dcp_dir = written.path / DCP_SUBDIR
        dcp.save(_dcp_state_dict(trainer, include_optimizer=True), checkpoint_id=str(dcp_dir))
        if is_rank0():
            (written.path / FULL_CHECKPOINT_META_FILENAME).write_text(json.dumps(meta, indent=2))
    return written


def _clear_optimizer_state(trainer) -> None:
    opt_list = getattr(trainer.optimizers, "optimizers", trainer.optimizers)
    for opt in opt_list:
        opt.state.clear()


def load_state(trainer, path: str, load_optimizer: bool) -> None:
    """Restore full model weights (and optionally optimizer state) from a DCP checkpoint dir."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import set_model_state_dict, set_optimizer_state_dict

    dcp_dir = Path(path) / DCP_SUBDIR
    state = _dcp_state_dict(trainer, include_optimizer=load_optimizer)
    dcp.load(state, checkpoint_id=str(dcp_dir))
    for idx, part in enumerate(trainer.model_parts):
        set_model_state_dict(part, state[f"model_{idx}"])
    if load_optimizer:
        if _is_optimizer_container(trainer.optimizers):
            trainer.optimizers.load_state_dict(state["optim"])
        else:
            opt_list = list(getattr(trainer.optimizers, "optimizers", trainer.optimizers))
            if len(trainer.model_parts) == 1:
                set_optimizer_state_dict(trainer.model_parts[0], opt_list, state["optim_0"])
            else:
                for idx, (part, opt) in enumerate(zip(trainer.model_parts, opt_list, strict=True)):
                    set_optimizer_state_dict(part, opt, state[f"optim_{idx}"])
    else:
        _clear_optimizer_state(trainer)
    discard_grads(trainer)
    _state["pristine"] = False


def reset_to_base(trainer) -> None:
    """Restore the startup HF base weights and clear optimizer state; no-op when already pristine."""
    if _state["pristine"]:
        discard_grads(trainer)
        return
    trainer.engine.load_checkpoint()
    _clear_optimizer_state(trainer)
    discard_grads(trainer)
    _state["pristine"] = True
    _state["num_updates"] = 0
