"""Sum Tinker losses over datums without server-side normalization.

Client loss inputs carry normalization; the trainer accumulates raw sums.
The SDK represents custom-loss gradients as `weights = -dL/dlogprob` with `cross_entropy`.
Per-datum outputs are gathered across the CP group; the loss stays a local-shard sum.

Full fine-tuning can add a KL penalty to the starting weights to every loss but cross_entropy
(--tinker-kl-coef, ``_kl_to_reference``).
"""

from argparse import Namespace
from collections.abc import Callable
import os

import torch
import torch.distributed as dist

from miles.backends.training_utils.data.context_parallel import get_local_response_loss_masks, slice_log_prob_with_cp
from miles.backends.training_utils.loss.hub import fused_lm_head
from miles.backends.training_utils.loss.hub.logit_processors import _iter_response_chunks, get_log_probs_and_entropy
from miles.backends.training_utils.loss.hub.math_utils import compute_approx_kl
from miles.backends.training_utils.loss.hub.score_centering import (
    ScoreCenteringInputs,
    score_centering_loss,
    selected_log_probs,
)
from miles.backends.training_utils.parallel import get_parallel_state
from miles.utils.types import RolloutBatch

PPO_DEFAULTS = {"clip_low_threshold": 0.8, "clip_high_threshold": 1.2}
CISPO_DEFAULTS = {"clip_low_threshold": 0.0, "clip_high_threshold": 4.0}
DRO_DEFAULTS = {"beta": 0.05}
SCORE_CENTERING_DEFAULTS = {"score_centering_is": "none", "tis_clip": 2.0, "mis_low": 0.5, "mis_high": 2.0}


def _target_logprobs(args: Namespace, batch: RolloutBatch, logits: torch.Tensor) -> list[torch.Tensor]:
    # Tinker targets are explicit labels: splice them over the response region of the gather sequence
    label_tokens = [
        torch.cat([tokens[: len(tokens) - len(targets)], _as_tensor_like(targets, tokens)])
        for tokens, targets in zip(batch["unconcat_tokens"], batch["target_tokens"], strict=True)
    ]
    outputs = get_log_probs_and_entropy(
        logits,
        args=args,
        unconcat_tokens=label_tokens,
        total_lengths=batch["total_lengths"],
        response_lengths=batch["response_lengths"],
        with_entropy=False,
        max_seq_lens=batch.get("max_seq_lens", None),
    )
    return outputs["log_probs"]


def _as_tensor_like(values, reference: torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(values, dtype=reference.dtype, device=reference.device)


def _local_response_values(args: Namespace, batch: RolloutBatch, values: list) -> list:
    """This rank's zigzag CP shard of each full-length client vector; `rollout_log_probs` arrives pre-sliced."""
    max_seq_lens = batch.get("max_seq_lens", None)
    return [
        slice_log_prob_with_cp(
            value,
            total_length,
            response_length,
            args.qkv_format,
            max_seq_lens[i] if max_seq_lens is not None else None,
        )
        for i, (value, total_length, response_length) in enumerate(
            zip(values, batch["total_lengths"], batch["response_lengths"], strict=True)
        )
    ]


def _local_response_masks(args: Namespace, batch: RolloutBatch, log_probs: list[torch.Tensor]) -> list[torch.Tensor]:
    """This CP rank's slice of each loss mask; a DP-padding datum is all zeros and must not reach the objective."""
    local_masks = get_local_response_loss_masks(
        batch["total_lengths"],
        batch["response_lengths"],
        batch["loss_masks"],
        args.qkv_format,
        batch.get("max_seq_lens", None),
    )
    return [_as_tensor_like(mask, log_prob) for mask, log_prob in zip(local_masks, log_probs, strict=True)]


def _gather_per_datum_outputs(
    args: Namespace,
    batch: RolloutBatch,
    log_probs: list[torch.Tensor],
    per_datum_losses: list[torch.Tensor],
    per_datum_metrics: list[dict[str, torch.Tensor]] | None = None,
) -> list[dict]:
    """Per-datum outputs reported back to the client; identical on every CP rank."""
    if not per_datum_losses:
        return []
    parallel_state = get_parallel_state()
    logprobs = [log_prob.detach() for log_prob in log_probs]
    if parallel_state.cp.size > 1:
        response_lengths = batch["response_lengths"]
        local_positions = _local_response_values(
            args, batch, [torch.arange(n, device=logprobs[0].device) for n in response_lengths]
        )
        logprobs = [
            logprob.new_zeros(n).index_copy_(0, positions, logprob)
            for logprob, positions, n in zip(logprobs, local_positions, response_lengths, strict=True)
        ]
    metric_keys = list(per_datum_metrics[0].keys()) if per_datum_metrics else []
    flat_parts = [torch.stack([local_loss.detach() for local_loss in per_datum_losses]), *logprobs]
    if metric_keys:
        flat_parts.append(
            torch.stack(
                [torch.stack([m[k].detach().float() for k in metric_keys]) for m in per_datum_metrics]
            ).reshape(-1)
        )
    packed = torch.cat(flat_parts)
    if parallel_state.cp.size > 1:
        dist.all_reduce(packed, group=parallel_state.cp.group)
    packed = packed.cpu()
    num_datums = len(logprobs)
    full_losses = [full_loss.clone() for full_loss in packed[:num_datums].unbind()]
    lp_numel = sum(logprob.numel() for logprob in logprobs)
    full_logprobs = [
        logprob.clone()
        for logprob in packed[num_datums : num_datums + lp_numel].split([logprob.numel() for logprob in logprobs])
    ]
    full_metrics: list[dict[str, float]] | None = None
    if metric_keys:
        metric_vals = packed[num_datums + lp_numel :].view(num_datums, len(metric_keys)).tolist()
        full_metrics = [dict(zip(metric_keys, row, strict=True)) for row in metric_vals]
    results = []
    for idx, (sample_index, full_logprob, full_loss) in enumerate(
        zip(batch["sample_indices"], full_logprobs, full_losses, strict=True)
    ):
        entry = {"sample_index": sample_index, "logprobs": full_logprob, "loss": full_loss}
        if full_metrics is not None:
            entry["metrics"] = full_metrics[idx]
        results.append(entry)
    return results


def _kl_to_reference(
    args: Namespace,
    batch: RolloutBatch,
    log_probs: list[torch.Tensor],
    per_datum_losses: list[torch.Tensor],
    per_datum_metrics: list[dict[str, torch.Tensor]] | None = None,
) -> tuple[list[torch.Tensor], list[dict[str, torch.Tensor]] | None]:
    """--tinker-kl-coef: add ``coef * sum_t w_t * KL_t(policy || reference)`` to each datum's loss.

    ``ref_log_probs`` are the starting weights' logprobs of the same tokens, scored by the trainer just
    before this pass (full/reference.py), so they are this CP rank's shard like ``log_probs``. KL_t is
    ``compute_approx_kl`` with ``--tinker-kl-type`` (default ``low_var_kl``). The per-token weights w_t are
    the datum's ``loss_fn_inputs["weights"]`` (full-length client vectors, sliced to the shard): the
    normalization the client folded into the advantages, 0 on untrained tokens, so the penalty is reduced
    like the policy-gradient term (miles: ``pg + kl_coef * sum_of_sample_mean(kl)``). A request without
    weights is refused (a silently skipped penalty would train another objective).

    Per-datum metrics (summed over CP ranks with the outputs): ``kl`` = sum_t w_t KL_t, ``kl_token_sum``
    and ``kl_tokens`` = the plain KL sum and the count of trained tokens; merged into existing metrics.
    """
    coef = float(getattr(args, "tinker_kl_coef", 0.0) or 0.0)
    reference = batch.get("ref_log_probs")
    if not coef or reference is None:
        return per_datum_losses, per_datum_metrics
    if batch.get("loss_weights") is None:
        raise ValueError(
            "--tinker-kl-coef > 0 needs loss_fn_inputs['weights'] on every datum: the per-token weights that "
            "reduce the KL penalty like the policy-gradient term (the client's normalization, 0 on untrained tokens)"
        )
    kl_type = getattr(args, "tinker_kl_type", "low_var_kl") or "low_var_kl"
    out, metrics = [], []
    for i, (loss, log_prob, ref_log_prob, weights, mask) in enumerate(
        zip(
            per_datum_losses,
            log_probs,
            reference,
            _local_response_values(args, batch, batch["loss_weights"]),
            _local_response_masks(args, batch, log_probs),
            strict=True,
        )
    ):
        kl = compute_approx_kl(log_prob, _as_tensor_like(ref_log_prob, log_prob).detach(), kl_loss_type=kl_type)
        kl = torch.nan_to_num(kl, nan=0.0, posinf=0.0, neginf=0.0) * mask
        w = _as_tensor_like(weights, kl) * mask
        weighted = (w * kl).sum()
        out.append(loss + coef * weighted)
        trained = w != 0
        m = dict(per_datum_metrics[i]) if per_datum_metrics else {}
        m.update(
            kl=weighted.detach(),
            kl_token_sum=torch.where(trained, kl, kl.new_zeros(())).sum().detach(),
            kl_tokens=trained.sum().to(kl.dtype),
        )
        metrics.append(m)
    return out, metrics


def _sum_loss_and_outputs(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    log_probs: list[torch.Tensor],
    per_datum_losses: list[torch.Tensor],
    per_datum_metrics: list[dict[str, torch.Tensor]] | None = None,
) -> tuple[torch.Tensor, dict]:
    if any(log_prob.numel() for log_prob in log_probs):
        loss = torch.stack(per_datum_losses).sum()
    else:
        loss = logits[..., :0].sum(dtype=torch.float32)  # zero, but still connected to logits for backward
    per_datum = _gather_per_datum_outputs(args, batch, log_probs, per_datum_losses, per_datum_metrics=per_datum_metrics)
    return loss, {"loss": loss.detach(), "per_datum": per_datum}


def cross_entropy_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict]:
    log_probs = _target_logprobs(args, batch, logits)
    per_datum_losses = [
        -(_as_tensor_like(weights, log_prob) * log_prob * mask).sum()
        for log_prob, weights, mask in zip(
            log_probs,
            _local_response_values(args, batch, batch["loss_weights"]),
            _local_response_masks(args, batch, log_probs),
            strict=True,
        )
    ]
    return _sum_loss_and_outputs(args, batch, logits, log_probs, per_datum_losses)


def importance_sampling_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict]:
    log_probs = _target_logprobs(args, batch, logits)
    per_datum_losses = []
    for log_prob, sampling_log_prob, advantage, mask in zip(
        log_probs,
        batch["rollout_log_probs"],
        _local_response_values(args, batch, batch["advantages"]),
        _local_response_masks(args, batch, log_probs),
        strict=True,
    ):
        ratio = torch.exp(log_prob - _as_tensor_like(sampling_log_prob, log_prob))
        per_datum_losses.append(-(ratio * _as_tensor_like(advantage, log_prob) * mask).sum())
    per_datum_losses, kl_metrics = _kl_to_reference(args, batch, log_probs, per_datum_losses)
    return _sum_loss_and_outputs(args, batch, logits, log_probs, per_datum_losses, per_datum_metrics=kl_metrics)


def ppo_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict]:
    config = batch.get("loss_fn_config") or {}
    clip_low = config.get("clip_low_threshold", PPO_DEFAULTS["clip_low_threshold"])
    clip_high = config.get("clip_high_threshold", PPO_DEFAULTS["clip_high_threshold"])
    log_probs = _target_logprobs(args, batch, logits)
    per_datum_losses = []
    for log_prob, sampling_log_prob, advantage, mask in zip(
        log_probs,
        batch["rollout_log_probs"],
        _local_response_values(args, batch, batch["advantages"]),
        _local_response_masks(args, batch, log_probs),
        strict=True,
    ):
        ratio = torch.exp(log_prob - _as_tensor_like(sampling_log_prob, log_prob))
        advantages = _as_tensor_like(advantage, log_prob)
        objective = torch.minimum(ratio * advantages, torch.clamp(ratio, clip_low, clip_high) * advantages)
        per_datum_losses.append(-(objective * mask).sum())
    per_datum_losses, kl_metrics = _kl_to_reference(args, batch, log_probs, per_datum_losses)
    return _sum_loss_and_outputs(args, batch, logits, log_probs, per_datum_losses, per_datum_metrics=kl_metrics)


def cispo_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict]:
    config = batch.get("loss_fn_config") or {}
    clip_low = config.get("clip_low_threshold", CISPO_DEFAULTS["clip_low_threshold"])
    clip_high = config.get("clip_high_threshold", CISPO_DEFAULTS["clip_high_threshold"])
    log_probs = _target_logprobs(args, batch, logits)
    per_datum_losses = []
    for log_prob, sampling_log_prob, advantage, mask in zip(
        log_probs,
        batch["rollout_log_probs"],
        _local_response_values(args, batch, batch["advantages"]),
        _local_response_masks(args, batch, log_probs),
        strict=True,
    ):
        ratio = torch.exp(log_prob - _as_tensor_like(sampling_log_prob, log_prob))
        coefficient = torch.clamp(ratio, clip_low, clip_high).detach()
        per_datum_losses.append(-(coefficient * log_prob * _as_tensor_like(advantage, log_prob) * mask).sum())
    per_datum_losses, kl_metrics = _kl_to_reference(args, batch, log_probs, per_datum_losses)
    return _sum_loss_and_outputs(args, batch, logits, log_probs, per_datum_losses, per_datum_metrics=kl_metrics)


def dro_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict]:
    config = batch.get("loss_fn_config") or {}
    beta = config.get("beta", DRO_DEFAULTS["beta"])
    log_probs = _target_logprobs(args, batch, logits)
    per_datum_losses = []
    for log_prob, sampling_log_prob, advantage, mask in zip(
        log_probs,
        batch["rollout_log_probs"],
        _local_response_values(args, batch, batch["advantages"]),
        _local_response_masks(args, batch, log_probs),
        strict=True,
    ):
        divergence = log_prob - _as_tensor_like(sampling_log_prob, log_prob)
        objective = log_prob * _as_tensor_like(advantage, log_prob) - 0.5 * beta * divergence**2
        per_datum_losses.append(-(objective * mask).sum())
    per_datum_losses, kl_metrics = _kl_to_reference(args, batch, log_probs, per_datum_losses)
    return _sum_loss_and_outputs(args, batch, logits, log_probs, per_datum_losses, per_datum_metrics=kl_metrics)


def score_centering_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict]:
    config = batch.get("loss_fn_config") or {}
    mode = str(config.get("score_centering_is", SCORE_CENTERING_DEFAULTS["score_centering_is"]))
    tis_clip = float(config.get("tis_clip", config.get("score_centering_tis_clip", SCORE_CENTERING_DEFAULTS["tis_clip"])))
    mis_low = float(config.get("mis_low", config.get("score_centering_mis_low", SCORE_CENTERING_DEFAULTS["mis_low"])))
    mis_high = float(config.get("mis_high", config.get("score_centering_mis_high", SCORE_CENTERING_DEFAULTS["mis_high"])))

    label_tokens = [
        torch.cat([tokens[: len(tokens) - len(targets)], _as_tensor_like(targets, tokens)])
        for tokens, targets in zip(batch["unconcat_tokens"], batch["target_tokens"], strict=True)
    ]
    parallel = get_parallel_state()
    tp_group = parallel.tp.group if parallel.tp.size > 1 else None
    backend = getattr(args, "backend", None) or args
    vocab_size = getattr(backend, "vocab_size", None) if getattr(args, "train_backend", "megatron") == "megatron" else None
    temperature = float(getattr(args, "rollout_temperature", 1.0))
    chunk_size = int(getattr(args, "log_probs_chunk_size", -1))

    local_advantages = _local_response_values(args, batch, batch["advantages"])
    local_masks_raw = get_local_response_loss_masks(
        batch["total_lengths"],
        batch["response_lengths"],
        batch["loss_masks"],
        args.qkv_format,
        batch.get("max_seq_lens", None),
    )
    topk_ids_list = batch.get("rollout_topk_token_ids")
    topk_logps_list = batch.get("rollout_topk_log_probs")

    log_probs: list[torch.Tensor] = []
    per_datum_losses: list[torch.Tensor] = []
    per_datum_metrics: list[dict[str, torch.Tensor]] = []

    chunks = list(
        _iter_response_chunks(
            logits,
            args=args,
            unconcat_tokens=label_tokens,
            total_lengths=batch["total_lengths"],
            response_lengths=batch["response_lengths"],
            max_seq_lens=batch.get("max_seq_lens", None),
            include_response_indices=True,
        )
    )

    if fused_lm_head.is_active() and os.environ.get("MILES_SCORE_CENTERING_ACTIVE_ONLY", "1") != "0":
        datum_records = []
        packed_hidden_parts: list[torch.Tensor] = []
        packed_ids_parts: list[torch.Tensor] = []
        max_k = 0
        for i, (logits_chunk, tokens_chunk, response_indices) in enumerate(chunks):
            mask = _as_tensor_like(local_masks_raw[i], logits_chunk).float()
            adv = torch.as_tensor(local_advantages[i], dtype=torch.float32, device=logits.device).detach()
            if topk_ids_list is not None and topk_logps_list is not None and topk_ids_list[i] is not None:
                raw_ids = torch.as_tensor(topk_ids_list[i])
                raw_logps = torch.as_tensor(topk_logps_list[i])
                if isinstance(response_indices, range):
                    sl = slice(response_indices.start, response_indices.stop, response_indices.step)
                    local_ids = raw_ids[sl]
                    local_logps = raw_logps[sl]
                else:
                    pos_idx = torch.as_tensor(list(response_indices), dtype=torch.long, device=raw_ids.device)
                    local_ids = raw_ids[pos_idx]
                    local_logps = raw_logps[pos_idx]
                has_cand = (local_ids >= 0).any(dim=-1).to(device=logits.device)
            else:
                local_ids = None
                local_logps = None
                has_cand = torch.zeros(logits_chunk.shape[0], dtype=torch.bool, device=logits.device)

            # In Tinker, loss_masks is all-ones for every non-padding datum; prompt/tool tokens are
            # masked by advantages == 0 and topk_ids == -1. Filter to scored tokens so the fused LM
            # head skips inactive prompt/tool positions (~75-85% of multi-turn agent trajectories).
            active_mask = (mask > 0) & ((adv != 0) | has_cand)
            active_idx = active_mask.nonzero(as_tuple=False).squeeze(-1)
            n_act = int(active_idx.numel())
            if local_ids is not None:
                if n_act > 0:
                    act_for_ids = active_idx if local_ids.device == active_idx.device else active_idx.to(device=local_ids.device)
                    cand_ids_act = local_ids[act_for_ids].to(device=logits.device, dtype=torch.long)
                    cand_logps_act = local_logps[act_for_ids].to(device=logits.device, dtype=torch.float32)
                else:
                    k_i = int(local_ids.shape[-1])
                    cand_ids_act = torch.empty((0, k_i), dtype=torch.long, device=logits.device)
                    cand_logps_act = torch.empty((0, k_i), dtype=torch.float32, device=logits.device)
            else:
                cand_ids_act = torch.empty((n_act, 0), dtype=torch.long, device=logits.device)
                cand_logps_act = torch.empty((n_act, 0), dtype=torch.float32, device=logits.device)
            max_k = max(max_k, int(cand_ids_act.shape[1]))
            datum_records.append(
                (i, logits_chunk.shape[0], mask, adv, active_idx, n_act, cand_ids_act, cand_logps_act)
            )
            if n_act > 0:
                packed_hidden_parts.append(logits_chunk.index_select(0, active_idx))
                tokens_on_dev = tokens_chunk if tokens_chunk.device == logits.device else tokens_chunk.to(logits.device)
                ids_act = torch.cat(
                    (tokens_on_dev.index_select(0, active_idx).to(torch.long).unsqueeze(-1), cand_ids_act), dim=-1
                )
                packed_ids_parts.append(ids_act)

        if packed_hidden_parts:
            padded_ids_parts = []
            for ids_act in packed_ids_parts:
                k_act = ids_act.shape[1] - 1
                if k_act < max_k:
                    pad = torch.full((ids_act.shape[0], max_k - k_act), -1, dtype=torch.long, device=logits.device)
                    ids_act = torch.cat((ids_act, pad), dim=-1)
                padded_ids_parts.append(ids_act)
            packed_hidden = torch.cat(packed_hidden_parts, dim=0)
            packed_ids = torch.cat(padded_ids_parts, dim=0)
        else:
            packed_hidden = logits.reshape(-1, logits.shape[-1])[:0]
            packed_ids = torch.empty((0, 1 + max_k), dtype=torch.long, device=logits.device)

        packed_selected = fused_lm_head.selected_logprobs(
            packed_hidden,
            packed_ids,
            tp_group=tp_group,
            vocab_size=vocab_size,
            temperature=temperature,
            chunk_size=fused_lm_head.chunk_size(),
        )
        zero_anchor = packed_selected.sum() * 0.0

        offset = 0
        for i, resp_len, mask, adv, active_idx, n_act, cand_ids_act, cand_logps_act in datum_records:
            sel_i = packed_selected[offset : offset + n_act]
            offset += n_act
            train_lp_act = sel_i[:, 0]
            k_i = cand_ids_act.shape[1]
            train_head_lp_act = sel_i[:, 1 : 1 + k_i]

            train_lp_full = torch.zeros((resp_len,), dtype=torch.float32, device=logits.device)
            if n_act > 0:
                train_lp_full.index_copy_(0, active_idx, train_lp_act.detach())
            log_probs.append(train_lp_full)

            if n_act == 0:
                z = torch.zeros((), dtype=torch.float32, device=logits.device)
                per_datum_losses.append(zero_anchor if i == 0 else z)
                per_datum_metrics.append(
                    {
                        "sc_active_tokens": z,
                        "sc_head_mass": z,
                        "sc_train_head_mass": z,
                        "sc_correction": z,
                        "sc_tail_ratio": z,
                        "sc_is_weight": z,
                        "sc_is_clipped_frac": z,
                        "sc_is_masked_frac": z,
                        "sc_missing_topk_frac": z,
                        "train_rollout_logprob_abs_diff": z,
                        "train_rollout_kl": z,
                    }
                )
                continue

            mask_act = mask.index_select(0, active_idx)
            rollout_lp_act = _as_tensor_like(batch["rollout_log_probs"][i], train_lp_act).detach().index_select(0, active_idx)
            adv_act = adv.index_select(0, active_idx)
            head_mask_act = cand_ids_act >= 0

            token_loss, sc_metrics = score_centering_loss(
                ScoreCenteringInputs(
                    train_log_probs=train_lp_act,
                    train_head_log_probs=train_head_lp_act,
                    rollout_log_probs=rollout_lp_act,
                    rollout_head_log_probs=cand_logps_act,
                    head_mask=head_mask_act,
                    advantages=adv_act,
                    mode=mode,
                    tis_clip=tis_clip,
                    mis_low=mis_low,
                    mis_high=mis_high,
                )
            )
            per_datum_losses.append((token_loss * mask_act).sum())

            has_candidates = head_mask_act.any(dim=-1)
            scored = (adv_act != 0) | has_candidates
            scored_f = scored.float()
            train_lp_det = train_lp_act.detach()
            rollout_train_kl = compute_approx_kl(rollout_lp_act, train_lp_det, kl_loss_type="low_var_kl")
            rollout_train_kl = torch.where(
                scored,
                torch.nan_to_num(rollout_train_kl, nan=0.0, posinf=0.0, neginf=0.0),
                0.0,
            )
            is_clipped = (sc_metrics.importance_weight >= (tis_clip - 1e-6)) & scored if mode == "tis" else torch.zeros_like(scored)
            is_masked = (sc_metrics.importance_weight == 0.0) & scored if mode == "mis" else torch.zeros_like(scored)
            per_datum_metrics.append(
                {
                    "sc_active_tokens": scored_f.sum(),
                    "sc_head_mass": (sc_metrics.rollout_head_mass * scored_f).sum(),
                    "sc_train_head_mass": (sc_metrics.train_head_mass * scored_f).sum(),
                    "sc_correction": (sc_metrics.correction * scored_f).sum(),
                    "sc_tail_ratio": (sc_metrics.tail_ratio * scored_f).sum(),
                    "sc_is_weight": (sc_metrics.importance_weight * scored_f).sum(),
                    "sc_is_clipped_frac": is_clipped.float().sum(),
                    "sc_is_masked_frac": is_masked.float().sum(),
                    "sc_missing_topk_frac": ((~has_candidates) & scored).float().sum(),
                    "train_rollout_logprob_abs_diff": ((train_lp_det - rollout_lp_act).abs() * scored_f).sum(),
                    "train_rollout_kl": rollout_train_kl.sum(),
                }
            )

        per_datum_losses, per_datum_metrics = _kl_to_reference(
            args, batch, log_probs, per_datum_losses, per_datum_metrics
        )
        return _sum_loss_and_outputs(
            args, batch, logits, log_probs, per_datum_losses, per_datum_metrics=per_datum_metrics
        )

    for i, (logits_chunk, tokens_chunk, response_indices) in enumerate(chunks):
        if topk_ids_list is not None and topk_logps_list is not None and topk_ids_list[i] is not None:
            positions = torch.as_tensor(list(response_indices), dtype=torch.long)
            cand_ids = torch.as_tensor(topk_ids_list[i], dtype=torch.long)[positions].to(logits.device)
            cand_logps = torch.as_tensor(topk_logps_list[i], dtype=torch.float32)[positions].to(logits.device)
        else:
            cand_ids = torch.empty((tokens_chunk.shape[0], 0), dtype=torch.long, device=logits.device)
            cand_logps = torch.empty((tokens_chunk.shape[0], 0), dtype=torch.float32, device=logits.device)

        ids = torch.cat((tokens_chunk.to(torch.long).unsqueeze(-1), cand_ids), dim=-1)
        if fused_lm_head.is_active():
            selected = fused_lm_head.selected_logprobs(
                logits_chunk,
                ids,
                tp_group=tp_group,
                vocab_size=vocab_size,
                temperature=temperature,
                chunk_size=fused_lm_head.chunk_size(),
            )
        else:
            selected = selected_log_probs(
                logits_chunk,
                ids,
                group=tp_group,
                vocab_size=vocab_size,
                temperature=temperature,
                chunk_size=chunk_size,
            )

        train_lp = selected[:, 0]
        train_head_lp = selected[:, 1:]
        log_probs.append(train_lp)

        mask = _as_tensor_like(local_masks_raw[i], train_lp)
        active_mask = mask > 0
        rollout_lp = _as_tensor_like(batch["rollout_log_probs"][i], train_lp).detach()
        adv = _as_tensor_like(local_advantages[i], train_lp).detach()
        masked_rollout_lp = torch.where(active_mask, rollout_lp, 0.0)
        masked_adv = torch.where(active_mask, adv, 0.0)
        head_mask = (cand_ids >= 0) & active_mask.unsqueeze(-1)

        token_loss, sc_metrics = score_centering_loss(
            ScoreCenteringInputs(
                train_log_probs=train_lp,
                train_head_log_probs=train_head_lp,
                rollout_log_probs=masked_rollout_lp,
                rollout_head_log_probs=cand_logps,
                head_mask=head_mask,
                advantages=masked_adv,
                mode=mode,
                tis_clip=tis_clip,
                mis_low=mis_low,
                mis_high=mis_high,
            )
        )
        per_datum_losses.append((token_loss * mask).sum())

        has_candidates = head_mask.any(dim=-1)
        scored = active_mask & ((masked_adv != 0) | has_candidates)
        scored_f = scored.float()
        train_lp_det = train_lp.detach()
        rollout_train_kl = compute_approx_kl(masked_rollout_lp, train_lp_det, kl_loss_type="low_var_kl")
        rollout_train_kl = torch.where(
            scored,
            torch.nan_to_num(rollout_train_kl, nan=0.0, posinf=0.0, neginf=0.0),
            0.0,
        )
        is_clipped = (sc_metrics.importance_weight >= (tis_clip - 1e-6)) & scored if mode == "tis" else torch.zeros_like(scored)
        is_masked = (sc_metrics.importance_weight == 0.0) & scored if mode == "mis" else torch.zeros_like(scored)
        per_datum_metrics.append(
            {
                "sc_active_tokens": scored_f.sum(),
                "sc_head_mass": (sc_metrics.rollout_head_mass * scored_f).sum(),
                "sc_train_head_mass": (sc_metrics.train_head_mass * scored_f).sum(),
                "sc_correction": (sc_metrics.correction * scored_f).sum(),
                "sc_tail_ratio": (sc_metrics.tail_ratio * scored_f).sum(),
                "sc_is_weight": (sc_metrics.importance_weight * scored_f).sum(),
                "sc_is_clipped_frac": is_clipped.float().sum(),
                "sc_is_masked_frac": is_masked.float().sum(),
                "sc_missing_topk_frac": ((~has_candidates) & scored).float().sum(),
                "train_rollout_logprob_abs_diff": ((train_lp_det - masked_rollout_lp).abs() * scored_f).sum(),
                "train_rollout_kl": rollout_train_kl.sum(),
            }
        )

    per_datum_losses, per_datum_metrics = _kl_to_reference(
        args, batch, log_probs, per_datum_losses, per_datum_metrics
    )
    return _sum_loss_and_outputs(
        args, batch, logits, log_probs, per_datum_losses, per_datum_metrics=per_datum_metrics
    )


TINKER_LOSS_FUNCTIONS = {
    "cross_entropy": cross_entropy_loss_function,
    "importance_sampling": importance_sampling_loss_function,
    "ppo": ppo_loss_function,
    "cispo": cispo_loss_function,
    "dro": dro_loss_function,
    "score_centering": score_centering_loss_function,
}
