"""Unit tests for score_centering loss, fused selected_logprobs, and SDK 0.40.1 load_weights."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from miles.backends.training_utils.loss.hub import fused_lm_head
from miles.backends.training_utils.loss.hub.score_centering.estimator import (
    ScoreCenteringInputs,
    score_centering_loss,
)
from miles.backends.training_utils.loss.hub.tinker_losses import (
    TINKER_LOSS_FUNCTIONS,
    score_centering_loss_function,
)
from miles.backends.training_utils.parallel import GroupInfo, ParallelState, set_parallel_state
from miles.tinker.core.input_validation import validate_batch_payload
from miles.tinker.core.types import CommandOp, GatewayConfig, UserInputError
from miles.tinker.core.utils import parse_tinker_path
from miles.tinker.server.encoding import forward_backward_metrics, validate_load_weights_create


@pytest.fixture(autouse=True)
def _trivial_parallel_state() -> None:
    trivial = GroupInfo(rank=0, size=1, group=None)
    set_parallel_state(
        ParallelState(
            intra_dp=trivial,
            intra_dp_cp=trivial,
            cp=trivial,
            tp=trivial,
            pp=trivial,
            ep=trivial,
            etp=trivial,
            indep_dp=trivial,
        )
    )


def _reference_score_centering(
    logits: torch.Tensor,
    target_tokens: torch.Tensor,
    rollout_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_logprobs: torch.Tensor,
    *,
    is_mode: str = "tis",
    tis_clip: float = 2.0,
    mis_low: float = 0.0,
    mis_high: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    log_probs_full = F.log_softmax(logits.float(), dim=-1)
    train_lp = log_probs_full.gather(-1, target_tokens.unsqueeze(-1)).squeeze(-1)
    head_mask = topk_ids >= 0
    safe_ids = topk_ids.clamp(min=0)
    train_head_lp = log_probs_full.gather(-1, safe_ids)
    token_loss, metrics = score_centering_loss(
        ScoreCenteringInputs(
            train_log_probs=train_lp,
            train_head_log_probs=train_head_lp,
            rollout_log_probs=rollout_logprobs,
            rollout_head_log_probs=topk_logprobs,
            head_mask=head_mask,
            advantages=advantages,
            mode=is_mode,
            tis_clip=tis_clip,
            mis_low=mis_low,
            mis_high=mis_high,
        )
    )
    scored = (advantages != 0) | head_mask.any(dim=-1)
    return token_loss.sum(), train_lp, float((metrics.rollout_head_mass * scored.float()).sum().item())


@pytest.mark.parametrize("is_mode", ["none", "tis", "mis"])
def test_score_centering_loss_matches_reference_forward_and_backward(is_mode):
    torch.manual_seed(7)
    vocab = 32
    t1, t2 = 5, 4
    k = 6

    # Packed sequences have lengths (t1+1) and (t2+1); logits at 0..t-1 predict target_tokens[0..t-1].
    logits_dense = torch.randn(1, (t1 + 1) + (t2 + 1), vocab, dtype=torch.float32, requires_grad=True)
    logits_ref = logits_dense.detach().clone().requires_grad_(True)

    target_tokens = torch.randint(0, vocab, (t1 + t2,), dtype=torch.long)
    tok1 = torch.cat([torch.tensor([1]), target_tokens[:t1]])
    tok2 = torch.cat([torch.tensor([2]), target_tokens[t1:]])

    rollout_lp = torch.randn(t1 + t2) * 0.5 - 2.0
    # First two tokens of each sequence are prompt tokens (adv == 0 and no top-k)
    advantages = torch.tensor([0.0, 0.0, 1.5, -0.8, 0.4, 0.0, 0.0, 2.0, -1.0], dtype=torch.float32)

    topk_ids = torch.randint(0, vocab, (t1 + t2, k), dtype=torch.long)
    topk_lp = F.log_softmax(torch.randn(t1 + t2, k), dim=-1) - 0.1
    topk_ids[:2] = -1
    topk_lp[:2] = float("-inf")
    topk_ids[t1 : t1 + 2] = -1
    topk_lp[t1 : t1 + 2] = float("-inf")

    args = SimpleNamespace(
        tinker_loss_fn="score_centering",
        tinker_train_mode="full",
        qkv_format="thd",
        context_parallel_size=1,
        train_backend="torchtitan",
        rollout_temperature=1.0,
        log_probs_chunk_size=-1,
        true_on_policy_mode=False,
        allgather_cp=False,
    )
    batch = {
        "unconcat_tokens": [tok1, tok2],
        "total_lengths": [t1 + 1, t2 + 1],
        "response_lengths": [t1, t2],
        "loss_masks": [torch.ones(t1, dtype=torch.float32), torch.ones(t2, dtype=torch.float32)],
        "target_tokens": [target_tokens[:t1], target_tokens[t1:]],
        "rollout_log_probs": [rollout_lp[:t1], rollout_lp[t1:]],
        "advantages": [advantages[:t1], advantages[t1:]],
        "rollout_topk_token_ids": [topk_ids[:t1], topk_ids[t1:]],
        "rollout_topk_log_probs": [topk_lp[:t1], topk_lp[t1:]],
        "sample_indices": [0, 1],
        "loss_fn_config": {
            "score_centering_is": is_mode,
            "tis_clip": 1.5,
            "mis_low": 0.5,
            "mis_high": 1.8,
        },
    }

    assert TINKER_LOSS_FUNCTIONS["score_centering"] is score_centering_loss_function
    loss, out = score_centering_loss_function(args, batch, logits_dense, sum_of_sample_mean=lambda xs: sum(xs))
    loss.backward()

    # Slice the active response logit rows from logits_ref: [0:t1] and [t1+1:t1+1+t2]
    ref_logits_rows = torch.cat([logits_ref[0, :t1], logits_ref[0, t1 + 1 : t1 + 1 + t2]], dim=0)
    ref_loss, ref_lp, ref_head_mass_sum = _reference_score_centering(
        ref_logits_rows,
        target_tokens,
        rollout_lp,
        advantages,
        topk_ids,
        topk_lp,
        is_mode=is_mode,
        tis_clip=1.5,
        mis_low=0.5,
        mis_high=1.8,
    )
    ref_loss.backward()

    torch.testing.assert_close(loss, ref_loss, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(logits_dense.grad, logits_ref.grad, atol=1e-5, rtol=1e-5)
    assert len(out["per_datum"]) == 2
    torch.testing.assert_close(out["per_datum"][0]["logprobs"], ref_lp[:t1], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out["per_datum"][1]["logprobs"], ref_lp[t1:], atol=1e-5, rtol=1e-5)

    # Check weighted-mean aggregation in encoding.forward_backward_metrics
    rendered_outputs = [
        {
            "loss": float(d["loss"].item()),
            "logprobs": d["logprobs"].tolist(),
            "metrics": {k: float(v) for k, v in d["metrics"].items()},
        }
        for d in out["per_datum"]
    ]
    agg = forward_backward_metrics(rendered_outputs)
    assert agg["sc_active_tokens:sum"] == pytest.approx(5.0)
    assert agg["sc_head_mass:mean"] == pytest.approx(ref_head_mass_sum / 5.0, rel=1e-4)
    assert "train_rollout_kl:mean" in agg
    assert "sc_is_weight:mean" in agg


def test_fused_score_centering_keeps_zero_gradients_connected_for_padding_only_rank():
    # A partial final unit can give an entire data-parallel replica only one filler.
    args = SimpleNamespace(qkv_format="thd", train_backend="megatron", true_on_policy_mode=False, allgather_cp=False)
    batch = {
        "unconcat_tokens": [torch.tensor([0, 0])],
        "total_lengths": [2],
        "response_lengths": [1],
        "target_tokens": [torch.tensor([0])],
        "loss_masks": [torch.zeros(1)],
        "advantages": [torch.zeros(1)],
        "rollout_log_probs": [torch.zeros(1)],
        "rollout_topk_token_ids": [torch.full((1, 2), -1)],
        "rollout_topk_log_probs": [torch.full((1, 2), -torch.inf)],
        "sample_indices": [1],
        "loss_fn_config": {"score_centering_is": "tis", "tis_clip": 5.0},
    }
    hidden = torch.randn(1, 2, 8, requires_grad=True)
    head = torch.nn.Linear(8, 16, bias=False)
    state = fused_lm_head.HeadState(head, head.forward, tp_group=None, active_weight=head.weight)
    with fused_lm_head.activate(state):
        loss, _ = score_centering_loss_function(args, batch, hidden, sum_of_sample_mean=sum)
        loss.backward()
    assert loss.item() == 0.0
    assert torch.equal(hidden.grad, torch.zeros_like(hidden))
    assert torch.equal(head.weight.grad, torch.zeros_like(head.weight))


def test_fused_lm_head_selected_logprobs_matches_dense_forward_and_backward():
    torch.manual_seed(13)
    T, H, V_real, V_padded, K = 11, 16, 29, 32, 5
    hidden = torch.randn(T, H, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(V_padded, H, dtype=torch.bfloat16, requires_grad=True)
    selected_ids = torch.randint(0, V_real, (T, K), dtype=torch.long)
    selected_ids[0, -2:] = -1

    transform = fused_lm_head.LogitTransform(multiplier=0.5, softcap=30.0)

    fused_out = fused_lm_head.vocab_parallel_fused_linear_selected_logprobs(
        hidden,
        weight,
        selected_ids,
        tp_group=None,
        chunk_size=4,
        transform=transform,
        vocab_size=V_real,
    )
    grad_out = torch.randn_like(fused_out)
    grad_out[0, -2:] = 0.0
    fused_out.backward(grad_out)

    hidden_ref = hidden.detach().clone().requires_grad_(True)
    weight_ref = weight.detach().clone().requires_grad_(True)
    logits = F.linear(hidden_ref.float(), weight_ref.float()) * transform.multiplier
    logits = transform.softcap * torch.tanh(logits / transform.softcap)
    logits[:, V_real:] = float("-inf")
    safe_ids = selected_ids.clamp(min=0)
    dense_out = torch.where(
        selected_ids >= 0,
        F.log_softmax(logits, dim=-1).gather(-1, safe_ids),
        torch.zeros_like(fused_out),
    )
    dense_out.backward(grad_out)

    torch.testing.assert_close(fused_out, dense_out, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(hidden.grad.float(), hidden_ref.grad.float(), atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(weight.grad.float(), weight_ref.grad.float(), atol=5e-2, rtol=5e-2)
    assert torch.all(weight.grad[V_real:] == 0)


def test_score_centering_config_validation():
    cfg = GatewayConfig(
        base_model="test",
        n_slots=1,
        checkpoint_root="/tmp",
        vocab_size=100,
        exports_tinker_names=False,
    )

    def _payload(loss_fn_config):
        return {
            "loss_fn": "score_centering",
            "loss_fn_config": loss_fn_config,
            "datums": [
                {
                    "tokens": [1, 2, 3],
                    "target_len": 2,
                    "target_tokens": [2, 3],
                    "sampling_logprobs": [-1.0, -1.0],
                    "advantages": [0.0, 1.0],
                }
            ],
        }

    validate_batch_payload(CommandOp.FORWARD_BACKWARD, _payload({}), cfg)
    validate_batch_payload(CommandOp.FORWARD_BACKWARD, _payload({"score_centering_is": "tis", "tis_clip": 2.0}), cfg)
    validate_batch_payload(
        CommandOp.FORWARD_BACKWARD, _payload({"score_centering_is": "mis", "mis_low": 0.2, "mis_high": 2.5}), cfg
    )

    with pytest.raises(UserInputError, match="score_centering_is"):
        validate_batch_payload(CommandOp.FORWARD_BACKWARD, _payload({"score_centering_is": "bogus"}), cfg)
    with pytest.raises(UserInputError, match="tis_clip"):
        validate_batch_payload(CommandOp.FORWARD_BACKWARD, _payload({"tis_clip": -1.0}), cfg)
    with pytest.raises(UserInputError, match="mis_low"):
        validate_batch_payload(CommandOp.FORWARD_BACKWARD, _payload({"mis_low": 2.0, "mis_high": 1.0}), cfg)


def test_parse_tinker_path_accepts_colon_model_id_from_load_weights():
    model_id, kind, name = parse_tinker_path("tinker://session-abc123:train:0/weights/step-1")
    assert (model_id, kind, name) == ("session-abc123:train:0", "weights", "step-1")

    with pytest.raises(UserInputError):
        parse_tinker_path("tinker://session-abc123:train:0/weights/bad:name")


def test_validate_load_weights_create_contract():
    validate_load_weights_create(
        {
            "session_id": "session-1",
            "model_seq_id": 0,
            "path": "tinker://model-1/weights/ckpt",
            "optimizer": False,
            "optimizer_config": {"type": "adamw"},
        }
    )
    with pytest.raises(UserInputError, match="optimizer_config cannot be set when optimizer=True"):
        validate_load_weights_create(
            {
                "session_id": "session-1",
                "model_seq_id": 0,
                "path": "tinker://model-1/weights/ckpt",
                "optimizer": True,
                "optimizer_config": {"type": "adamw"},
            }
        )
    with pytest.raises(UserInputError, match="session_id and model_seq_id"):
        validate_load_weights_create({"path": "tinker://model-1/weights/ckpt", "optimizer": False})
