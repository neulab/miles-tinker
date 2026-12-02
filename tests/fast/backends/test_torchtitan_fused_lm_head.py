"""CPU unit tests for TorchTitan fused chunked LM head support (Inkling-2-Mini & plain Linear heads)."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from miles.backends.torchtitan_utils.full import model as titan_full
from miles.backends.training_utils.loss.hub import fused_lm_head
from miles.backends.training_utils.loss.hub.tinker_losses import (
    importance_sampling_loss_function,
    score_centering_loss_function,
)
from miles.backends.training_utils.parallel import GroupInfo, ParallelState, set_parallel_state

BF16_RTOL = 2e-2
BF16_ATOL = 2e-2


def _make_inkling2_fp32_out_linear_cls() -> type[nn.Module]:
    """Build a CPU-runnable class with the exact module+qualname of Inkling2's ``Fp32OutLinear``."""

    class Fp32OutLinear(nn.Module):
        def __init__(self, in_features: int, out_features: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=torch.bfloat16))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Mirrors _Fp32OutMatmul (bf16 GEMM -> fp32 logits); aten::mm.dtype has no CPU kernel.
            return F.linear(x.float(), self.weight.to(x.dtype).float())

    Fp32OutLinear.__module__ = "miles.backends.torchtitan_utils.models.inkling2.model"
    Fp32OutLinear.__qualname__ = "Fp32OutLinear"
    return Fp32OutLinear


_StubFp32OutLinear = _make_inkling2_fp32_out_linear_cls()


class _StubInkling2Model(nn.Module):
    """Minimal Inkling2 stand-in mirroring ``Inkling2Model.forward``'s LM head tail."""

    def __init__(
        self,
        *,
        hidden_size: int = 32,
        vocab_size: int = 256,
        unpadded_vocab_size: int = 241,
        final_logit_softcapping: float = 30.0,
    ) -> None:
        super().__init__()
        self._skip_lm_head = False
        self.unpadded_vocab_size = unpadded_vocab_size
        self.final_logit_softcapping = final_logit_softcapping
        self.tok_embeddings = nn.Embedding(vocab_size, hidden_size, dtype=torch.bfloat16)
        self.lm_head = _StubFp32OutLinear(hidden_size, vocab_size)

    def forward_from_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
        if self._skip_lm_head:
            return hidden
        logits = self.lm_head(hidden)
        if fused_lm_head.is_active():
            return logits
        logits = logits[..., : self.unpadded_vocab_size]
        cap = self.final_logit_softcapping
        return cap * torch.tanh(logits / cap) if cap else logits

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # Scale embeddings so pre-softcap logits exceed final_logit_softcapping=30.0.
        hidden = (self.tok_embeddings(tokens).float() * 4.0).to(torch.bfloat16)
        return self.forward_from_hidden(hidden)


class _StubPlainTitanModel(nn.Module):
    """Minimal TorchTitan model with a plain ``nn.Linear(H, V, bias=False)`` LM head."""

    def __init__(self, *, hidden_size: int = 24, vocab_size: int = 64, bias: bool = False) -> None:
        super().__init__()
        self.tok_embeddings = nn.Embedding(vocab_size, hidden_size, dtype=torch.bfloat16)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=bias, dtype=torch.bfloat16)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.tok_embeddings(tokens))


class _FakeTitanTrainer:
    def __init__(self, model: nn.Module) -> None:
        self.part = model
        self.model_parts = [model]
        self.opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        self.optimizers = SimpleNamespace(
            optimizers=[self.opt],
            step=self.opt.step,
            zero_grad=lambda set_to_none=True: self.opt.zero_grad(set_to_none=set_to_none),
        )
        self.config = SimpleNamespace(row_norm_projection=False)

    def zero_grad(self) -> None:
        self.opt.zero_grad(set_to_none=True)

    def run_forward_backward(self, batches, closure):
        results = []
        for batch in batches:
            tokens = batch["tokens"].flatten()
            pred = self.part(tokens).unsqueeze(0)
            loss, log_dict = closure(pred, batch)
            loss.backward()
            results.append(log_dict)
        return results

    def run_forward(self, batches, closure):
        results = []
        for batch in batches:
            tokens = batch["tokens"].flatten()
            pred = self.part(tokens).unsqueeze(0)
            results.append(closure(pred, batch))
        return results


@pytest.fixture(scope="module", autouse=True)
def _gloo_dist(tmp_path_factory):
    from miles.utils import distributed_utils

    if not dist.is_initialized():
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
        store_path = str(tmp_path_factory.mktemp("gloo") / "store")
        dist.init_process_group(
            backend="gloo",
            store=dist.FileStore(store_path, 1),
            rank=0,
            world_size=1,
        )
        distributed_utils.init_gloo_group()
        yield
        distributed_utils.GLOO_GROUP = None
        dist.destroy_process_group()
    else:
        yield


@pytest.fixture(autouse=True)
def _setup_parallel_state_and_platform(monkeypatch):
    from miles.platforms import current_platform

    monkeypatch.setattr(current_platform, "current_device", lambda: torch.device("cpu"))
    titan_full.reset_executor_state()
    trivial = GroupInfo(rank=0, size=1, group=None)
    tp_group = dist.group.WORLD if dist.is_initialized() else None
    set_parallel_state(
        ParallelState(
            intra_dp=trivial,
            intra_dp_cp=trivial,
            cp=trivial,
            tp=GroupInfo(rank=0, size=1, group=tp_group),
            pp=trivial,
            ep=trivial,
            etp=trivial,
            indep_dp=trivial,
        )
    )
    yield
    titan_full.reset_executor_state()


def _make_tinker_args(
    *,
    fused: bool = False,
    chunk_size: int = 5,
    temperature: float = 1.0,
) -> SimpleNamespace:
    return SimpleNamespace(
        backend=SimpleNamespace(calculate_per_token_loss=False, global_batch_size=1),
        train_backend="torchtitan",
        qkv_format="thd",
        multimodal_token_space_processing=False,
        data_pad_size_multiplier=1,
        use_dynamic_batch_size=True,
        use_dynamic_global_batch_size=True,
        max_tokens_per_gpu=256,
        micro_batch_size=1,
        loss_type="policy_loss",
        log_probs_backend="torch",
        recompute_loss_function=False,
        allgather_cp=False,
        true_on_policy_mode=False,
        rollout_temperature=temperature,
        log_probs_chunk_size=-1,
        debug_unified_grad_fused_logprob=False,
        use_rollout_routing_replay=False,
        use_sampling_support_replay=False,
        multi_lora=False,
        multi_lora_n_adapters=0,
        mfu_peak_tflops=None,
        hf_checkpoint=None,
        fused_lm_head_logprobs=fused,
        fused_lm_head_chunk_size=chunk_size,
    )


def _init_inkling2_pair(
    *,
    seed: int,
    hidden_size: int = 32,
    vocab_size: int = 256,
    unpadded_vocab_size: int = 241,
    final_logit_softcapping: float = 30.0,
    extreme_padded_rows: bool = True,
) -> tuple[_StubInkling2Model, _StubInkling2Model]:
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn(vocab_size, hidden_size, generator=g) * 1.2).to(torch.bfloat16)
    emb = (torch.randn(vocab_size, hidden_size, generator=g) * 1.5).to(torch.bfloat16)
    if extreme_padded_rows:
        # Put large values in padded rows [unpadded_vocab_size:vocab_size] to catch any leakage into softmax.
        w[unpadded_vocab_size:] = 25.0

    m_unfused = _StubInkling2Model(
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        unpadded_vocab_size=unpadded_vocab_size,
        final_logit_softcapping=final_logit_softcapping,
    )
    m_fused = _StubInkling2Model(
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        unpadded_vocab_size=unpadded_vocab_size,
        final_logit_softcapping=final_logit_softcapping,
    )
    with torch.no_grad():
        for m in (m_unfused, m_fused):
            m.lm_head.weight.copy_(w)
            m.tok_embeddings.weight.copy_(emb)
    return m_unfused, m_fused


def _make_packed_batch(
    *,
    seed: int,
    t1: int = 11,
    t2: int = 9,
    unpadded_vocab_size: int = 241,
    topk: int = 6,
) -> dict:
    g = torch.Generator().manual_seed(seed)
    total_resp = t1 + t2
    target_tokens = torch.randint(0, unpadded_vocab_size, (total_resp,), generator=g, dtype=torch.long)
    tok1 = torch.cat([torch.randint(0, unpadded_vocab_size, (1,), generator=g), target_tokens[:t1]])
    tok2 = torch.cat([torch.randint(0, unpadded_vocab_size, (1,), generator=g), target_tokens[t1:]])

    rollout_lp = torch.randn(total_resp, generator=g) * 0.4 - 4.0
    advantages = torch.randn(total_resp, generator=g)
    advantages[:2] = 0.0
    advantages[t1 : t1 + 2] = 0.0

    topk_ids = torch.randint(0, unpadded_vocab_size, (total_resp, topk), generator=g, dtype=torch.long)
    topk_lp = F.log_softmax(torch.randn(total_resp, topk, generator=g), dim=-1) - 0.2
    topk_ids[:2] = -1
    topk_lp[:2] = float("-inf")
    topk_ids[t1 : t1 + 2] = -1
    topk_lp[t1 : t1 + 2] = float("-inf")

    return {
        "unconcat_tokens": [tok1, tok2],
        "tokens": [tok1, tok2],
        "target_tokens": [target_tokens[:t1], target_tokens[t1:]],
        "total_lengths": [t1 + 1, t2 + 1],
        "response_lengths": [t1, t2],
        "loss_masks": [torch.ones(t1, dtype=torch.float32), torch.ones(t2, dtype=torch.float32)],
        "rollout_log_probs": [rollout_lp[:t1], rollout_lp[t1:]],
        "advantages": [advantages[:t1], advantages[t1:]],
        "rollout_topk_token_ids": [topk_ids[:t1], topk_ids[t1:]],
        "rollout_topk_log_probs": [topk_lp[:t1], topk_lp[t1:]],
        "sample_indices": [0, 1],
        "dynamic_global_batch_size": 2,
        "loss_fn_config": {"score_centering_is": "tis", "tis_clip": 2.0},
    }


# ---------------------------------------------------------------------------
# (a) Score centering (selected_logprobs, TIS) with Fp32OutLinear + padding + softcap
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("chunk_size", [3, 7, 32])
def test_inkling2_score_centering_fused_matches_unfused_and_zeros_padded_grads(chunk_size: int):
    unpadded_v, padded_v, hidden_size, softcap = 241, 256, 32, 30.0
    m_unfused, m_fused = _init_inkling2_pair(
        seed=101,
        hidden_size=hidden_size,
        vocab_size=padded_v,
        unpadded_vocab_size=unpadded_v,
        final_logit_softcapping=softcap,
    )
    batch = _make_packed_batch(seed=202, t1=11, t2=9, unpadded_vocab_size=unpadded_v, topk=6)
    total_tokens = sum(batch["total_lengths"])

    g = torch.Generator().manual_seed(303)
    hidden_base = (torch.randn(total_tokens, hidden_size, generator=g) * 6.0).to(torch.bfloat16)
    # Confirm inputs actively saturate the softcap of 30.0.
    raw_logits = F.linear(hidden_base.float(), m_unfused.lm_head.weight[:unpadded_v].float())
    assert raw_logits.abs().max().item() > softcap

    h_unfused = hidden_base.clone().requires_grad_(True)
    h_fused = hidden_base.clone().requires_grad_(True)

    args_unfused = _make_tinker_args(fused=False)
    logits_unfused = m_unfused.forward_from_hidden(h_unfused).unsqueeze(0)
    assert logits_unfused.shape == (1, total_tokens, unpadded_v)
    loss_unfused, out_unfused = score_centering_loss_function(
        args_unfused, batch, logits_unfused, sum_of_sample_mean=lambda xs: sum(xs)
    )
    loss_unfused.backward()

    args_fused = _make_tinker_args(fused=True, chunk_size=chunk_size)
    with fused_lm_head.maybe_activate(args_fused, [m_fused]) as state:
        assert state is not None
        assert state.transform == fused_lm_head.LogitTransform(multiplier=1.0, softcap=softcap)
        assert state.vocab_size == unpadded_v
        assert state.tp_group is None
        hidden_out = m_fused.forward_from_hidden(h_fused).unsqueeze(0)
        assert hidden_out.shape == (1, total_tokens, hidden_size)
        assert state.fused_forward_calls == 1
        loss_fused, out_fused = score_centering_loss_function(
            args_fused, batch, hidden_out, sum_of_sample_mean=lambda xs: sum(xs)
        )
        loss_fused.backward()

    # Forward log-probs (on active tokens), loss, and metrics match tightly; inactive prompt tokens
    # (advantages == 0 and topk_ids == -1) are skipped by active-only score_centering packing.
    torch.testing.assert_close(loss_fused, loss_unfused, atol=1e-5, rtol=1e-5)
    for d_f, d_u in zip(out_fused["per_datum"], out_unfused["per_datum"], strict=True):
        torch.testing.assert_close(d_f["logprobs"][2:], d_u["logprobs"][2:], atol=1e-5, rtol=1e-5)
        assert torch.all(d_f["logprobs"][:2] == 0.0)
        torch.testing.assert_close(d_f["loss"], d_u["loss"], atol=1e-5, rtol=1e-5)
        for key in d_u["metrics"]:
            assert d_f["metrics"][key] == pytest.approx(d_u["metrics"][key], abs=1e-4, rel=1e-4)

    # Hidden and weight gradients match at bf16 tolerance.
    h_slack = BF16_ATOL * max(1.0, h_unfused.grad.float().abs().max().item())
    w_slack = BF16_ATOL * max(1.0, m_unfused.lm_head.weight.grad.float().abs().max().item())
    torch.testing.assert_close(h_fused.grad.float(), h_unfused.grad.float(), rtol=BF16_RTOL, atol=h_slack)
    torch.testing.assert_close(
        m_fused.lm_head.weight.grad.float(), m_unfused.lm_head.weight.grad.float(), rtol=BF16_RTOL, atol=w_slack
    )
    # Padded vocab rows [241:256] MUST receive exact zero gradient.
    assert torch.all(m_fused.lm_head.weight.grad[unpadded_v:] == 0)
    assert torch.count_nonzero(m_fused.lm_head.weight.grad[:unpadded_v]) > 0

    # Outside activation, the wrapped lm_head runs the original forward unchanged.
    assert not fused_lm_head.is_active()
    with torch.no_grad():
        inactive_logits = m_fused.forward_from_hidden(hidden_base)
        torch.testing.assert_close(inactive_logits, m_unfused.forward_from_hidden(hidden_base), atol=1e-6, rtol=0)


# ---------------------------------------------------------------------------
# (b) Importance sampling (target_logprobs via calculate_log_probs_and_entropy)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("chunk_size", [4, 32])
@pytest.mark.parametrize("temperature", [1.0, 0.8])
def test_inkling2_importance_sampling_fused_matches_unfused_and_zeros_padded_grads(
    chunk_size: int, temperature: float
):
    unpadded_v, padded_v, hidden_size, softcap = 241, 256, 32, 30.0
    m_unfused, m_fused = _init_inkling2_pair(
        seed=404,
        hidden_size=hidden_size,
        vocab_size=padded_v,
        unpadded_vocab_size=unpadded_v,
        final_logit_softcapping=softcap,
    )
    batch = _make_packed_batch(seed=505, t1=10, t2=8, unpadded_vocab_size=unpadded_v)
    total_tokens = sum(batch["total_lengths"])

    g = torch.Generator().manual_seed(606)
    hidden_base = (torch.randn(total_tokens, hidden_size, generator=g) * 6.0).to(torch.bfloat16)
    assert F.linear(hidden_base.float(), m_unfused.lm_head.weight[:unpadded_v].float()).abs().max().item() > softcap

    h_unfused = hidden_base.clone().requires_grad_(True)
    h_fused = hidden_base.clone().requires_grad_(True)

    # Unfused reference (single-rank softmax over unpadded [0:241] logits).
    logits_unfused = m_unfused.forward_from_hidden(h_unfused)
    log_probs_ref_list = []
    per_datum_ref_losses = []
    offset = 0
    for total_len, resp_len, targets, rollout_lp, adv in zip(
        batch["total_lengths"],
        batch["response_lengths"],
        batch["target_tokens"],
        batch["rollout_log_probs"],
        batch["advantages"],
        strict=True,
    ):
        resp_start = offset + total_len - resp_len - 1
        resp_logits = logits_unfused[resp_start : resp_start + resp_len] / temperature
        lp = F.log_softmax(resp_logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        log_probs_ref_list.append(lp)
        ratio = torch.exp(lp - rollout_lp)
        per_datum_ref_losses.append(-(ratio * adv).sum())
        offset += total_len
    loss_unfused = torch.stack(per_datum_ref_losses).sum()
    loss_unfused.backward()

    args_fused = _make_tinker_args(fused=True, chunk_size=chunk_size, temperature=temperature)
    with fused_lm_head.maybe_activate(args_fused, [m_fused]) as state:
        assert state is not None and state.vocab_size == unpadded_v
        hidden_out = m_fused.forward_from_hidden(h_fused).unsqueeze(0)
        loss_fused, out_fused = importance_sampling_loss_function(
            args_fused, batch, hidden_out, sum_of_sample_mean=lambda xs: sum(xs)
        )
        loss_fused.backward()

    torch.testing.assert_close(loss_fused, loss_unfused, atol=1e-5, rtol=1e-5)
    for d_f, ref_lp in zip(out_fused["per_datum"], log_probs_ref_list, strict=True):
        torch.testing.assert_close(d_f["logprobs"], ref_lp.detach(), atol=1e-5, rtol=1e-5)

    h_slack = BF16_ATOL * max(1.0, h_unfused.grad.float().abs().max().item())
    w_slack = BF16_ATOL * max(1.0, m_unfused.lm_head.weight.grad.float().abs().max().item())
    torch.testing.assert_close(h_fused.grad.float(), h_unfused.grad.float(), rtol=BF16_RTOL, atol=h_slack)
    torch.testing.assert_close(
        m_fused.lm_head.weight.grad.float(), m_unfused.lm_head.weight.grad.float(), rtol=BF16_RTOL, atol=w_slack
    )
    assert torch.all(m_fused.lm_head.weight.grad[unpadded_v:] == 0)
    assert torch.count_nonzero(m_fused.lm_head.weight.grad[:unpadded_v]) > 0


# ---------------------------------------------------------------------------
# (c) Full titan_full.forward_backward (forward_only=True/False) without Megatron
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("loss_fn", ["score_centering", "importance_sampling"])
def test_torchtitan_full_forward_backward_activates_fused_head_without_megatron(monkeypatch, loss_fn: str):
    # Block Megatron and tinker_mtp imports so any accidental Megatron import fails immediately.
    monkeypatch.setitem(sys.modules, "megatron", None)
    monkeypatch.setitem(sys.modules, "miles.backends.megatron_utils.tinker_mtp", None)

    unpadded_v, padded_v, hidden_size, softcap = 241, 256, 32, 30.0
    m_unfused, m_fused = _init_inkling2_pair(
        seed=707,
        hidden_size=hidden_size,
        vocab_size=padded_v,
        unpadded_vocab_size=unpadded_v,
        final_logit_softcapping=softcap,
    )
    trainer_unfused = _FakeTitanTrainer(m_unfused)
    trainer_fused = _FakeTitanTrainer(m_fused)

    rollout_data = _make_packed_batch(seed=808, t1=9, t2=7, unpadded_vocab_size=unpadded_v, topk=5)
    rollout_data["loss_fn"] = loss_fn

    args_fused = _make_tinker_args(fused=True, chunk_size=4)

    # 1. forward_only=True increments fused_forward_calls and leaves grads None.
    out_eval = titan_full.forward_backward(args_fused, 1, trainer_fused, rollout_data, forward_only=True)
    state = getattr(m_fused.lm_head, fused_lm_head._STATE_ATTRIBUTE)
    assert state.fused_forward_calls == 1
    assert state.vocab_size == unpadded_v
    assert state.transform == fused_lm_head.LogitTransform(multiplier=1.0, softcap=softcap)
    assert m_fused.lm_head.weight.grad is None
    assert not fused_lm_head.is_active()

    # 2. forward_only=False runs backward, increments fused_forward_calls, matches unfused (for score_centering),
    #    and produces exact zero grad on padded weight rows.
    out_train = titan_full.forward_backward(args_fused, 2, trainer_fused, rollout_data, forward_only=False)
    assert state.fused_forward_calls == 2
    assert not fused_lm_head.is_active()
    assert m_fused.lm_head.weight.grad is not None
    assert torch.all(m_fused.lm_head.weight.grad[unpadded_v:] == 0)
    assert torch.count_nonzero(m_fused.lm_head.weight.grad[:unpadded_v]) > 0
    assert m_fused.tok_embeddings.weight.grad is not None
    assert torch.count_nonzero(m_fused.tok_embeddings.weight.grad) > 0

    # forward_only and forward_backward logprobs match each other identically (same weights).
    for d_eval, d_train in zip(out_eval["per_datum"], out_train["per_datum"], strict=True):
        torch.testing.assert_close(d_eval["logprobs"], d_train["logprobs"], atol=1e-6, rtol=0)

    # Compare fused against unfused end-to-end through titan_full.forward_backward.
    args_unfused = _make_tinker_args(fused=False)
    out_unfused = titan_full.forward_backward(args_unfused, 2, trainer_unfused, rollout_data, forward_only=False)
    for d_f, d_u in zip(out_train["per_datum"], out_unfused["per_datum"], strict=True):
        if loss_fn == "score_centering":
            torch.testing.assert_close(d_f["logprobs"][2:], d_u["logprobs"][2:], atol=1e-5, rtol=1e-5)
            assert torch.all(d_f["logprobs"][:2] == 0.0)
        else:
            torch.testing.assert_close(d_f["logprobs"], d_u["logprobs"], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(d_f["loss"], d_u["loss"], atol=1e-5, rtol=1e-5)
    w_slack = BF16_ATOL * max(1.0, m_unfused.lm_head.weight.grad.float().abs().max().item())
    torch.testing.assert_close(
        m_fused.lm_head.weight.grad.float(), m_unfused.lm_head.weight.grad.float(), rtol=BF16_RTOL, atol=w_slack
    )


# ---------------------------------------------------------------------------
# (d) Plain nn.Linear, torchtitan.models.common.linear.Linear, biased & unknown heads
# ---------------------------------------------------------------------------


def test_plain_nn_linear_torchtitan_head_installs_and_runs():
    torch.manual_seed(909)
    model = _StubPlainTitanModel(hidden_size=24, vocab_size=64, bias=False)
    state = fused_lm_head.install([model])
    assert state is not None
    assert state.transform is fused_lm_head.IDENTITY
    assert state.vocab_size is None
    assert state.tp_group is None
    # Idempotent install
    assert fused_lm_head.install([model]) is state

    tokens = torch.randint(0, 64, (13,), dtype=torch.long)
    targets = torch.randint(0, 64, (13,), dtype=torch.long)
    with torch.no_grad():
        # Fused head computes fp32 logits from bf16 operands; compare against fp32 reference.
        ref_logits = F.linear(model.tok_embeddings(tokens).float(), model.lm_head.weight.float())
        ref_lp = F.log_softmax(ref_logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        inactive_logits = model(tokens)
        assert inactive_logits.shape == (13, 64)

    with fused_lm_head.activate(state):
        hidden = model(tokens)
        assert hidden.shape == (13, 24)
        assert state.fused_forward_calls == 1
        lp = fused_lm_head.target_logprobs(hidden, targets, None, temperature=1.0, chunk_size=4)
        sel = fused_lm_head.selected_logprobs(hidden, targets.unsqueeze(-1), None, temperature=1.0, chunk_size=4)
    torch.testing.assert_close(lp, ref_lp, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(sel.squeeze(-1), ref_lp, atol=1e-5, rtol=1e-5)


def test_torchtitan_common_linear_head_recognized_and_biased_or_unknown_rejected():
    class _TitanLinear(nn.Module):
        def __init__(self, bias=None):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(16, 8, dtype=torch.bfloat16))
            self.bias = bias

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.linear(x, self.weight, self.bias)

    _TitanLinear.__module__ = "torchtitan.models.common.linear"
    _TitanLinear.__qualname__ = "Linear"

    assert fused_lm_head.output_transform(_TitanLinear(bias=None)) is fused_lm_head.IDENTITY
    with pytest.raises(RuntimeError, match="bias"):
        fused_lm_head.output_transform(_TitanLinear(bias=nn.Parameter(torch.zeros(16))))

    biased_model = _StubPlainTitanModel(hidden_size=16, vocab_size=32, bias=True)
    with pytest.raises(RuntimeError, match="bias"):
        fused_lm_head.install([biased_model])

    class _UnknownHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(16, 8))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x @ self.weight.t()

    with pytest.raises(RuntimeError, match="does not know what .*_UnknownHead.forward does"):
        fused_lm_head.install([SimpleNamespace(lm_head=_UnknownHead())])


# ---------------------------------------------------------------------------
# (e) FSDP2 / DTensor full_tensor() resolution in target_logprobs & selected_logprobs
# ---------------------------------------------------------------------------


def test_dtensor_like_weight_full_tensor_resolution_in_target_and_selected_logprobs():
    torch.manual_seed(1010)
    hidden = torch.randn(9, 16, dtype=torch.bfloat16, requires_grad=True)
    shard0 = torch.randn(16, 16, dtype=torch.bfloat16, requires_grad=True)
    shard1 = torch.randn(16, 16, dtype=torch.bfloat16, requires_grad=True)
    full_calls = 0

    class _FakeDTensor:
        def full_tensor(self) -> torch.Tensor:
            nonlocal full_calls
            full_calls += 1
            return torch.cat([shard0, shard1], dim=0)

    state = fused_lm_head.HeadState(
        output_layer=None,
        original_forward=lambda x: x,
        tp_group=None,
        active_weight=_FakeDTensor(),  # type: ignore[arg-type]
        chunk_size=4,
        transform=fused_lm_head.LogitTransform(multiplier=1.0, softcap=30.0),
        vocab_size=29,
    )
    targets = torch.randint(0, 29, (9,), dtype=torch.long)
    cand_ids = torch.randint(0, 29, (9, 3), dtype=torch.long)

    with fused_lm_head.activate(state):
        lp = fused_lm_head.target_logprobs(hidden, targets, None, temperature=1.0, chunk_size=4)
        sel = fused_lm_head.selected_logprobs(hidden, cand_ids, None, temperature=1.0, chunk_size=4)
        (lp.sum() + sel.sum()).backward()

    assert full_calls == 2
    assert shard0.grad is not None and shard1.grad is not None
    # Padded rows 29..31 lie at indices 13..15 of shard1 and must have exact zero grad.
    assert torch.all(shard1.grad[13:] == 0)
    assert torch.count_nonzero(shard0.grad) > 0 and torch.count_nonzero(shard1.grad[:13]) > 0


# ---------------------------------------------------------------------------
# (f) Gateway launcher emits --fused-lm-head-logprobs flags by default
# ---------------------------------------------------------------------------


def test_inkling2_gateway_launcher_fused_lm_head_flags(monkeypatch):
    from examples.tinker import run_inkling2_mini_gateway as launcher

    captured: list[str] = []

    class _FakeBackend:
        def execute_train(self, *, train_args, **_kw):
            captured.append(train_args)

    monkeypatch.setattr(launcher.ScriptArgs, "create_backend", lambda self: _FakeBackend())

    args_on = launcher.ScriptArgs()
    assert args_on.fused_lm_head is True
    assert args_on.fused_lm_head_chunk_size == 4096
    assert args_on.titan_fsdp_gather_once is True
    assert args_on.balance_data is True
    launcher.serve()
    assert "--fused-lm-head-logprobs --fused-lm-head-chunk-size 4096" in captured[-1]
    assert "--titan-fsdp-gather-once" in captured[-1]
    assert "--balance-data" in captured[-1]

    launcher.serve(fused_lm_head_chunk_size=512, titan_fsdp_gather_once=False, balance_data=False)
    assert "--fused-lm-head-logprobs --fused-lm-head-chunk-size 512" in captured[-1]
    assert "--titan-fsdp-gather-once" not in captured[-1]
    assert "--balance-data" not in captured[-1]

    launcher.serve(fused_lm_head=False)
    assert "--fused-lm-head-logprobs" not in captured[-1]


def test_score_centering_active_only_skips_prompt_tokens_under_tinker_all_ones_mask(monkeypatch):
    """Tinker passes all-ones loss_masks; active-only packing must skip adv==0 & topk_ids==-1 tokens."""
    unpadded_v, padded_v, hidden_size, softcap = 241, 256, 32, 30.0
    m_unfused, m_fused = _init_inkling2_pair(
        seed=707,
        hidden_size=hidden_size,
        vocab_size=padded_v,
        unpadded_vocab_size=unpadded_v,
        final_logit_softcapping=softcap,
    )
    batch = _make_packed_batch(seed=808, t1=12, t2=8, unpadded_vocab_size=unpadded_v, topk=6)
    # Datum 0: only 3 active tokens (2 with adv!=0 + topk, 1 with adv==0 + topk); Datum 1: all inactive.
    batch["advantages"][0][:9] = 0.0
    batch["advantages"][0][9] = 0.0  # adv==0 but still has valid topk candidates -> stays active
    batch["rollout_topk_token_ids"][0][:9] = -1
    batch["rollout_topk_log_probs"][0][:9] = float("-inf")
    batch["advantages"][1][:] = 0.0
    batch["rollout_topk_token_ids"][1][:] = -1
    batch["rollout_topk_log_probs"][1][:] = float("-inf")

    total_tokens = sum(batch["total_lengths"])
    g = torch.Generator().manual_seed(909)
    hidden_base = (torch.randn(total_tokens, hidden_size, generator=g) * 4.0).to(torch.bfloat16)
    h_unfused = hidden_base.clone().requires_grad_(True)
    h_fused = hidden_base.clone().requires_grad_(True)

    logits_unfused = m_unfused.forward_from_hidden(h_unfused).unsqueeze(0)
    loss_unfused, out_unfused = score_centering_loss_function(
        _make_tinker_args(fused=False), batch, logits_unfused, sum_of_sample_mean=lambda xs: sum(xs)
    )
    loss_unfused.backward()

    projected_rows: list[int] = []
    orig_selected = fused_lm_head.selected_logprobs

    def _spy_selected(hidden_states, *args, **kwargs):
        projected_rows.append(int(hidden_states.shape[0]))
        return orig_selected(hidden_states, *args, **kwargs)

    monkeypatch.setattr(fused_lm_head, "selected_logprobs", _spy_selected)

    args_fused = _make_tinker_args(fused=True, chunk_size=4)
    with fused_lm_head.maybe_activate(args_fused, [m_fused]):
        hidden_out = m_fused.forward_from_hidden(h_fused).unsqueeze(0)
        loss_fused, out_fused = score_centering_loss_function(
            args_fused, batch, hidden_out, sum_of_sample_mean=lambda xs: sum(xs)
        )
        loss_fused.backward()

    assert projected_rows == [3], f"expected only 3 active rows out of 20, got {projected_rows}"
    torch.testing.assert_close(loss_fused, loss_unfused, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_fused["per_datum"][0]["logprobs"][9:], out_unfused["per_datum"][0]["logprobs"][9:], atol=1e-5, rtol=1e-5)
    assert torch.all(out_fused["per_datum"][0]["logprobs"][:9] == 0.0)
    assert torch.all(out_fused["per_datum"][1]["logprobs"] == 0.0)
    h_slack = BF16_ATOL * max(1.0, h_unfused.grad.float().abs().max().item())
    torch.testing.assert_close(h_fused.grad.float(), h_unfused.grad.float(), rtol=BF16_RTOL, atol=h_slack)
    w_slack = BF16_ATOL * max(1.0, m_unfused.lm_head.weight.grad.float().abs().max().item())
    torch.testing.assert_close(
        m_fused.lm_head.weight.grad.float(), m_unfused.lm_head.weight.grad.float(), rtol=BF16_RTOL, atol=w_slack
    )


def test_inkling2_gateway_launcher_rocm_tp_ep_and_gemm_flags(monkeypatch):
    from examples.tinker import run_inkling2_mini_gateway as launcher

    captured: list[tuple[str, dict[str, str]]] = []

    class _FakeBackend:
        def execute_train(self, *, train_args, extra_env_vars, **_kw):
            captured.append((train_args, dict(extra_env_vars)))

    monkeypatch.setattr(launcher.ScriptArgs, "create_backend", lambda self: _FakeBackend())
    monkeypatch.setenv("SGLANG_USE_AITER", "1")
    monkeypatch.setenv("ROCM_QUICK_REDUCE_QUANTIZATION", "NONE")

    # CUDA default keeps explicit --sglang-bf16-gemm-backend torch and omits --sglang-ep-size for TP1.
    launcher.serve(hardware="cuda")
    cuda_args, _ = captured[-1]
    assert "--sglang-bf16-gemm-backend torch" in cuda_args
    assert "--sglang-ep-size" not in cuda_args

    # ROCm TP4 defaults EP=4, leaves bf16 GEMM backend on SGLang auto, and forwards ROCm env vars.
    launcher.serve(hardware="rocm", rollout_num_gpus=24, rollout_num_gpus_per_engine=4)
    rocm_args, rocm_env = captured[-1]
    assert "--rollout-num-gpus-per-engine 4" in rocm_args
    assert "--sglang-ep-size 4" in rocm_args
    assert "--sglang-bf16-gemm-backend" not in rocm_args
    assert rocm_env["SGLANG_USE_AITER"] == "1"
    assert rocm_env["ROCM_QUICK_REDUCE_QUANTIZATION"] == "NONE"

    # Explicit EP=1 override omits --sglang-ep-size.
    launcher.serve(hardware="rocm", rollout_num_gpus=24, rollout_num_gpus_per_engine=4, sglang_ep_size=1)
    assert "--sglang-ep-size" not in captured[-1][0]
