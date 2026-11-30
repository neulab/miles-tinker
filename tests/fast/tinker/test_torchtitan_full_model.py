"""Unit tests for the TorchTitan Tinker full fine-tuning executor."""

import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from miles.backends.torchtitan_utils.full import model as titan_full
from miles.backends.training_utils.parallel import GroupInfo, ParallelState, set_parallel_state


ADAM_PARAMS = {
    "learning_rate": 1e-2,
    "beta1": 0.9,
    "beta2": 0.95,
    "eps": 1e-8,
    "weight_decay": 0.01,
    "grad_clip_norm": 1.0,
}


class _ToyLM(nn.Module):
    def __init__(self, vocab: int = 16, hidden: int = 8) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.head = nn.Linear(hidden, vocab, bias=False)
        self.row_norm_calls = 0

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(tokens))

    def project_row_norms(self) -> None:
        self.row_norm_calls += 1


class _OptimContainer:
    """Minimal stand-in for torchtitan's OptimizersContainer."""

    def __init__(self, optimizers: list[torch.optim.Optimizer]) -> None:
        self.optimizers = optimizers

    def step(self) -> None:
        for opt in self.optimizers:
            opt.step()

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)


class _FakeTitanTrainer:
    def __init__(self, vocab: int = 16, *, row_norm_projection: bool = False) -> None:
        torch.manual_seed(42)
        self.part = _ToyLM(vocab=vocab)
        self.initial_state = {k: v.detach().clone() for k, v in self.part.state_dict().items()}
        self.model_parts = [self.part]
        self.opt = torch.optim.AdamW(self.part.parameters(), lr=1e-3)
        self.optimizers = _OptimContainer([self.opt])
        self.config = SimpleNamespace(row_norm_projection=row_norm_projection)
        self.load_checkpoint_calls = 0
        self.engine = SimpleNamespace(load_checkpoint=self._reload_base)

    def _reload_base(self) -> None:
        self.load_checkpoint_calls += 1
        self.part.load_state_dict(self.initial_state)

    def zero_grad(self) -> None:
        self.optimizers.zero_grad(set_to_none=True)

    def run_forward_backward(self, batches, closure):
        results = []
        for batch in batches:
            tokens = batch["tokens"].flatten()
            logits = self.part(tokens).unsqueeze(0)
            loss, log_dict = closure(logits, batch)
            loss.backward()
            results.append(log_dict)
        return results

    def run_forward(self, batches, closure):
        results = []
        for batch in batches:
            tokens = batch["tokens"].flatten()
            logits = self.part(tokens).unsqueeze(0)
            results.append(closure(logits, batch))
        return results


@pytest.fixture(scope="module", autouse=True)
def _gloo_dist(tmp_path_factory):
    import os
    import torch.distributed as dist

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
        distributed_utils._GLOO_GROUP = None
        dist.destroy_process_group()
    else:
        yield


@pytest.fixture(autouse=True)
def _setup_env(monkeypatch):
    from miles.platforms import current_platform

    monkeypatch.setattr(current_platform, "current_device", lambda: torch.device("cpu"))
    titan_full.reset_executor_state()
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
    yield
    titan_full.reset_executor_state()


def _make_args() -> SimpleNamespace:
    backend = SimpleNamespace(
        calculate_per_token_loss=False,
        global_batch_size=1,
    )
    return SimpleNamespace(
        backend=backend,
        train_backend="torchtitan",
        qkv_format="thd",
        multimodal_token_space_processing=False,
        data_pad_size_multiplier=1,
        use_dynamic_batch_size=True,
        use_dynamic_global_batch_size=True,
        max_tokens_per_gpu=128,
        micro_batch_size=1,
        loss_type="policy_loss",
        recompute_loss_function=False,
        allgather_cp=False,
        true_on_policy_mode=False,
        rollout_temperature=1.0,
        log_probs_chunk_size=-1,
        use_rollout_routing_replay=False,
        use_sampling_support_replay=False,
        multi_lora=False,
        multi_lora_n_adapters=0,
        mfu_peak_tflops=None,
        hf_checkpoint=None,
    )


def _score_centering_rollout_data(seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    t = 4
    tokens = torch.randint(0, 16, (t + 1,), generator=g, dtype=torch.long)
    targets = tokens[1:].clone()
    topk_ids = torch.randint(0, 16, (t, 3), generator=g, dtype=torch.long)
    topk_lp = F.log_softmax(torch.randn(t, 3, generator=g), dim=-1) - 0.1
    topk_ids[:1] = -1
    topk_lp[:1] = float("-inf")
    return {
        "tokens": [tokens],
        "target_tokens": [targets],
        "loss_masks": [torch.ones(t, dtype=torch.float32)],
        "response_lengths": [t],
        "total_lengths": [t + 1],
        "sample_indices": [0],
        "dynamic_global_batch_size": 1,
        "rollout_log_probs": [torch.full((t,), -2.5)],
        "advantages": [torch.tensor([0.0, 1.0, -0.5, 0.8])],
        "rollout_topk_token_ids": [topk_ids],
        "rollout_topk_log_probs": [topk_lp],
        "loss_fn": "score_centering",
        "loss_fn_config": {"score_centering_is": "tis", "tis_clip": 2.0},
    }


def test_gradient_accumulation_and_row_norm_projection_and_forward_only():
    args = _make_args()
    trainer = _FakeTitanTrainer(row_norm_projection=True)

    # First unit accumulates grads
    out1 = titan_full.forward_backward(args, 1, trainer, _score_centering_rollout_data(seed=1))
    assert len(out1["per_datum"]) == 1
    assert "sc_head_mass" in out1["per_datum"][0]["metrics"]
    grad_after_1 = trainer.part.head.weight.grad.detach().clone()

    # forward_only must NOT alter accumulated gradients
    out_eval = titan_full.forward_backward(args, 2, trainer, _score_centering_rollout_data(seed=2), forward_only=True)
    assert len(out_eval["per_datum"]) == 1
    torch.testing.assert_close(trainer.part.head.weight.grad, grad_after_1)

    # Second unit accumulates on top of first unit (no zero_grad between units!)
    titan_full.forward_backward(args, 3, trainer, _score_centering_rollout_data(seed=2))
    grad_after_2 = trainer.part.head.weight.grad.detach().clone()
    assert not torch.allclose(grad_after_1, grad_after_2)

    # optim_step applies AdamParams, clips, calls project_row_norms twice (pre & post), steps, and zeroes grads
    before_weight = trainer.part.head.weight.detach().clone()
    step_metrics = titan_full.optim_step(args, trainer, ADAM_PARAMS)
    assert step_metrics["skipped"] == 0
    assert step_metrics["num_updates"] == 1
    assert step_metrics["lr"] == pytest.approx(ADAM_PARAMS["learning_rate"])
    assert step_metrics["grad_norm"] > 0.0
    assert trainer.part.row_norm_calls == 2
    assert trainer.opt.param_groups[0]["betas"] == (0.9, 0.95)
    assert trainer.opt.param_groups[0]["weight_decay"] == pytest.approx(0.01)
    assert trainer.part.head.weight.grad is None
    assert not torch.allclose(trainer.part.head.weight, before_weight)


def test_non_finite_grad_vetoes_step_without_mutating_weights():
    args = _make_args()
    trainer = _FakeTitanTrainer()
    titan_full.forward_backward(args, 1, trainer, _score_centering_rollout_data(seed=3))
    # Inject NaN into gradient
    trainer.part.head.weight.grad.fill_(float("nan"))
    before = trainer.part.head.weight.detach().clone()

    step_metrics = titan_full.optim_step(args, trainer, ADAM_PARAMS)
    assert step_metrics["skipped"] == 1
    assert step_metrics["num_updates"] == 0
    assert trainer.part.head.weight.grad is None
    torch.testing.assert_close(trainer.part.head.weight, before)


def test_dirty_window_from_failed_unit_vetoes_optim_step():
    args = _make_args()
    trainer = _FakeTitanTrainer()

    def boom(*_a, **_k):
        raise RuntimeError("transient failure")

    orig = trainer.run_forward_backward
    trainer.run_forward_backward = boom
    with pytest.raises(RuntimeError, match="transient failure"):
        titan_full.forward_backward(args, 1, trainer, _score_centering_rollout_data(seed=4))
    trainer.run_forward_backward = orig

    step_metrics = titan_full.optim_step(args, trainer, ADAM_PARAMS)
    assert step_metrics["skipped"] == 1
    assert step_metrics["num_updates"] == 0


def test_save_load_state_and_reset_to_base(tmp_path):
    args = _make_args()
    trainer = _FakeTitanTrainer()

    # Pristine reset_to_base is a no-op (does not reload base checkpoint)
    titan_full.reset_to_base(trainer)
    assert trainer.load_checkpoint_calls == 0

    # Train 1 step so weights & optimizer state diverge from startup
    titan_full.forward_backward(args, 1, trainer, _score_centering_rollout_data(seed=5))
    titan_full.optim_step(args, trainer, ADAM_PARAMS)
    trained_weight = trainer.part.head.weight.detach().clone()
    assert len(trainer.opt.state) > 0

    # Save full DCP checkpoint + metadata
    written = titan_full.save_state(
        trainer,
        root=str(tmp_path / "weights"),
        name="step-1",
        tenant_digest="tenant-digest",
        parametrization_fields={"base_model": "Inkling-2-Mini", "lora_rank": 0, "lora_alpha": 0.0},
    )
    meta = json.loads((written.path / "full_checkpoint.json").read_text())
    assert meta["train_mode"] == "full"
    assert meta["base_model"] == "Inkling-2-Mini"

    # Reset to base reloads startup weights and clears optimizer state
    titan_full.reset_to_base(trainer)
    assert trainer.load_checkpoint_calls == 1
    assert len(trainer.opt.state) == 0
    torch.testing.assert_close(trainer.part.head.weight, trainer.initial_state["head.weight"])

    # Load state WITH optimizer restores trained weights AND optimizer state
    titan_full.load_state(trainer, str(written.path), load_optimizer=True)
    torch.testing.assert_close(trainer.part.head.weight, trained_weight)
    assert len(trainer.opt.state) > 0

    # Load state WITHOUT optimizer restores weights and gives fresh optimizer
    titan_full.load_state(trainer, str(written.path), load_optimizer=False)
    torch.testing.assert_close(trainer.part.head.weight, trained_weight)
    assert len(trainer.opt.state) == 0


def test_multi_optimizer_save_load_and_routing_replay(tmp_path, monkeypatch):
    """Multiple optimizers for 1 model_part (like DistMuon + AdamW on Inkling-2-Mini) save/load cleanly."""
    args = _make_args()
    args.use_rollout_routing_replay = True
    trainer = _FakeTitanTrainer()
    # Replace single AdamW with two optimizers: SGD (no betas/eps, like Muon) + AdamW
    opt_muon_like = torch.optim.SGD([trainer.part.head.weight], lr=1e-3, momentum=0.9)
    opt_adamw = torch.optim.AdamW([trainer.part.embed.weight], lr=1e-3)
    trainer.optimizers = _OptimContainer([opt_muon_like, opt_adamw])

    from contextlib import contextmanager

    replay_events: list[str] = []
    monkeypatch.setattr(titan_full.routing_replay, "attach", lambda *_a, **_k: replay_events.append("attach"))

    @contextmanager
    def _fake_stage(*_a, **_k):
        replay_events.append("stage_enter")
        try:
            yield
        finally:
            replay_events.append("stage_exit")

    monkeypatch.setattr(titan_full.routing_replay, "stage", _fake_stage)
    monkeypatch.setattr(titan_full.routing_replay, "reset", lambda *_a, **_k: replay_events.append("reset"))

    data = _score_centering_rollout_data(seed=7)
    data["rollout_routed_experts"] = [torch.zeros((5, 2, 2), dtype=torch.int32)]
    titan_full.forward_backward(args, 1, trainer, data)
    assert replay_events == ["attach", "stage_enter", "stage_exit", "reset"]

    step_metrics = titan_full.optim_step(args, trainer, ADAM_PARAMS)
    assert step_metrics["skipped"] == 0
    assert opt_muon_like.param_groups[0]["lr"] == pytest.approx(ADAM_PARAMS["learning_rate"])
    assert "betas" not in opt_muon_like.param_groups[0]
    assert opt_adamw.param_groups[0]["betas"] == (0.9, 0.95)
    assert len(opt_muon_like.state) == 1 and len(opt_adamw.state) == 1

    written = titan_full.save_state(
        trainer,
        root=str(tmp_path / "weights"),
        name="step-muon",
        tenant_digest="tenant",
        parametrization_fields={"base_model": "Inkling-2-Mini", "lora_rank": 0, "lora_alpha": 0.0},
    )
    titan_full.reset_to_base(trainer)
    assert len(opt_muon_like.state) == 0 and len(opt_adamw.state) == 0

    titan_full.load_state(trainer, str(written.path), load_optimizer=True)
    assert len(opt_muon_like.state) == 1 and len(opt_adamw.state) == 1


def test_clip_grad_norm_handles_torchtitan_without_ep_enabled():
    pytest.importorskip("torchtitan")
    trainer = _FakeTitanTrainer()
    trainer.parallelism = SimpleNamespace(
        pp_enabled=False,
        ep_enabled=True,
        get_optional_mesh=lambda _name: None,
    )
    trainer.part.head.weight.grad = torch.ones_like(trainer.part.head.weight)
    norm = titan_full._clip_grad_norm(trainer, max_norm=1.0)
    assert norm > 0.0

