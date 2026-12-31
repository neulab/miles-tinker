"""The full fine-tuning model's optim window: finalize exactly once per
window, AdamParams applied per step, non-finite grads vetoed, windows
discarded on failure, checkpoints written with the gateway metadata. Megatron
and the heavy miles modules are stubbed; the test drives full/model.py's own
state machine."""

import importlib
import json
import sys
import types
from argparse import Namespace
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from miles.backends.megatron_utils.checkpoint_request import CHECKPOINT_LOAD_FIELDS
from miles.backends.megatron_utils.megatron_config import MegatronArgsNamespace
from miles.backends.training_utils.model_companion import ModelCompanion

EXECUTOR = "miles.backends.megatron_utils.full.model"
ADAM = {
    "learning_rate": 1e-4,
    "beta1": 0.9,
    "beta2": 0.95,
    "eps": 1e-8,
    "weight_decay": 0.1,
    "grad_clip_norm": 1.0,
}


class FakeOptimizer:
    """Records the Megatron optimizer API calls the executor makes."""

    def __init__(self, grad_norm: float = 0.5, found_inf: bool = False) -> None:
        self.config = SimpleNamespace(clip_grad=1.0)
        self.inner = SimpleNamespace(
            param_groups=[{"params": [], "lr": 0.0, "wd_mult": 0.0, "step": 7}],
            state={"p": {"exp_avg": torch.ones(2), "exp_avg_sq": torch.ones(2), "step": torch.tensor(7)}},
        )
        self.chained_optimizers = [SimpleNamespace(optimizer=self.inner, config=self.config)]
        self.grad_norm = grad_norm
        self.found_inf = found_inf
        self.calls: list[str] = []

    @property
    def param_groups(self):
        return self.inner.param_groups

    def prepare_grads(self):
        self.calls.append("prepare_grads")
        return self.found_inf

    def get_grad_norm(self):
        self.calls.append("get_grad_norm")
        return self.grad_norm

    def step(self):
        self.calls.append("step")
        return True, self.grad_norm, None

    def zero_grad(self):
        self.calls.append("zero_grad")

    def reload_model_params(self):
        self.calls.append("reload_model_params")


class FakeModelChunk(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.companion = ModelCompanion(pipeline_rank=0, chunk_index=0, replica_id=(0,))
        self.calls: list[str] = []
        self.config = SimpleNamespace(calculate_per_token_loss=False)

    def train(self):
        self.calls.append("train")

    def zero_grad_buffer(self):
        self.calls.append("zero_grad_buffer")


def _module(name: str, **attrs) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    return module


@pytest.fixture
def rig(monkeypatch):
    """Import the executor against stubs and expose the calls it makes."""
    log: list[str] = []
    config = SimpleNamespace(finalize_model_grads_func=None)
    args = Namespace(hf_checkpoint="/base", backend=MegatronArgsNamespace(save="/native", async_save=True))

    def run_forward_backward_pass(args, dumper, data_iterator, model, num_microbatches, num_rollouts, forward_only):
        log.append("fwd" if forward_only else "fwd_bwd")
        if not forward_only:
            # the schedule ends by calling the (now deferred) finalize hook
            config.finalize_model_grads_func([model], None)
        return [
            {
                "loss": torch.tensor(1.0),
                "per_datum": [{"sample_index": 0, "loss": torch.tensor(1.0), "logprobs": torch.tensor([0.0])}],
            }
        ]

    def finalize(model, num_tokens, **kwargs):
        log.append("finalize")

    def zero_grads(model, optimizer, disable_optimizer):
        log.append("zero_grads")

    model_stub = _module(
        "miles.backends.megatron_utils.model",
        _has_loadable_ckpt=lambda path: bool(path),
        _zero_grads=zero_grads,
        finalize_model_grads_with_empty_cache=finalize,
        run_forward_backward_pass=run_forward_backward_pass,
        save=lambda _args, iteration, model, optimizer, sched: log.append(f"save:{iteration}:{_args.backend.save}"),
        setup_train_iteration_config=lambda args, model, optimizer, disable_optimizer: config,
    )
    stubs = {
        "megatron": _module("megatron"),
        "megatron.core": _module("megatron.core"),
        "megatron.core.distributed": _module("megatron.core.distributed", DistributedDataParallel=object),
        "megatron.core.optimizer": _module("megatron.core.optimizer", MegatronOptimizer=object),
        "miles.backends.megatron_utils.model": model_stub,
        "miles.backends.megatron_utils.checkpoint": _module(
            "miles.backends.megatron_utils.checkpoint",
            load_checkpoint=lambda *a, **k: log.append("load_checkpoint"),
        ),
        "miles.backends.megatron_utils.optimizer_utils": _module(
            "miles.backends.megatron_utils.optimizer_utils",
            reset_optimizer_state=lambda optimizer, **flags: log.append(f"reset_optimizer_state:{sorted(flags)}"),
        ),
        "miles.backends.training_utils.data.rollout": _module(
            "miles.backends.training_utils.data.rollout",
            get_data_iterator=lambda args, model, rollout_data: ([SimpleNamespace(reset=lambda: None)], [1]),
        ),
        "miles.backends.training_utils.metrics.log_utils": _module(
            "miles.backends.training_utils.metrics.log_utils", aggregate_train_losses=lambda losses, n: {"loss": 1.0}
        ),
        "miles.backends.training_utils.parallel": _module(
            "miles.backends.training_utils.parallel",
            get_parallel_state=lambda: SimpleNamespace(is_pp_last_stage=True),
        ),
        "miles.utils.dumper_utils": _module(
            "miles.utils.dumper_utils",
            DumperMegatronUtil=lambda *a, **k: SimpleNamespace(finalize=lambda model: None),
            DumperPhase=SimpleNamespace(FWD_BWD="fwd_bwd"),
        ),
    }
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)
    for name in (EXECUTOR, "miles.backends.megatron_utils.full"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    executor = importlib.import_module(EXECUTOR)
    executor._state.update(pending_finalize=False, dirty=False, num_updates=0, pristine=True)
    from miles.backends.megatron_utils import tinker_perf

    tinker_perf.pop_window()
    monkeypatch.setattr(tinker_perf, "pop_optim_window_metrics", lambda args: {"actor_train_time": 0.5})
    from miles.utils.timer import Timer

    Timer().seq_lens = [3, 3]
    args.__dict__.update(
        overlap_grad_reduce=False,
        overlap_param_gather=False,
        mfu_peak_tflops=None,
        stream_optimizer_state_to_disk=False,
        chunked_optimizer_state_offload=False,
    )
    chunk = FakeModelChunk()
    chunk.params_with_grad = [SimpleNamespace(grad_added_to_main_grad=True, main_grad=torch.tensor(5.0))]
    chunk.bucket_groups = [SimpleNamespace(reset=lambda: log.append("reset_grad_metadata"))]
    chunk.expert_parallel_bucket_groups = []
    rig = SimpleNamespace(executor=executor, log=log, config=config, args=args, model=[chunk])
    yield rig
    for name in (EXECUTOR, "miles.backends.megatron_utils.full"):
        sys.modules.pop(name, None)


def test_units_defer_finalize_and_optim_step_runs_it_once(rig):
    optimizer = FakeOptimizer()
    for unit_id in (1, 2):
        out = rig.executor.forward_backward(rig.args, unit_id, rig.model, optimizer, {})
        assert out["metrics"] == {"loss": 1.0}
    param = rig.model[0].params_with_grad[0]
    assert not param.grad_added_to_main_grad and param.main_grad.item() == 5.0
    assert [d["sample_index"] for d in out["per_datum"]] == [0]
    assert rig.log == ["reset_grad_metadata", "fwd_bwd", "reset_grad_metadata", "fwd_bwd"], "no collective per batch"
    assert rig.executor._state["pending_finalize"] is True

    metrics = rig.executor.optim_step(rig.args, rig.model, optimizer, ADAM)

    assert rig.model[0].companion.weight_version.item() == 1
    assert rig.log[4:] == ["finalize", "zero_grads"], "one finalize for the whole window, grads cleared after"
    assert optimizer.calls == ["prepare_grads", "get_grad_norm", "step"]
    assert metrics == {
        "grad_norm": 0.5,
        "skipped": 0,
        "lr": 1e-4,
        "num_updates": 1,
        "actor_train_time": 0.5,
    }
    assert rig.executor._state["pending_finalize"] is False


def test_mtp_draft_normalization_precedes_single_finalize(rig, monkeypatch):
    executor = rig.executor
    optimizer = FakeOptimizer()
    rig.args.enable_mtp_training = True
    param = torch.nn.Parameter(torch.tensor([1.0]))
    param.main_grad = torch.tensor([12.0])
    rig.model[0].named_parameters = lambda: [("module.mtp.head", param)]
    monkeypatch.setattr(executor.tinker_mtp, "loss_context", lambda _: nullcontext())
    monkeypatch.setattr(
        executor,
        "get_parallel_state",
        lambda: SimpleNamespace(is_pp_last_stage=True, intra_dp=SimpleNamespace(group=None)),
    )
    original = executor.run_forward_backward_pass

    def record_unit(*args, **kwargs):
        executor.tinker_mtp._WINDOW.get().record(torch.tensor(6.0), torch.tensor(3.0))
        return original(*args, **kwargs)

    def check_normalized(*args):
        assert param.main_grad.item() == 2.0
        rig.log.append("normalized_before_finalize")

    monkeypatch.setattr(executor, "run_forward_backward_pass", record_unit)
    monkeypatch.setattr(executor, "finalize_model_grads_with_empty_cache", check_normalized)
    for unit_id in range(2):
        executor.forward_backward(rig.args, unit_id, rig.model, optimizer, {})
    metrics = executor.optim_step(rig.args, rig.model, optimizer, ADAM)
    assert metrics["mtp_tokens"] == 6 and metrics["mtp_loss"] == 2
    assert rig.log.count("normalized_before_finalize") == 1
    assert executor._mtp_window.totals is None


def test_optim_step_applies_adam_params_and_clip(rig):
    optimizer = FakeOptimizer()
    rig.executor.optim_step(rig.args, rig.model, optimizer, {**ADAM, "grad_clip_norm": 0.0})
    group = optimizer.param_groups[0]
    assert group["lr"] == 1e-4 and group["betas"] == (0.9, 0.95) and group["eps"] == 1e-8
    assert group["weight_decay"] == 0.0, "wd_mult 0 (norm/bias group) masks the client's weight decay"
    assert optimizer.config.clip_grad == 0.0, "Tinker's 0.0 means no clipping"


def test_non_finite_grad_norm_vetoes_the_step(rig):
    optimizer = FakeOptimizer(grad_norm=float("nan"))
    rig.executor.forward_backward(rig.args, 1, rig.model, optimizer, {})
    metrics = rig.executor.optim_step(rig.args, rig.model, optimizer, ADAM)
    assert rig.model[0].companion.weight_version.item() == 0
    assert "step" not in optimizer.calls
    assert metrics["skipped"] == 1 and metrics["num_updates"] == 0
    assert metrics["grad_norm"] != metrics["grad_norm"]
    assert rig.log[-2:] == ["finalize", "zero_grads"], "vetoed grads are discarded, not kept for the next window"


@pytest.mark.parametrize("veto,tokens", [(True, 12), (False, 12), (False, 0)])
def test_assistant_advances_only_on_supervised_committed_policy_steps(rig, veto, tokens):
    optimizer = FakeOptimizer(grad_norm=float("nan") if veto else 0.5)
    events = []
    rig.model[0].online_draft = SimpleNamespace(
        prepare=lambda clip: {"draft_tokens": tokens},
        step=lambda params: events.append("step"),
        clear=lambda: events.append("clear"),
        updates=1,
    )
    rig.executor.forward_backward(rig.args, 1, rig.model, optimizer, {})
    metrics = rig.executor.optim_step(rig.args, rig.model, optimizer, ADAM)
    assert events == (["step", "clear"] if tokens and not veto else ["clear"])
    assert metrics["draft_tokens"] == tokens and ("draft_updates" in metrics) == (not veto)
    assert ("step" in optimizer.calls) == (not veto)


def test_remote_dirty_window_skips_draft_collectives_and_policy_step(rig, monkeypatch):
    executor = rig.executor
    optimizer = FakeOptimizer()
    events = []
    rig.model[0].online_draft = SimpleNamespace(
        prepare=lambda clip: pytest.fail("rank entered draft collectives"),
        clear=lambda: events.append("clear"),
    )
    executor.forward_backward(rig.args, 1, rig.model, optimizer, {})

    def remote_dirty(flag, *, op, group):
        assert flag.item() == 0 and op == torch.distributed.ReduceOp.MAX
        flag.fill_(1)

    monkeypatch.setattr(
        executor,
        "dist",
        SimpleNamespace(is_initialized=lambda: True, all_reduce=remote_dirty, ReduceOp=torch.distributed.ReduceOp),
    )
    monkeypatch.setattr(executor, "get_gloo_group", lambda: None)
    metrics = executor.optim_step(rig.args, rig.model, optimizer, ADAM)
    assert metrics["skipped"] == 1 and "step" not in optimizer.calls
    assert events == ["clear"] and not executor._state["dirty"]


def test_failed_unit_poisons_the_window(rig):
    optimizer = FakeOptimizer()

    def boom(*args, **kwargs):
        raise RuntimeError("cuda oom")

    sys.modules["miles.backends.megatron_utils.model"].run_forward_backward_pass = boom
    rig.executor.run_forward_backward_pass = boom
    with pytest.raises(RuntimeError):
        rig.executor.forward_backward(rig.args, 1, rig.model, optimizer, {})
    assert rig.executor._state["dirty"] is True

    metrics = rig.executor.optim_step(rig.args, rig.model, optimizer, ADAM)
    assert metrics["skipped"] == 1 and optimizer.calls == []
    assert rig.log[-1] == "zero_grads" and "finalize" not in rig.log
    assert rig.executor._state["dirty"] is False


def test_discard_grads_clears_pending_finalize(rig):
    optimizer = FakeOptimizer()
    rig.executor.forward_backward(rig.args, 1, rig.model, optimizer, {})
    rig.executor.discard_grads(rig.model, optimizer)
    assert rig.executor._state["pending_finalize"] is False
    rig.executor.optim_step(rig.args, rig.model, optimizer, ADAM)
    assert "finalize" not in rig.log, "nothing accumulated: no collective to run"


def test_forward_only_scores_without_touching_the_window(rig):
    optimizer = FakeOptimizer()
    out = rig.executor.forward_backward(rig.args, 1, rig.model, optimizer, {}, forward_only=True)
    param = rig.model[0].params_with_grad[0]
    assert param.grad_added_to_main_grad and param.main_grad.item() == 5.0
    assert [d["sample_index"] for d in out["per_datum"]] == [0]
    assert rig.log == ["fwd"], "no grad bookkeeping and no deferred finalize for a scoring pass"
    assert rig.executor._state["pending_finalize"] is False


def test_save_state_writes_a_synchronous_checkpoint_and_the_gateway_metadata(rig, tmp_path):
    root = tmp_path / "weights"
    written = rig.executor.save_state(
        rig.args,
        rig.model,
        FakeOptimizer(),
        root=str(root),
        name="step-1",
        tenant_digest="tenant-digest",
        parametrization_fields={"base_model": "test-model", "lora_rank": 0, "lora_alpha": 0.0},
    )
    assert rig.log == [f"save:{rig.executor.SAVE_ITERATION}:{written.path}"], "Megatron saves into the checkpoint dir"
    assert json.loads((written.path / "full_checkpoint.json").read_text())["train_mode"] == "full"
    assert (rig.args.backend.save, rig.args.backend.async_save) == ("/native", True), "args restored after the save"


def test_load_state_without_optimizer_gives_a_fresh_optimizer(rig):
    optimizer = FakeOptimizer()
    rig.executor.load_state(rig.args, rig.model, optimizer, "/ckpt/weights/step-1", load_optimizer=False)
    assert rig.log == [
        "load_checkpoint",
        "reset_optimizer_state:['chunked_optimizer_state_offload', 'stream_optimizer_state_to_disk']",
        "zero_grads",
    ]
    assert optimizer.calls == ["reload_model_params"], "masters refreshed from the loaded weights"
    assert CHECKPOINT_LOAD_FIELDS.isdisjoint(vars(rig.args.backend))
    assert rig.executor._state["pristine"] is False


def test_reset_to_base_is_a_no_op_on_pristine_weights(rig):
    optimizer = FakeOptimizer()
    rig.executor.reset_to_base(rig.args, rig.model, optimizer)
    assert rig.log == ["zero_grads"] and optimizer.calls == [], "nothing trained yet: keep the startup state"


def test_reset_to_base_reloads_the_startup_weights_after_training(rig):
    optimizer = FakeOptimizer()
    rig.executor.optim_step(rig.args, rig.model, optimizer, ADAM)
    rig.log.clear()
    optimizer.calls.clear()

    rig.executor.reset_to_base(rig.args, rig.model, optimizer)
    assert rig.log == [
        "zero_grads",
        "load_checkpoint",
        "reset_optimizer_state:['chunked_optimizer_state_offload', 'stream_optimizer_state_to_disk']",
    ]
    assert optimizer.calls == ["reload_model_params"]
    assert (rig.executor._state["num_updates"], rig.executor._state["pristine"]) == (0, True)
    assert CHECKPOINT_LOAD_FIELDS.isdisjoint(vars(rig.args.backend))


def test_failed_checkpoint_restores_frozen_backend(rig, monkeypatch, tmp_path):
    backend = rig.args.backend

    def fail(*args):
        assert not backend.async_save and backend.save != "/native"
        raise RuntimeError("checkpoint write failed")

    monkeypatch.setattr(rig.executor, "save", fail)
    with pytest.raises(RuntimeError, match="checkpoint write failed"):
        rig.executor.save_state(
            rig.args,
            rig.model,
            FakeOptimizer(),
            root=str(tmp_path),
            name="broken",
            tenant_digest="tenant",
            parametrization_fields={},
        )
    assert (backend.save, backend.async_save) == ("/native", True)
    with pytest.raises(AttributeError, match="immutable"):
        backend.save = "/invalid"


def test_resume_uses_runtime_only_load_fields_and_optimizer(rig, monkeypatch):
    optimizer = FakeOptimizer()
    backend = rig.args.backend

    def resume(model, opt, scheduler, **kwargs):
        assert opt is optimizer and backend.load == "/resume"
        assert not backend.finetune and not backend.no_load_optim
        assert backend.no_load_rng and backend.ckpt_step is None

    monkeypatch.setattr(rig.executor, "load_checkpoint", resume)
    rig.executor.load_state(rig.args, rig.model, optimizer, "/resume", load_optimizer=True)
    assert CHECKPOINT_LOAD_FIELDS.isdisjoint(vars(backend))
    assert not optimizer.calls
