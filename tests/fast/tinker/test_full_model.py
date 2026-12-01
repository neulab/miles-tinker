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
from types import SimpleNamespace

import pytest
import torch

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


class FakeModelChunk:
    def __init__(self) -> None:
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
    args = rig_args = Namespace()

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
        save=lambda _args, iteration, model, optimizer, sched: log.append(f"save:{iteration}:{rig_args.save}"),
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
        "miles.backends.megatron_utils.lora.optimizer": _module(
            "miles.backends.megatron_utils.lora.optimizer",
            reset_grad_metadata_keep_grads=lambda model: log.append("reset_grad_metadata"),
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
        load="/base",
        mfu_peak_tflops=None,
        stream_optimizer_state_to_disk=False,
        chunked_optimizer_state_offload=False,
    )
    rig = SimpleNamespace(executor=executor, log=log, config=config, args=args, model=[FakeModelChunk()])
    yield rig
    for name in (EXECUTOR, "miles.backends.megatron_utils.full"):
        sys.modules.pop(name, None)


def test_units_defer_finalize_and_optim_step_runs_it_once(rig):
    optimizer = FakeOptimizer()
    for unit_id in (1, 2):
        out = rig.executor.forward_backward(rig.args, unit_id, rig.model, optimizer, {})
        assert out["metrics"] == {"loss": 1.0}
    assert [d["sample_index"] for d in out["per_datum"]] == [0]
    assert rig.log == ["reset_grad_metadata", "fwd_bwd", "reset_grad_metadata", "fwd_bwd"], "no collective per batch"
    assert rig.executor._state["pending_finalize"] is True

    metrics = rig.executor.optim_step(rig.args, rig.model, optimizer, ADAM)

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
    assert "step" not in optimizer.calls
    assert metrics["skipped"] == 1 and metrics["num_updates"] == 0
    assert metrics["grad_norm"] != metrics["grad_norm"]
    assert rig.log[-2:] == ["finalize", "zero_grads"], "vetoed grads are discarded, not kept for the next window"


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
    assert [d["sample_index"] for d in out["per_datum"]] == [0]
    assert rig.log == ["fwd"], "no grad bookkeeping and no deferred finalize for a scoring pass"
    assert rig.executor._state["pending_finalize"] is False


def test_save_state_writes_a_synchronous_checkpoint_and_the_gateway_metadata(rig, tmp_path):
    rig.args.save = "/native"
    rig.args.async_save = True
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
    assert (rig.args.save, rig.args.async_save) == ("/native", True), "args restored after the save"


def test_load_state_without_optimizer_gives_a_fresh_optimizer(rig):
    rig.args.load, rig.args.finetune, rig.args.no_load_optim, rig.args.no_load_rng, rig.args.ckpt_step = (
        "/base",
        True,
        True,
        True,
        None,
    )
    optimizer = FakeOptimizer()
    rig.executor.load_state(rig.args, rig.model, optimizer, "/ckpt/weights/step-1", load_optimizer=False)
    assert rig.log == [
        "load_checkpoint",
        "reset_optimizer_state:['chunked_optimizer_state_offload', 'stream_optimizer_state_to_disk']",
        "zero_grads",
    ]
    assert optimizer.calls == ["reload_model_params"], "masters refreshed from the loaded weights"
    assert rig.args.load == "/base", "args restored after the load"
    assert rig.executor._state["pristine"] is False


def test_reset_to_base_is_a_no_op_on_pristine_weights(rig):
    optimizer = FakeOptimizer()
    rig.executor.reset_to_base(rig.args, rig.model, optimizer)
    assert rig.log == ["zero_grads"] and optimizer.calls == [], "nothing trained yet: keep the startup state"


def test_reset_to_base_reloads_the_startup_weights_after_training(rig):
    rig.args.finetune, rig.args.no_load_optim, rig.args.no_load_rng = False, False, False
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
    assert (rig.args.finetune, rig.args.no_load_optim, rig.args.no_load_rng) == (False, False, False)
