import asyncio
import json
from types import SimpleNamespace

import pytest
import serve_tinker
from tests.fast.fixtures.serve_tinker_fakes import tinker_startup

from miles.backends.megatron_utils.megatron_config import resolve_megatron_config
from miles.ray.placement_group import _compute_trainer_num_gpus
from miles.ray.specs.train import _trainer_worker_class, compute_trainer_configs
from miles.tinker.runtime import MilesBackend, take_checkpoint_root
from miles.utils import http_utils
from miles.utils.async_utils import with_disposer
from tinker import types as tinker_types

_ = tinker_startup


class TestServe:
    async def test_observed_engines_initialize_a_client_that_can_sample(self, tinker_startup: SimpleNamespace) -> None:
        """A gateway starting with unknown topology can sample after its engines initialize."""
        args = tinker_startup.args
        assert args.inference_runtime_mut_state.engine_count == 0

        await with_disposer(serve_tinker.serve, args)

        assert tinker_startup.trainer.request.ckpt_load_config.load == "base-model"
        assert not tinker_startup.trainer.request.ckpt_load_config.resume_from_ckpt
        assert args.inference_runtime_mut_state.engine_count == 2
        assert not http_utils._http_clients
        assert http_utils._client_concurrency == 24
        result = await MilesBackend(
            trainer=tinker_startup.trainer, router_url="http://router:30000", lora_layout=None
        ).sample(
            payload={
                "prompt_tokens": [1, 2],
                "num_samples": 1,
                "sampling_params": tinker_types.SamplingParams(max_tokens=1).model_dump(),
                "prompt_logprobs": False,
                "topk_prompt_logprobs": 0,
            },
            lora_name=None,
        )

        assert not http_utils._http_clients[asyncio.get_running_loop()].is_closed
        assert result == {"sequences": [{"tokens": [42], "logprobs": [-0.25], "stop_reason": "length"}]}
        [request] = tinker_startup.requests
        assert request.method == "POST"
        assert str(request.url) == "http://router:30000/generate"
        assert json.loads(request.content)["input_ids"] == [1, 2]

    async def test_trainer_receives_tracking_ids_initialized_by_orchestration(
        self, tinker_startup: SimpleNamespace
    ) -> None:
        """The trainer request captures tracking run IDs only after orchestration initializes them."""
        assert tinker_startup.args.wandb_run_id is None
        assert tinker_startup.args.mlflow_run_id is None

        await with_disposer(serve_tinker.serve, tinker_startup.args)

        assert len(tinker_startup.orchestration_calls) == 1
        assert tinker_startup.trainer.request.wandb_run_id == "initialized-wandb-run"
        assert tinker_startup.trainer.request.mlflow_run_id == "initialized-mlflow-run"
        assert tinker_startup.trainer.request.ckpt_load_config.load == "base-model"

    async def test_topology_query_failure_disposes_the_initialized_controller(
        self, tinker_startup: SimpleNamespace
    ) -> None:
        """A failed topology query still cleans up the controller that started its engines."""
        tinker_startup.controller.state_error = RuntimeError("topology unavailable")

        with pytest.raises(RuntimeError, match="topology unavailable"):
            await with_disposer(serve_tinker.serve, tinker_startup.args)

        assert tinker_startup.controller.disposed
        assert http_utils._http_clients == {}
        assert http_utils._client_concurrency == 0

    async def test_a_save_flag_is_rejected_before_startup(self, tinker_startup: SimpleNamespace) -> None:
        """serve() checks the final arguments, since --custom-config-path merges after preprocessing."""
        tinker_startup.args.save = "/ckpt"

        with pytest.raises(AssertionError, match="--save"):
            await with_disposer(serve_tinker.serve, tinker_startup.args)

        assert tinker_startup.orchestration_calls == []

    async def test_different_resolved_trainer_base_is_rejected_before_startup(
        self, tinker_startup: SimpleNamespace
    ) -> None:
        """A resolved trainer base differing from the engine base prevents gateway startup."""
        tinker_startup.args.ref_load = "other-model"

        with pytest.raises(AssertionError, match="same frozen HF base"):
            await with_disposer(serve_tinker.serve, tinker_startup.args)

        assert not tinker_startup.orchestration_calls
        assert not tinker_startup.controller.initialized
        assert tinker_startup.trainer.request is None

    async def test_a_second_gateway_on_the_root_fails_before_startup(
        self, tinker_startup: SimpleNamespace, tmp_path
    ) -> None:
        tinker_startup.args.tinker_checkpoint_root = str(tmp_path)
        held = take_checkpoint_root(str(tmp_path))
        try:
            with pytest.raises(RuntimeError, match="another process already commits"):
                await with_disposer(serve_tinker.serve, tinker_startup.args)
        finally:
            held.close()

        assert not tinker_startup.orchestration_calls
        assert not tinker_startup.controller.initialized
        assert tinker_startup.trainer.request is None


class TestTrainerTokenBudget:
    @pytest.mark.parametrize(
        "context_parallel_size,local_budget,rejected", [(1, 1, False), (2, 1, True), (2, 3, False)]
    )
    async def test_zigzag_rounding_uses_raw_backend_context_parallelism(
        self, tinker_startup: SimpleNamespace, context_parallel_size: int, local_budget: int, rejected: bool
    ) -> None:
        """Only context-parallel training requires a budget large enough for two local zigzag chunks."""
        args = tinker_startup.args
        args.max_tokens_per_gpu = local_budget
        args.data_pad_size_multiplier = 1
        args.raw_megatron.base_args["context_parallel_size"] = context_parallel_size
        assert "context_parallel_size" not in vars(args)

        if rejected:
            with pytest.raises(AssertionError, match="at least one padding block"):
                await with_disposer(serve_tinker.serve, args)
            assert not tinker_startup.orchestration_calls
            assert not tinker_startup.controller.initialized
            assert tinker_startup.trainer.request is None
        else:
            await with_disposer(serve_tinker.serve, args)
            assert tinker_startup.trainer.request is not None


def _critic_args(tinker_startup):
    args = tinker_startup.args
    vars(args).update(
        tinker_model_role="critic",
        tinker_critic_head_only=False,
        tinker_train_mode="full",
        multi_lora=False,
        lora_rank=0,
        multi_lora_n_adapters=0,
        critic_num_nodes=2,
        critic_num_gpus_per_node=8,
        use_critic=False,
        megatron_config=None,
        qkv_format="thd",
        allgather_cp=False,
        custom_model_provider_path=None,
        debug_rollout_only=False,
        critic_load=None,
        critic_save=None,
        rollout_num_gpus=None,
        eval_num_gpus=0,
        rollout_external=False,
        colocate=False,
        offload_train=False,
        indep_dp=False,
        fused_lm_head_logprobs=False,
        log_probs_backend="torch",
        enable_mtp_training=False,
        use_rollout_routing_replay=False,
        rollout_top_logprobs_num=0,
    )
    args.raw_megatron.base_args.update(tensor_model_parallel_size=2, context_parallel_size=2)
    args.raw_megatron = resolve_megatron_config(args, base_args=args.raw_megatron.base_args)
    return args


@pytest.mark.parametrize(
    "field,value",
    [
        ("offload_train", True),
        ("allgather_cp", True),
        ("use_rollout_routing_replay", True),
        ("rollout_num_gpus", 1),
        ("enable_mtp_training", True),
        ("fused_lm_head_logprobs", True),
        ("critic_num_gpus_per_node", 3),
        ("critic_num_nodes", 0),
        ("tinker_critic_num_bins", 0),
        ("tinker_critic_head_init_std", -0.01),
        ("tinker_critic_head_init_std", float("nan")),
        ("tinker_critic_head_init_std", float("inf")),
        ("tinker_train_mode", "lora"),
        ("train_backend", "torchtitan"),
    ],
)
async def test_invalid_critic_settings_fail_before_startup(tinker_startup, field, value):
    args = _critic_args(tinker_startup)
    setattr(args, field, value)
    with pytest.raises(ValueError):
        await with_disposer(serve_tinker.serve, args)
    assert not tinker_startup.orchestration_calls


@pytest.mark.parametrize(
    "override",
    [{}, {"tinker_critic_head_only": True}, {"tinker_critic_num_bins": 2}, {"tinker_critic_head_init_std": 0.02}],
)
async def test_lm_critic_rejects_tp_and_value_head_options(tinker_startup, override):
    args = _critic_args(tinker_startup)
    args.tinker_critic_head = "lm"
    if override:
        args.raw_megatron.base_args["tensor_model_parallel_size"] = 1
        vars(args).update(override)
    with pytest.raises(ValueError, match="--tinker-critic-head lm"):
        await with_disposer(serve_tinker.serve, args)
    assert not tinker_startup.orchestration_calls


@pytest.mark.parametrize("head,head_only", [("value", False), ("value", True), ("lm", False)])
async def test_standalone_critic_uses_only_its_allocation(tinker_startup, monkeypatch, head, head_only):
    args = _critic_args(tinker_startup)
    args.tinker_critic_head = head
    args.tinker_critic_head_only = head_only
    if head == "lm":
        args.raw_megatron.base_args["tensor_model_parallel_size"] = 1
    else:
        args.tinker_critic_num_bins = 101
    assert _compute_trainer_num_gpus(args) == 16
    assert [t.role for t in compute_trainer_configs(args)] == ["critic"]
    assert _trainer_worker_class(SimpleNamespace(trainer_role="critic", **vars(args))).endswith(
        "FullTinkerTrainRayActor"
    )
    monkeypatch.setattr(serve_tinker, "compute_trainer_configs", compute_trainer_configs)
    monkeypatch.setattr(serve_tinker, "create_trainer_handles", lambda *a, **kw: {"critic": tinker_startup.trainer})
    config = serve_tinker.load_hf_config(None)
    config.get_text_config().hidden_size = 2560
    monkeypatch.setattr(serve_tinker, "load_hf_config", lambda _: config)
    services = []

    def build_app(service):
        services.append(service)
        return None

    monkeypatch.setattr(serve_tinker, "build_app", build_app)
    await with_disposer(serve_tinker.serve, args)
    assert not tinker_startup.controller.initialized
    assert services[0].config.model_role == "critic"
    assert services[0].config.critic_head_only is head_only
    assert services[0].config.critic_head == head
    assert services[0].config.critic_num_bins == args.tinker_critic_num_bins
    assert services[0].backend.dp_size == (8 if head == "lm" else 4)
    assert services[0].backend.inference_controller is None
