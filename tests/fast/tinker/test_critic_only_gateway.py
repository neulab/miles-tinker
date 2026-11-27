"""A critic-only Tinker gateway (--tinker-model-role critic): one critic in slot 0, no policy, no sampling, no
inference engines, router or session server, and its own perf log."""

import asyncio
from argparse import Namespace
from pathlib import Path

import httpx
import pytest
from tests.fast.tinker.harness import created_model, make_service

from miles.tinker.core.types import UserInputError
from miles.tinker.runtime import CRITIC_PERF_LOG_NAME, PERF_LOG_NAME, MilesBackend
from miles.tinker.server.app import build_app


@pytest.fixture
async def critic_service():
    service = make_service(train_mode="full", n_slots=1, model_role="critic")
    run_task = asyncio.create_task(service.run())
    yield service
    for task in (run_task, getattr(service, "_sweep_task", None)):
        if task is not None:
            task.cancel()


# -------- service --------


async def test_a_model_created_without_a_role_is_the_critic(critic_service):
    model_id = await created_model(critic_service, lora_config=None)
    record = critic_service.models[model_id]
    assert (record.model_role, record.slot, record.is_lora) == ("critic", 0, False)
    assert critic_service.backend.named("load_slot")[0]["slot"] == 0


async def test_an_explicit_critic_role_is_accepted(critic_service):
    model_id = await created_model(critic_service, lora_config=None, model_role="critic")
    assert critic_service.models[model_id].model_role == "critic"


async def test_a_policy_is_refused(critic_service):
    with pytest.raises(UserInputError, match="serves only a critic"):
        critic_service.create_model("tenant", {"base_model": "base", "model_role": "policy"})
    assert critic_service.models == {}


async def test_a_second_critic_finds_no_slot(critic_service):
    await created_model(critic_service, lora_config=None)
    with pytest.raises(UserInputError, match="critic-only gateway serves one critic at a time"):
        critic_service.create_model("tenant", {"base_model": "base"})


async def test_sampling_is_refused(critic_service):
    with pytest.raises(UserInputError, match="samples nothing"):
        critic_service.create_sampling_session("tenant", {"base_model": "base"})


@pytest.mark.parametrize(
    "overrides, message",
    [
        (dict(train_mode="lora", n_slots=2), "one full-finetuned critic"),
        (dict(train_mode="full", n_slots=2, enable_critic=True), "one full-finetuned critic"),
        (dict(train_mode="full", n_slots=2), "requires 1 slots"),
        (dict(train_mode="full", n_slots=1, model_role="judge"), "policy or critic"),
    ],
)
def test_the_gateway_config_is_checked(overrides, message):
    with pytest.raises(ValueError, match=message):
        make_service(**{"model_role": "critic", **overrides})


async def test_policy_gateways_keep_their_behaviour():
    service = make_service(train_mode="full", n_slots=1)
    with pytest.raises(UserInputError, match="does not support critic models"):
        service.create_model("tenant", {"base_model": "base", "model_role": "critic"})
    service.create_sampling_session("tenant", {"base_model": "base"})


# -------- capabilities --------


@pytest.mark.parametrize(
    "config, critic, roles, sampleable",
    [
        (dict(train_mode="full", n_slots=1, model_role="critic"), True, ["critic"], False),
        (dict(train_mode="full", n_slots=1), False, ["policy"], True),
        (dict(train_mode="full", n_slots=2, enable_critic=True), True, ["policy", "critic"], True),
    ],
)
async def test_capabilities_say_what_the_gateway_serves(config, critic, roles, sampleable):
    transport = httpx.ASGITransport(app=build_app(make_service(**config)))
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as http:
        capabilities = (await http.get("/api/v1/get_server_capabilities")).json()
    assert capabilities["extensions"]["critic"] is critic
    assert capabilities["extensions"]["model_roles"] == roles
    assert capabilities["supported_models"][0]["sampleable"] is sampleable


# -------- backend --------


class RecordingTrainer:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def __getattr__(self, name):
        async def call(**kwargs):
            self.calls.append(name)

        return call


def _backend_args(tmp_path: Path, **overrides) -> Namespace:
    defaults = dict(
        actor_num_nodes=1,
        actor_num_gpus_per_node=2,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        tinker_train_mode="full",
        tinker_checkpoint_root=str(tmp_path),
        tinker_model_role="critic",
    )
    return Namespace(**{**defaults, **overrides})


async def test_a_critic_backend_pushes_no_weights_and_samples_nothing(tmp_path):
    trainer = RecordingTrainer()
    backend = MilesBackend(_backend_args(tmp_path), trainer, None, role="critic")
    await backend.warmup()
    assert trainer.calls == [], "a critic has no engines to make visible"
    with pytest.raises(UserInputError, match="no inference engines"):
        await backend.sample({}, None)


@pytest.mark.parametrize("role, log_name", [("critic", CRITIC_PERF_LOG_NAME), ("policy", PERF_LOG_NAME)])
def test_a_critic_only_gateway_logs_apart_in_a_shared_root(tmp_path, role, log_name):
    backend = MilesBackend(_backend_args(tmp_path, tinker_model_role=role), RecordingTrainer(), None, role=role)
    assert backend.perf_log_path == tmp_path / log_name


# -------- cluster layout --------


def _cluster_args(**overrides) -> Namespace:
    defaults = dict(
        actor_num_nodes=1,
        actor_num_gpus_per_node=2,
        critic_num_nodes=1,
        critic_num_gpus_per_node=2,
        rollout_num_gpus=0,
        eval_num_gpus=0,
        debug_train_only=False,
        debug_rollout_only=False,
        rollout_external=False,
        colocate=False,
        tinker_model_role="critic",
        indep_dp=False,
        train_backend="megatron",
        use_fault_tolerance=False,
        offload_train=False,
        train_env_vars={},
        dumper_source_patcher_config_train=None,
        kl_coef=0.0,
        use_opd=False,
    )
    return Namespace(**{**defaults, **overrides})


def test_a_critic_only_gateway_places_only_its_training_gpus():
    from miles.ray.placement_group import _get_placement_group_layout

    assert _get_placement_group_layout(_cluster_args()) == (2, 0)


def test_a_critic_only_gateway_launches_no_router_engines_or_session_server():
    from miles.ray.specs import inference

    args = _cluster_args()
    assert inference.specs_router(args) == []
    assert inference.specs_inference_engine(args) == []


def test_a_critic_only_gateway_launches_the_critic_trainer_alone():
    from miles.ray.specs.train import compute_trainer_pool_id, specs_trainer

    specs = specs_trainer(_cluster_args())
    assert [spec.name for spec in specs] == [compute_trainer_pool_id("critic")]
    assert specs[0].scheduling.num_workers_per_cell == 2


# -------- GPU counts --------


@pytest.mark.parametrize(
    "given, expected",
    [
        # --critic-num-* size a critic-only gateway, also when --actor-num-* keep their defaults
        (dict(critic_num_nodes=1, critic_num_gpus_per_node=2), (1, 2)),
        (dict(critic_num_nodes=None, critic_num_gpus_per_node=None), (1, 8)),
        (dict(critic_num_nodes=None, critic_num_gpus_per_node=4), (1, 4)),
    ],
)
def test_critic_gpu_counts_are_set_before_the_world_size(given, expected):
    from miles.utils.arguments import _apply_critic_only_gpu_counts

    args = Namespace(tinker_model_role="critic", actor_num_nodes=1, actor_num_gpus_per_node=8, **given)
    _apply_critic_only_gpu_counts(args)
    assert (args.actor_num_nodes, args.actor_num_gpus_per_node) == expected
    assert (args.critic_num_nodes, args.critic_num_gpus_per_node) == expected


def test_policy_gateways_keep_their_gpu_counts():
    from miles.utils.arguments import _apply_critic_only_gpu_counts

    args = Namespace(
        tinker_model_role="policy",
        actor_num_nodes=1,
        actor_num_gpus_per_node=8,
        critic_num_nodes=None,
        critic_num_gpus_per_node=2,
    )
    _apply_critic_only_gpu_counts(args)
    assert (args.actor_num_gpus_per_node, args.critic_num_gpus_per_node) == (8, 2)
