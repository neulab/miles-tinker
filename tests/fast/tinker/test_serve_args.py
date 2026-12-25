"""Serve-entry configuration of the Tinker gateway modes."""

from argparse import Namespace

import pytest

from miles.tinker.arguments import configure_tinker_args, validate_tinker_args


def _full_args(**overrides) -> Namespace:
    defaults = dict(
        train_backend="megatron",
        tinker_train_mode="full",
        multi_lora_n_adapters=0,
        lora_rank=0,
        exclude_modules=None,
        target_modules=None,
        overlap_grad_reduce=False,
        overlap_param_gather=False,
        colocate=False,
        offload_train=False,
        use_dynamic_batch_size=True,
        calculate_per_token_loss=False,
        pause_generation_mode="retract",
        check_for_nan_in_loss_and_grad=True,
        use_precision_aware_optimizer=False,
    )
    return Namespace(**{**defaults, **overrides})


def test_full_mode_accepts_the_recipe_and_disables_the_ddp_nan_check():
    args = _full_args()
    configure_tinker_args(args)
    assert args.check_for_nan_in_loss_and_grad is False, "optim_step vetoes non-finite steps instead"
    assert args.target_modules is None, "full fine-tuning must not configure LoRA targets"
    assert args.tinker_lora_groups == ["attn", "mlp", "unembed"]


@pytest.mark.parametrize(
    "overrides",
    [
        dict(use_dynamic_batch_size=False),
        dict(use_precision_aware_optimizer=True),
        dict(calculate_per_token_loss=True),
    ],
    ids=lambda overrides: next(iter(overrides)),
)
def test_full_mode_rejects_settings_that_break_accumulation(overrides):
    with pytest.raises(AssertionError):
        configure_tinker_args(_full_args(**overrides))


@pytest.mark.parametrize(
    "field,value",
    [
        ("multi_lora_n_adapters", 2),
        ("lora_rank", 8),
        ("overlap_grad_reduce", True),
        ("overlap_param_gather", True),
        ("colocate", True),
        ("offload_train", True),
    ],
)
def test_full_mode_checks_final_settings_after_preprocessing(field, value):
    args = _full_args()
    configure_tinker_args(args)
    args.raw_megatron = Namespace(base_args={})
    if field.startswith("overlap_"):
        args.raw_megatron.base_args[field] = value
    else:
        setattr(args, field, value)
    with pytest.raises(ValueError):
        validate_tinker_args(args)


def test_full_mode_forces_retract_pausing():
    args = _full_args(pause_generation_mode="in_place")
    configure_tinker_args(args)
    assert args.pause_generation_mode == "retract", "a full-weight push must drop the prefix cache"


def test_lora_mode_selects_the_target_groups():
    args = _full_args(tinker_train_mode="lora", multi_lora_n_adapters=2, target_modules="attn,mlp")
    configure_tinker_args(args)
    assert args.tinker_lora_groups == args.target_modules == ["attn", "mlp"]


def test_trainer_config_preserves_tinker_train_mode_and_selects_full_actors():
    from miles.ray.specs.train import ACTOR_ROLE, _trainer_worker_class
    from miles.utils.args.runtime import TrainerConfig

    assert TrainerConfig.model_fields["tinker_critic_head_only"].default is False
    assert "tinker_train_mode" in TrainerConfig.model_fields
    assert "tinker_r3_check" in TrainerConfig.model_fields

    titan_cfg = Namespace(trainer_role=ACTOR_ROLE, train_backend="torchtitan", tinker_train_mode="full")
    assert _trainer_worker_class(titan_cfg) == "miles.backends.torchtitan_utils.full.actor.FullTorchTitanTinkerTrainRayActor"

    megatron_cfg = Namespace(trainer_role=ACTOR_ROLE, train_backend="megatron", tinker_train_mode="full")
    assert _trainer_worker_class(megatron_cfg) == "miles.backends.megatron_utils.full.actor.FullTinkerTrainRayActor"


def test_configure_tinker_args_auto_generates_sglang_admin_api_key(monkeypatch):
    monkeypatch.delenv("SGLANG_ADMIN_API_KEY", raising=False)
    args = _full_args(sglang_admin_api_key=None, rollout_external=False)
    configure_tinker_args(args)
    assert isinstance(args.sglang_admin_api_key, str) and len(args.sglang_admin_api_key) == 32

    explicit = _full_args(sglang_admin_api_key="my-secret", rollout_external=False)
    configure_tinker_args(explicit)
    assert explicit.sglang_admin_api_key == "my-secret"
