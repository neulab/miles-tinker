import logging
import os
import secrets

from miles.utils.lora.hf_lora_targets import LORA_TARGET_GROUPS, parse_lora_targets

logger = logging.getLogger(__name__)


def _ensure_sglang_admin_api_key(args) -> None:
    """SGLang's ADMIN_FORCE routes (weight updates, pause/continue, LoRA load) return 403 unless
    the server is started with ``--admin-api-key``; generate an ephemeral internal token when unset."""
    if (
        hasattr(args, "sglang_admin_api_key")
        and not args.sglang_admin_api_key
        and not getattr(args, "rollout_external", False)
    ):
        args.sglang_admin_api_key = os.environ.get("SGLANG_ADMIN_API_KEY") or secrets.token_hex(16)


def configure_tinker_args(args):
    _ensure_sglang_admin_api_key(args)
    if getattr(args, "tinker_train_mode", "lora") == "full":
        assert args.train_backend in (
            "megatron",
            "torchtitan",
        ), f"Tinker full mode requires megatron or torchtitan backend, got {args.train_backend!r}"
        _configure_full_fine_tuning(args)
        # commands ship one work unit at a time; its size is the batch size
        args.use_dynamic_global_batch_size = True
        args.delay_split_train_data_by_dp = True
        return
    assert args.train_backend == "megatron", "Tinker LoRA mode requires the Megatron backend"
    assert args.exclude_modules is None, "Tinker selects complete training groups; --exclude-modules is not supported"
    groups = parse_lora_targets(args.target_modules)
    if groups is None:
        groups = list(LORA_TARGET_GROUPS)
    assert set(groups) <= set(LORA_TARGET_GROUPS), "Tinker --target-modules accepts only attn,mlp,unembed groups"
    args.tinker_lora_groups = groups
    args.target_modules = groups
    # commands ship one work unit at a time; its size is the batch size
    args.use_dynamic_global_batch_size = True
    args.delay_split_train_data_by_dp = True


def _configure_full_fine_tuning(args) -> None:
    """Constraints of the full fine-tuning trainer."""
    assert (
        not args.multi_lora_n_adapters
    ), "--tinker-train-mode full trains the base weights; drop --multi-lora-n-adapters"
    assert not args.lora_rank, "--tinker-train-mode full does not take --lora-rank"
    assert not args.colocate and not args.offload_train, (
        "--tinker-train-mode full keeps accumulated gradients in GPU buffers between calls; "
        "--offload-train (implied by --colocate) is not supported"
    )
    assert (
        args.use_dynamic_batch_size
    ), "--tinker-train-mode full requires --use-dynamic-batch-size --max-tokens-per-gpu"
    assert not args.calculate_per_token_loss, "Tinker losses are exact sums; drop --calculate-per-token-loss"
    if args.train_backend == "megatron":
        assert not args.overlap_grad_reduce and not args.overlap_param_gather, (
            "--tinker-train-mode full accumulates gradients across forward_backward calls by deferring "
            "finalize_model_grads to optim_step; --overlap-grad-reduce / --overlap-param-gather are not supported"
        )
        assert not getattr(args, "use_precision_aware_optimizer", False), (
            "--tinker-train-mode full resets Adam moments in place on load_state and reset_to_base; "
            "--use-precision-aware-optimizer (scaled master params) is not supported"
        )
        if getattr(args, "check_for_nan_in_loss_and_grad", False):
            # Megatron's DDP nan check raises inside the grad sync and kills the trainer; optim_step vetoes instead
            logger.info(
                "--tinker-train-mode full: disabling check_for_nan_in_loss_and_grad (non-finite steps are vetoed)"
            )
            args.check_for_nan_in_loss_and_grad = False
    if args.pause_generation_mode == "in_place":
        # a full-weight push invalidates every cached KV entry; in_place keeps the prefix cache
        logger.warning(
            "--tinker-train-mode full pushes the base weights on every sampler save; overriding "
            "--pause-generation-mode in_place with retract so engines drop their prefix cache"
        )
        args.pause_generation_mode = "retract"
    # gateway metadata only: full fine-tuning trains every weight
    args.tinker_lora_groups = list(LORA_TARGET_GROUPS)


def validate_tinker_args(args):
    """Checks on the final arguments; preprocessing runs before --custom-config-path is merged."""
    kl_coef = float(getattr(args, "tinker_kl_coef", 0.0) or 0.0)
    assert kl_coef >= 0.0, f"--tinker-kl-coef must be >= 0, got {kl_coef}"
    if kl_coef:
        assert getattr(args, "tinker_train_mode", "lora") == "full", (
            "--tinker-kl-coef needs --tinker-train-mode full: the reference is the starting base weights "
            "(a LoRA slot's reference would be the base model with the adapter off)"
        )
        assert getattr(args, "train_backend", "megatron") == "megatron", "--tinker-kl-coef is implemented for Megatron"
        logger.info(f"Tinker KL penalty to the starting weights: coef={kl_coef} type={args.tinker_kl_type}")
    # --save-interval and the other save-loop flags already require --save in miles_validate_args
    for flag, value in (("--save", args.save), ("--save-hf", args.save_hf)):
        assert value is None, f"Tinker does not support {flag}; checkpoints are saved through the Tinker API"
    assert args.tinker_checkpoint_root, "Tinker requires --tinker-checkpoint-root"
