import logging
import math
import os
import secrets

from miles.utils.args.configs.tinker import is_tinker_critic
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


def critic_world_size(args) -> int:
    if (args.critic_num_nodes or 0) <= 0 or (args.critic_num_gpus_per_node or 0) <= 0:
        raise ValueError("Set --critic-num-nodes and --critic-num-gpus-per-node for the critic server")
    return args.critic_num_nodes * args.critic_num_gpus_per_node


def configure_tinker_args(args):
    if not is_tinker_critic(args):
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
    """Configure full fine-tuning before Miles resolves the backend arguments."""
    assert (
        args.use_dynamic_batch_size
    ), "--tinker-train-mode full requires --use-dynamic-batch-size --max-tokens-per-gpu"
    assert not args.calculate_per_token_loss, "Tinker losses are exact sums; drop --calculate-per-token-loss"
    if args.train_backend == "megatron":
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
    # Gateway metadata only for rank-zero training.
    args.tinker_lora_groups = list(LORA_TARGET_GROUPS)


def validate_tinker_args(args):
    """Checks on the final arguments; preprocessing runs before --custom-config-path is merged."""
    if getattr(args, "tinker_train_mode", "lora") == "full":
        _validate_full_fine_tuning(args)
    if is_tinker_critic(args):
        _validate_critic(args)
    elif args.tinker_critic_head != "value":
        raise ValueError("--tinker-critic-head requires --tinker-model-role critic")
    elif getattr(args, "tinker_critic_head_only", False):
        raise ValueError("--tinker-critic-head-only requires --tinker-model-role critic")
    elif args.tinker_critic_num_bins != 1:
        raise ValueError("--tinker-critic-num-bins requires --tinker-model-role critic")
    elif args.tinker_critic_head_init_std is not None:
        raise ValueError("--tinker-critic-head-init-std requires --tinker-model-role critic")
    # --save-interval and the other save-loop flags already require --save in miles_validate_args
    for flag, value in (("--save", args.save), ("--save-hf", args.save_hf)):
        assert value is None, f"Tinker does not support {flag}; checkpoints are saved through the Tinker API"
    assert args.tinker_checkpoint_root, "Tinker requires --tinker-checkpoint-root"


def _validate_full_fine_tuning(args) -> None:
    if args.multi_lora_n_adapters or args.lora_rank:
        raise ValueError("--tinker-train-mode full requires dropping --multi-lora-n-adapters and --lora-rank")
    if args.colocate or args.offload_train:
        raise ValueError(
            "Full fine-tuning keeps gradients on GPU between calls. Disable --colocate and --offload-train"
        )
    if args.train_backend == "megatron":
        backend = args.raw_megatron.base_args
        if backend.get("overlap_grad_reduce") or backend.get("overlap_param_gather"):
            raise ValueError("Deferred gradient finalization requires disabling gradient and parameter overlap")


def _validate_critic(args) -> None:
    if args.tinker_critic_num_bins < 1:
        raise ValueError("--tinker-critic-num-bins must be positive")
    std = args.tinker_critic_head_init_std
    if std is not None and (not math.isfinite(std) or std < 0):
        raise ValueError("--tinker-critic-head-init-std must be finite and nonnegative")
    if args.tinker_train_mode != "full" or args.train_backend != "megatron":
        raise ValueError("A Tinker critic requires --tinker-train-mode full --train-backend megatron")
    if args.custom_model_provider_path or args.debug_rollout_only:
        raise ValueError("A standalone critic requires the built-in trainer and value head")
    if args.critic_load or args.critic_save:
        raise ValueError("Use the gateway HF base and Tinker checkpoint API for a standalone critic")
    if args.megatron_to_hf_mode != "bridge":
        raise ValueError("The critic requires --megatron-to-hf-mode bridge")
    backend = args.raw_megatron.base_args
    if args.tinker_critic_head == "lm":
        if backend["tensor_model_parallel_size"] != 1:
            raise ValueError("--tinker-critic-head lm requires TP=1")
        if args.tinker_critic_head_only or args.tinker_critic_num_bins != 1 or std is not None:
            raise ValueError("--tinker-critic-head lm cannot use head-only training, bins or custom initialization")
    world_size = critic_world_size(args)
    if backend.get("world_size", world_size) != world_size:
        raise ValueError("The final critic allocation must match the Megatron world size")
    if args.qkv_format != "thd" or backend["pipeline_model_parallel_size"] != 1 or args.allgather_cp:
        raise ValueError("A critic requires packed THD, PP=1 and zigzag context parallelism")
    if args.rollout_num_gpus or args.eval_num_gpus or args.rollout_external:
        raise ValueError("A standalone critic does not use inference engines")
    if args.indep_dp:
        raise ValueError("A standalone critic does not support independent DP")
    if args.fused_lm_head_logprobs or args.log_probs_backend == "fused_lm_head":
        raise ValueError("Fused vocabulary heads cannot produce scalar values")
    if (
        args.enable_mtp_training
        or backend.get("mtp_num_layers")
        or args.use_rollout_routing_replay
        or args.rollout_top_logprobs_num
    ):
        raise ValueError("A critic does not support MTP, routing replay or top-K capture")
