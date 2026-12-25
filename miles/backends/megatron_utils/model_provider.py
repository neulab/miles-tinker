# Adapt from https://github.com/NVIDIA/Megatron-LM/blob/b1efb3c7126ef7615e8c333432d76e08038e17ff/pretrain_gpt.py
import inspect
import logging
from contextlib import nullcontext
from typing import Literal

import torch
from megatron.core import tensor_parallel
from megatron.core.models.gpt import GPTModel
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_decoder_block_spec,
    get_gpt_layer_local_spec,
    get_gpt_layer_with_transformer_engine_spec,
)
from megatron.core.transformer.spec_utils import import_module
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.arguments import core_transformer_config_from_args

from miles.backends.megatron_utils import critic_lm_head
from miles.backends.megatron_utils.cp_model_config import (
    apply_context_parallel_modes,
    check_qwen_vl_mrope_patch,
    restore_per_token_loss,
)
from miles.backends.training_utils.model_companion import ModelCompanionInstallationUtils
from miles.utils.args.configs.tinker import is_tinker_critic
from miles.utils.args.custom_view import compute_custom_function_config
from miles.utils.args.runtime import TrainerConfig
from miles.utils.audit_utils.witness.module import install_witness
from miles.utils.function_registry import load_function
from miles.utils.megatron_bridge_utils import load_auto_bridge
from miles.utils.mxfp4_fake_qat import validate_moe_expert_fake_quant_config
from miles.utils.replay_base import routing_replay_manager

logger = logging.getLogger(__name__)


def _apply_bridge_runtime_config(provider, args: TrainerConfig) -> None:
    """Copy the runtime config from args onto a bridge-built provider.

    Bridge mode builds the model from the HF checkpoint and skips
    core_transformer_config_from_args, so command-line args never reach the
    provider. We copy only some fields, not all of args: the provider already
    holds the right values from the HF checkpoint, while args only has default
    values for model shape, dtype, and fields the provider set on purpose.
    Copying those would quietly break the model -- the bridge only logs a
    warning and keeps going, it does not fail. So we copy just the training,
    parallelism, memory, and numerics settings that really come from args. Put
    new training flags here, not spread across the code.
    """
    # imported here: conftest's apply_bridge_runtime_config fixture execs this function without the module's imports
    from miles.utils.megatron_bridge_utils import apply_dsa_backend_args, apply_pipeline_layout, apply_precision_args

    # Bridge providers may default to frozen parts (Qwen3-VL MoE freezes the language model and ViT);
    # start from fully trainable and let miles args freeze parts below.
    for freeze_field in ("freeze_language_model", "freeze_vision_model", "freeze_vision_projection"):
        if hasattr(
            provider, freeze_field
        ):  # config-access-exempt: external bridge providers expose model-specific freeze fields
            setattr(provider, freeze_field, False)

    # parallelism / sharding
    backend = getattr(args, "backend", None) or args
    provider.tensor_model_parallel_size = backend.tensor_model_parallel_size
    provider.pipeline_model_parallel_size = backend.pipeline_model_parallel_size
    provider.expert_model_parallel_size = backend.expert_model_parallel_size
    provider.expert_tensor_parallel_size = backend.expert_tensor_parallel_size
    provider.sequence_parallel = backend.sequence_parallel
    provider.context_parallel_size = backend.context_parallel_size
    apply_context_parallel_modes(provider, args)

    # loss / sequence handling. Qwen3-VL/3.5-VL providers turn calculate_per_token_loss back on in
    # finalize() at CP>1; _finish_bridge_model resets it on the built model (restore_per_token_loss).
    provider.calculate_per_token_loss = backend.calculate_per_token_loss
    provider.variable_seq_lengths = backend.variable_seq_lengths

    # The non-bridge path reads it from args through core_transformer_config_from_args.
    provider.mtp_detach_heads = backend.mtp_detach_heads

    # numerics (training infra, not model-defining)
    provider.attention_softmax_in_fp32 = backend.attention_softmax_in_fp32
    provider.gradient_accumulation_fusion = backend.gradient_accumulation_fusion
    provider.fp32_residual_connection = backend.fp32_residual_connection
    provider.deterministic_mode = backend.deterministic_mode

    # activation recompute (silently dropped before -> no checkpointing -> OOM at long context)
    provider.recompute_granularity = backend.recompute_granularity
    provider.recompute_method = backend.recompute_method
    provider.recompute_num_layers = backend.recompute_num_layers
    provider.recompute_modules = backend.recompute_modules

    # activation / memory offload
    provider.cpu_offloading_num_layers = backend.cpu_offloading_num_layers
    provider.distribute_saved_activations = backend.distribute_saved_activations
    # cpu_offloading is derived, set only when cpu_offloading_num_layers>0; guard its presence.
    if hasattr(
        backend, "cpu_offloading"
    ):  # config-access-exempt: Megatron creates this flag only when CPU offload is enabled
        provider.cpu_offloading = backend.cpu_offloading

    # communication overlap
    provider.tp_comm_overlap = backend.tp_comm_overlap

    # before the fake-QAT check below, which reads fp8 / fp4
    apply_precision_args(provider, args)

    # attention kernel selection
    provider.attention_backend = backend.attention_backend

    # The HF checkpoint can contain an MTP module even when this run trains only
    # the target model. An explicit runtime value, including None, overrides it.
    provider.mtp_num_layers = getattr(backend, "mtp_num_layers", None) or None
    if getattr(args, "enable_mtp_training", False):
        provider.mtp_detach_heads = True
        provider.mtp_loss_scaling_factor = getattr(backend, "mtp_loss_scaling_factor", 0.2)

    # TEGroupedLinear rounds the routed-expert weights onto this format's grid once per forward-backward pass.
    provider.moe_expert_fake_quant = getattr(args, "routed_expert_qat", None)
    if provider.moe_expert_fake_quant is not None:
        validate_moe_expert_fake_quant_config(provider)

    # MoE token dispatcher (same-name, always present)
    provider.moe_token_dispatcher_type = backend.moe_token_dispatcher_type

    # MoE training knobs: override only when explicitly set, else keep the provider's value
    if getattr(backend, "moe_router_bias_update_rate", None) is not None:
        provider.moe_router_bias_update_rate = backend.moe_router_bias_update_rate
    if getattr(backend, "moe_aux_loss_coeff", None) is not None:
        provider.moe_aux_loss_coeff = backend.moe_aux_loss_coeff

    if getattr(args, "freeze_vision_model", False):
        frozen = [f for f in ("freeze_vision_model", "freeze_vision_projection") if hasattr(provider, f)]
        for field in frozen:
            setattr(provider, field, True)
        logger.info(f"bridge: freezing the vision stack ({', '.join(frozen) or 'no vision fields on this provider'})")

    apply_pipeline_layout(provider, args)
    apply_dsa_backend_args(provider, args)


def _check_bridge_mtp_depth(provider, args: TrainerConfig) -> None:
    """Fail at provider construction when the bridge provider's MTP depth disagrees with --mtp-num-layers."""
    backend = getattr(args, "backend", None) or args
    wanted = getattr(backend, "mtp_num_layers", None) or None
    got = getattr(provider, "mtp_num_layers", None) or None
    if bool(got) != bool(wanted) or (wanted and got != wanted):
        raise ValueError(
            f"bridge provider mtp_num_layers={got!r} disagrees with --mtp-num-layers {wanted!r}; "
            "the bridge derives the depth from the HF config, so the runtime-config copy must override it"
        )


def _check_model_mtp(model, args: TrainerConfig) -> None:
    """A built model must not carry an MTP block when --mtp-num-layers is 0/None."""
    backend = getattr(args, "backend", None) or args
    inner = getattr(model, "language_model", model)
    if getattr(inner, "mtp_process", False) and not getattr(backend, "mtp_num_layers", None):
        raise ValueError(
            f"{type(inner).__name__}.mtp_process is True but --mtp-num-layers is "
            f"{getattr(backend, 'mtp_num_layers', None)!r}: the MTP block would be trained "
            "(and rejected by the fused lm head)"
        )


def _bridge_builds_from_model_config(bridge) -> bool:
    """Whether megatron-bridge builds this family through its ModelBuilder (get_model_config())."""
    return bool(getattr(getattr(bridge, "_model_bridge", None), "USE_MODEL_CONFIG_FOR_CONVERSION", False))


def _describe_layers(model_config) -> str:
    window_layers = getattr(model_config, "window_attn_skip_freq", None)
    no_rope_layers = getattr(model_config, "no_rope_freq", None)
    return (
        f"transformer_impl={model_config.transformer_impl}, num_layers={model_config.num_layers}, "
        f"window_size={getattr(model_config, 'window_size', None)}, "
        f"windowed layers={sum(window_layers) if isinstance(window_layers, list) else window_layers}, "
        f"no-RoPE layers={sum(no_rope_layers) if isinstance(no_rope_layers, list) else no_rope_layers}, "
        f"attention_output_gate={getattr(model_config, 'attention_output_gate', None)}, "
        f"output_multiplier={getattr(model_config, 'output_multiplier', None)}, "
        f"final_logit_softcapping={getattr(model_config, 'final_logit_softcapping', None)}"
    )


def _builder_backed_model_config(bridge, args: TrainerConfig, role: Literal["actor", "critic"]):
    """The family's ModelConfig with miles' runtime settings, finalized once for every pipeline stage."""
    backend = getattr(args, "backend", None) or args
    cp_size = getattr(backend, "context_parallel_size", 1)
    if cp_size > 1:
        raise ValueError(
            f"--context-parallel-size {cp_size}: {type(bridge._model_bridge).__name__} builds "
            "through megatron-bridge's ModelBuilder, whose models slice their inputs for context parallelism "
            "themselves; miles' pre-sharded rows would be sliced twice. Use --context-parallel-size 1."
        )
    model_config = bridge.get_model_config()
    _apply_bridge_runtime_config(model_config, args)
    model_config.transformer_impl = getattr(backend, "transformer_impl", "transformer_engine")
    if role == "critic" and args.tinker_critic_head != "lm":
        model_config.share_embeddings_and_output_weights = False
    model_config.finalize()
    _check_bridge_mtp_depth(model_config, args)
    logger.info(f"bridge: {type(model_config).__name__} through its ModelBuilder: {_describe_layers(model_config)}")
    return model_config


def _builder_backed_model_provider(bridge, args: TrainerConfig, role: Literal["actor", "critic"]):
    """get_model's provider for a builder-backed family: the config's builder builds each stage."""
    model_config = _builder_backed_model_config(bridge, args, role)
    builder = model_config.get_builder_cls()(model_config)

    def wrapped_builder_provider(
        pre_process: bool = True,
        post_process: bool = True,
        vp_stage: int | None = None,
        config: TransformerConfig | None = None,
        pg_collection=None,
    ):
        assert config is None, "miles builds the config from args, so it expects config to be None"
        if pg_collection is None:
            from megatron.core.process_groups_config import ProcessGroupCollection

            pg_collection = ProcessGroupCollection.use_mpu_process_groups()
        model = builder.build_model(
            pg_collection, pre_process=pre_process, post_process=post_process, vp_stage=vp_stage
        )
        return _finish_bridge_model(model, args, role=role, post_process=post_process, vp_stage=vp_stage)

    return wrapped_builder_provider


def _freeze_critic_backbone(model, text_model) -> None:
    """Run before Megatron builds DDP gradient buffers and optimizer groups."""
    model.requires_grad_(False)
    head = text_model.output_layer
    head.requires_grad_(True)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if trainable != head.out_features * (text_model.config.hidden_size + 1):
        raise RuntimeError(f"Expected only the critic weight and bias, got {trainable} trainable parameters")
    logger.info("Head-only critic with %d trainable parameters per replica", trainable)


def _finish_bridge_model(
    model,
    args: TrainerConfig,
    *,
    role: Literal["actor", "critic"],
    post_process: bool,
    vp_stage: int | None = None,
):
    """Checks and wrappers applied to every bridge-built model stage (provider or builder)."""
    backend = getattr(args, "backend", None) or args
    if changed := restore_per_token_loss(model, args):
        logger.info(
            f"bridge: reset calculate_per_token_loss={getattr(backend, 'calculate_per_token_loss', False)} on "
            f"{changed} config(s) of {type(model).__name__} (the provider's finalize() changed it)"
        )
    check_qwen_vl_mrope_patch(model, args)
    _check_model_mtp(model, args)
    if post_process and role == "critic" and args.tinker_critic_head == "lm":
        critic_lm_head.install(getattr(model, "language_model", model))  # config-access-exempt: optional text backbone
    elif post_process and role == "critic":
        # Qwen3.5 runs the projection on the nested text backbone.
        text_model = getattr(
            model, "language_model", model
        )  # config-access-exempt: only multimodal models nest the text backbone
        hidden_size = text_model.config.hidden_size
        head_init = {}
        if is_tinker_critic(args):
            std = args.tinker_critic_head_init_std
            head_init = dict(init_std=1 / (hidden_size + 1) if std is None else std, seed=backend.seed)
        outputs = args.tinker_critic_num_bins if is_tinker_critic(args) else 1
        text_model.output_layer = LinearForLastLayer(hidden_size, outputs, config=text_model.config, **head_init)
        if is_tinker_critic(args) and args.tinker_critic_head_only:
            _freeze_critic_backbone(model, text_model)
    assert not getattr(args, "enable_witness", False), "Witness is not supported yet in this mode"
    ModelCompanionInstallationUtils.install(model=model, chunk_index=vp_stage or 0)
    # Gemma-4 and Muse Glimmer return (logits, loss_mask) when given a loss mask; keep logits only.
    _bridge_forward = model.forward

    def _logits_only_forward(*fwd_args, **fwd_kwargs):
        out = _bridge_forward(*fwd_args, **fwd_kwargs)
        return out[0] if isinstance(out, tuple) else out

    model.forward = _logits_only_forward
    return model


# Adapt from https://github.com/volcengine/verl/blob/c3b20575d2bc815fcccd84bddb4c0401fc4b632b/verl/models/llama/megatron/layers/parallel_linear.py#L82
class LinearForLastLayer(torch.nn.Linear):

    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        config: TransformerConfig,
        bias: bool = True,
        init_std: float = 0.02,
        seed: int | None = None,
    ) -> None:
        super().__init__(in_features=input_size, out_features=output_size, bias=bias)
        self.sequence_parallel = config.sequence_parallel
        if self.sequence_parallel:
            self.weight.sequence_parallel = True

            if bias:
                self.bias.sequence_parallel = True
        self.init_std = init_std
        self.seed = seed
        self.initialize_value_head()

    @torch.no_grad()
    def initialize_value_head(self) -> None:
        if self.seed is None:
            self.weight.normal_(mean=0.0, std=self.init_std)
        else:
            # A private generator gives all TP/DP replicas the same fresh head on every HF reset.
            # Initialization can run on the host and a later reset on an accelerator.
            rng = torch.Generator(device="cpu").manual_seed(self.seed)
            initial = torch.randn(self.weight.shape, generator=rng, device="cpu", dtype=torch.float32)
            self.weight.copy_(initial * self.init_std)
        if self.bias is not None:
            self.bias.zero_()

    def forward(
        self,
        input_: torch.Tensor,
        weight: torch.Tensor | None = None,
        runtime_gather_output: bool | None = None,
    ) -> tuple[torch.Tensor, None]:
        logits = super().forward(input_)
        logits = logits.float()
        if self.sequence_parallel:
            logits = tensor_parallel.gather_from_sequence_parallel_region(logits, tensor_parallel_output_grad=False)
        return logits, None


def get_model_provider_func(
    args: TrainerConfig,
    role: Literal["actor", "critic"] = "actor",
):
    # Support custom model provider path (similar to --custom-rm-path for reward models)
    if (custom_model_provider_path := args.custom_model_provider_path) is not None:

        def wrapped_model_provider(
            pre_process: bool = True,
            post_process: bool = True,
            vp_stage: int | None = None,
            config: TransformerConfig | None = None,
            pg_collection=None,
        ) -> GPTModel:
            assert config is None, "miles builds the config from args, so it expects config to be None"
            custom_model_provider = load_function(custom_model_provider_path)
            # Check if the custom provider supports vp_stage parameter
            parameters = inspect.signature(custom_model_provider).parameters
            provider_kwargs = {}
            if "args" in parameters:
                fn_args = compute_custom_function_config(args, custom_model_provider_path)
                provider_kwargs["args"] = fn_args
            has_vp_stage = "vp_stage" in parameters
            if has_vp_stage:
                model = custom_model_provider(
                    pre_process=pre_process, post_process=post_process, vp_stage=vp_stage, **provider_kwargs
                )
            else:
                model = custom_model_provider(pre_process=pre_process, post_process=post_process, **provider_kwargs)
            # Apply critic output layer if needed
            if post_process and role == "critic":
                model.output_layer = LinearForLastLayer(
                    input_size=model.config.hidden_size, output_size=1, config=model.config
                )
            _maybe_install_witness(args, model, vp_stage=vp_stage)
            return model

        return wrapped_model_provider

    if args.megatron_to_hf_mode == "bridge":
        bridge = load_auto_bridge(args.hf_checkpoint)
        if _bridge_builds_from_model_config(bridge):
            return _builder_backed_model_provider(bridge, args, role)
        provider = bridge.to_megatron_provider(load_weights=False)
        _apply_bridge_runtime_config(provider, args)
        if role == "critic" and args.tinker_critic_head != "lm":
            provider.share_embeddings_and_output_weights = False
        provider.finalize()
        _check_bridge_mtp_depth(provider, args)
        finalized_per_token_loss = provider.calculate_per_token_loss

        def wrapped_bridge_provider(
            pre_process: bool = True,
            post_process: bool = True,
            vp_stage: int | None = None,
            config: TransformerConfig | None = None,
            pg_collection=None,
        ) -> GPTModel:
            assert config is None, "miles builds the config from args, so it expects config to be None"
            # PP>1 paths in megatron.bridge providers (e.g. mamba_provider) read
            # self._pg_collection.pp during provide(); without forwarding the
            # caller's pg_collection here, those code paths hit AttributeError.
            if pg_collection is not None:
                provider._pg_collection = pg_collection
            provider.calculate_per_token_loss = finalized_per_token_loss
            model = provider.provide(pre_process=pre_process, post_process=post_process, vp_stage=vp_stage)
            return _finish_bridge_model(model, args, role=role, post_process=post_process, vp_stage=vp_stage)

        return wrapped_bridge_provider

    def model_provider(
        pre_process: bool = True,
        post_process: bool = True,
        vp_stage: int | None = None,
        config: TransformerConfig | None = None,
        pg_collection=None,
    ) -> GPTModel:
        """Builds the model.

        If you set the use_legacy_models to True, it will return the legacy GPT model and if not the mcore GPT model.

        Args:
            pre_process (bool, optional): Set to true if you need to compute embedings. Defaults to True.
            post_process (bool, optional): Set to true if you need to want to compute output logits/loss. Defaults to True.


        Returns:
            Union[GPTModel, megatron.legacy.model.GPTModel]: The returned model
        """
        use_te = args.backend.transformer_impl == "transformer_engine"

        # Experimental loading arguments from yaml
        assert config is None, "miles builds the config from args, so it expects config to be None"
        config = core_transformer_config_from_args(args.backend)

        if args.backend.spec is not None:
            transformer_layer_spec = import_module(args.backend.spec)
            # Allow the spec to be a function so that user can use customized Megatron easier.
            if callable(transformer_layer_spec):
                transformer_layer_spec = transformer_layer_spec(args, config, vp_stage)
        else:
            if args.backend.num_experts:
                # Define the decoder block spec
                kwargs = {
                    "use_transformer_engine": use_te,
                }
                if vp_stage is not None:
                    kwargs["vp_stage"] = vp_stage
                transformer_layer_spec = get_gpt_decoder_block_spec(config, **kwargs)
            else:
                # Define the decoder layer spec
                if use_te:
                    transformer_layer_spec = get_gpt_layer_with_transformer_engine_spec(
                        num_experts=args.backend.num_experts,
                        moe_grouped_gemm=args.backend.moe_grouped_gemm,
                        qk_layernorm=args.backend.qk_layernorm,
                        multi_latent_attention=args.backend.multi_latent_attention,
                    )
                else:
                    transformer_layer_spec = get_gpt_layer_local_spec(
                        num_experts=args.backend.num_experts,
                        moe_grouped_gemm=args.backend.moe_grouped_gemm,
                        qk_layernorm=args.backend.qk_layernorm,
                        multi_latent_attention=args.backend.multi_latent_attention,
                        normalization=args.backend.normalization,
                        use_kitchen=config.use_kitchen,
                        use_kitchen_attention=config.use_kitchen_attention,
                        kitchen_attention_backend=config.kitchen_attention_backend,
                    )

        build_model_context = nullcontext
        build_model_context_args = {}
        if args.backend.fp8_param_gather:
            try:
                from transformer_engine.pytorch import fp8_model_init

                build_model_context = fp8_model_init
                build_model_context_args["enabled"] = True

                # Check if fp8_model_init supports preserve_high_precision_init_val
                if "preserve_high_precision_init_val" in inspect.signature(fp8_model_init).parameters:
                    build_model_context_args["preserve_high_precision_init_val"] = True
            except Exception as e:
                raise RuntimeError(
                    "--fp8-param-gather requires `fp8_model_init` from TransformerEngine, but not found."
                ) from e

        kwargs = {
            "config": config,
            "transformer_layer_spec": transformer_layer_spec,
            "vocab_size": args.backend.padded_vocab_size,
            "max_sequence_length": args.backend.max_position_embeddings,
            "pre_process": pre_process,
            "post_process": post_process,
            "fp16_lm_cross_entropy": args.backend.fp16_lm_cross_entropy,
            "parallel_output": True,
            "share_embeddings_and_output_weights": role != "critic"
            and not args.backend.untie_embeddings_and_output_weights,
            "position_embedding_type": args.backend.position_embedding_type,
            "rotary_percent": args.backend.rotary_percent,
            "rotary_base": args.backend.rotary_base,
            "rope_scaling": args.backend.use_rope_scaling,
        }

        if vp_stage is not None:
            kwargs["vp_stage"] = vp_stage

        if args.backend.mtp_num_layers:
            from megatron.core.models.gpt.gpt_layer_specs import get_gpt_mtp_block_spec

            mtp_kwargs = {
                "use_transformer_engine": use_te,
            }
            if vp_stage is not None:
                mtp_kwargs["vp_stage"] = vp_stage

            # hard code here to skip r3 registration for mtp layers
            # getattr is required to avoid ckpt conversion errors
            if args.use_rollout_routing_replay:
                prev_routing_replay_enabled = routing_replay_manager.enabled
                routing_replay_manager.enabled = False
                logger.warning(
                    "Rollout routing replay is not applicable for MTP modules, so skipped replay registration"
                )
            mtp_block_spec = get_gpt_mtp_block_spec(config, transformer_layer_spec, **mtp_kwargs)
            kwargs["mtp_block_spec"] = mtp_block_spec
            if args.use_rollout_routing_replay:
                # restore instead of forcing True: the critic role keeps the manager disabled
                routing_replay_manager.enabled = prev_routing_replay_enabled

        with build_model_context(**build_model_context_args):
            model = GPTModel(**kwargs)

        _maybe_freeze_native_dsa_indexer(args, model)

        if post_process and role == "critic":
            model.output_layer = LinearForLastLayer(input_size=config.hidden_size, output_size=1, config=config)

        _maybe_install_witness(args, model, vp_stage=vp_stage)

        return model

    return model_provider


def _maybe_freeze_native_dsa_indexer(args: TrainerConfig, model: GPTModel) -> None:
    if args.dsa_impl == "megatron" and model.config.dsa_indexer_loss_coeff == 0:
        # Native DSA runs its indexer under no_grad without the auxiliary objective.
        # Exclude these unused parameters from DDP and optimizer weight decay.
        for name, parameter in model.named_parameters():
            if ".self_attention.core_attention.indexer." in name:
                parameter.requires_grad_(False)


def _maybe_install_witness(
    args: TrainerConfig,
    model: GPTModel,
    *,
    vp_stage: int | None,
) -> None:
    ModelCompanionInstallationUtils.install(model=model, chunk_index=vp_stage or 0)
    if args.enable_witness:
        install_witness(
            model,
            buffer_size=args.witness_buffer_size,
            sequence_parallel=getattr(
                model.config, "sequence_parallel", False
            ),  # config-access-exempt: third-party providers differ in sequence_parallel support
        )
