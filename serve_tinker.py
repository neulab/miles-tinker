import asyncio
import gc
import logging
import os
from contextlib import suppress

import uvicorn

from miles.backends.training_utils.checkpoint.adapter.parametrization import base_model_fingerprint
from miles.ray.placement_group import create_trainer_handles
from miles.ray.rollout.router_manager import resolve_router_addrs
from miles.ray.specs.inference import compute_router_providers, create_inference_controller_handle
from miles.ray.specs.train import ACTOR_ROLE, CRITIC_ROLE, compute_trainer_configs
from miles.ray.train.init_request import TrainerControllerInitRequest
from miles.tinker.arguments import configure_tinker_args, validate_tinker_args
from miles.tinker.core.service import TinkerService
from miles.tinker.core.types import GatewayConfig
from miles.tinker.routing_cache import RoutingCache, extract_routing_shape
from miles.tinker.runtime import MilesBackend, take_checkpoint_root
from miles.tinker.server.app import build_app
from miles.tinker.server.encoding import assert_installed_sdk_version
from miles.tinker.topk_cache import TopkCache
from miles.utils.args.trainer_utils import compute_trainer_ckpt_load_config, compute_trainer_total_gpus
from miles.utils.arguments import parse_args
from miles.utils.async_utils import Disposer, with_disposer
from miles.utils.hf_utils.config import load_hf_config
from miles.utils.http_utils import init_http_client
from miles.utils.lora.hf_lora_targets import get_hf_lora_targets
from miles.utils.orchestration_utils import ArgvOrchestratorStartupInfo, init_orchestration_script

logger = logging.getLogger(__name__)


def _extract_routing_shape(args, hf_config) -> tuple[int, int, int]:
    return extract_routing_shape(args, hf_config)


def _build_routing_cache(args, hf_config) -> tuple[RoutingCache | None, bool]:
    if not getattr(args, "use_rollout_routing_replay", False):
        return None, False
    num_layers, topk, num_experts = _extract_routing_shape(args, hf_config)
    capture_mode = getattr(args, "tinker_routing_capture_mode", "auto")
    if capture_mode == "auto":
        # Weight-version-gated incremental capture handles retract-mode weight updates by
        # invalidating prefix-parent reuse on each base weight push (forcing a fresh full
        # capture on the first turn after each push and incremental capture within an epoch).
        capture_mode = "incremental"
    if capture_mode not in ("full", "incremental"):
        raise ValueError(f"unknown routing capture mode: {capture_mode}")
    full_capture = capture_mode == "full"
    cache = RoutingCache(
        num_layers=num_layers,
        topk=topk,
        num_experts=num_experts,
        max_bytes=args.tinker_routing_cache_max_bytes,
        ttl_s=args.tinker_routing_cache_ttl_s,
        prefix_stride=args.tinker_routing_prefix_stride,
    )
    logger.info(
        "tinker R3: enabled (L=%d, K=%d, E=%d, policy=%s, capture_mode=%s, max_bytes=%d)",
        num_layers,
        topk,
        num_experts,
        args.tinker_routing_replay_policy,
        capture_mode,
        cache.max_bytes,
    )
    return cache, full_capture


def _build_topk_cache(args) -> TopkCache | None:
    k = int(getattr(args, "rollout_top_logprobs_num", 0) or 0)
    if k <= 0:
        return None
    cache = TopkCache(
        topk=k,
        max_bytes=args.tinker_topk_cache_max_bytes,
        ttl_s=args.tinker_topk_cache_ttl_s,
        prefix_stride=args.tinker_topk_prefix_stride,
    )
    logger.info("tinker top-K cache: enabled (K=%d, max_bytes=%d, ttl_s=%.1f)", k, cache.max_bytes, cache.ttl_s)
    return cache


async def serve(args, *, disposer: Disposer):
    assert_installed_sdk_version()
    train_mode = getattr(args, "tinker_train_mode", "lora")
    full = train_mode == "full"
    validate_tinker_args(args)
    assert full or args.multi_lora, "serve_tinker --tinker-train-mode lora requires --multi-lora-n-adapters > 0"
    trainer_configs = compute_trainer_configs(args)
    model_role = getattr(args, "tinker_model_role", "policy")
    critic = model_role == "critic"
    role = CRITIC_ROLE if critic else ACTOR_ROLE
    [trainer_config] = [config for config in trainer_configs if config.role == role]
    world_size = compute_trainer_total_gpus(args, role=role)
    if args.train_backend == "megatron":
        parallel = args.raw_megatron.base_args
        model_size = (
            parallel["tensor_model_parallel_size"]
            * parallel["pipeline_model_parallel_size"]
            * parallel["context_parallel_size"]
        )
        if world_size % model_size:
            raise ValueError(f"{world_size} training GPUs must be divisible by TP × PP × CP ({model_size})")
        dp_size = world_size // model_size
    ckpt_load_config = compute_trainer_ckpt_load_config(args, trainer_config)
    if args.train_backend == "megatron":
        assert ckpt_load_config is not None
        assert (
            ckpt_load_config.load == args.hf_checkpoint
        ), "Tinker trainers and engines must load the same frozen HF base"
    full_hf_config = load_hf_config(args.hf_checkpoint)
    hf_config = full_hf_config.get_text_config()
    model_max_ctx = getattr(hf_config, "max_position_embeddings", None) or getattr(hf_config, "model_max_length", None)
    assert model_max_ctx is not None, "HF text config defines neither max_position_embeddings nor model_max_length"
    max_tokens_per_datum = model_max_ctx
    if args.train_backend == "torchtitan" and getattr(args, "raw_torchtitan", None) is not None:
        max_tokens_per_datum = min(max_tokens_per_datum, args.raw_torchtitan.seq_length)
    if getattr(args, "tinker_max_tokens_per_datum", None) is not None:
        max_tokens_per_datum = min(max_tokens_per_datum, args.tinker_max_tokens_per_datum)
    if args.max_tokens_per_gpu is not None:
        if args.train_backend == "megatron":
            # The trainer pads each packed microbatch to this multiple.
            pad_size = args.raw_megatron.base_args["tensor_model_parallel_size"] * args.data_pad_size_multiplier
            local_token_limit = args.max_tokens_per_gpu // pad_size * pad_size
            cp_size = args.raw_megatron.base_args["context_parallel_size"]
            if cp_size > 1:
                # each rank holds two equal zigzag chunks per datum
                local_token_limit -= local_token_limit % 2
            trainer_token_limit = local_token_limit * cp_size
        else:
            raw_titan = getattr(args, "raw_torchtitan", None)
            cp_size = (getattr(raw_titan, "context_parallel_size", 1) if raw_titan is not None else 1) or 1
            trainer_token_limit = args.max_tokens_per_gpu * cp_size
        max_tokens_per_datum = min(max_tokens_per_datum, trainer_token_limit)
    assert max_tokens_per_datum > 0, "trainer token budget must fit at least one padding block"
    engine_context_length = (
        model_max_ctx
        if critic
        else (
            getattr(args, "rollout_max_context_len", None)
            or args.sglang.common_value("context_length")
            or model_max_ctx
        )
    )
    # SGLang rejects inputs with len >= min(context_len - 1, kv_capacity - 1) - 5, assuming the KV pool
    # exceeds one context; a sequence sampled up to the window must still be accepted as a scoring prompt.
    max_tokens_per_sample = 0 if critic else min(max_tokens_per_datum, engine_context_length - 7)
    checkpoint_root = args.tinker_checkpoint_root
    # a second gateway on this root fails here, not after the trainer and engines start; released after they stop
    checkpoint_root_lock = take_checkpoint_root(checkpoint_root)
    disposer.add(checkpoint_root_lock.close)
    capability = init_orchestration_script(ArgvOrchestratorStartupInfo.create(args), disposer=disposer)
    trainer_request = TrainerControllerInitRequest(
        num_rollout=args.num_rollout,
        wandb_run_id=args.wandb_run_id,
        mlflow_run_id=args.mlflow_run_id,
        ckpt_load_config=ckpt_load_config,
    )

    inference_controller = None
    if not critic:
        await resolve_router_addrs(args, router_providers=compute_router_providers(args, capability=capability))
        inference_controller = create_inference_controller_handle(capability=capability)
        await inference_controller.init()
        disposer.add(inference_controller)
        args.inference_runtime_mut_state.set_(await inference_controller.get_inference_runtime_immut_state())
        init_http_client(args)

    trainer = create_trainer_handles(args, trainer_configs=trainer_configs, capability=capability)[
        trainer_config.trainer_id
    ]
    await trainer.init(trainer_request)
    disposer.add(trainer)

    lora_layout = None if full else get_hf_lora_targets(full_hf_config.to_dict())
    config = GatewayConfig(
        base_model=args.tinker_base_model or args.hf_checkpoint,
        n_slots=1 if full else args.multi_lora_n_adapters,
        checkpoint_root=checkpoint_root,
        public_url=args.tinker_public_url,
        vocab_size=hf_config.vocab_size,
        exports_tinker_names=False if full else bool(lora_layout.tinker_name_renames),
        max_tokens_per_datum=max_tokens_per_datum,
        max_tokens_per_sample=max_tokens_per_sample,
        max_tokens_per_request=getattr(args, "tinker_max_tokens_per_request", None),
        lora_alpha=None if full else args.lora_alpha,
        lora_type=args.lora_type,
        experts_shared_outer_loras=args.experts_shared_outer_loras,
        base_model_fingerprint=base_model_fingerprint(hf_config.to_dict()),
        max_lora_rank=args.lora_rank,
        trains_attn="attn" in args.tinker_lora_groups,
        trains_mlp="mlp" in args.tinker_lora_groups,
        trains_unembed="unembed" in args.tinker_lora_groups,
        lease_timeout_s=args.tinker_lease_timeout_s,
        batch_token_budget=args.tinker_unit_token_budget,
        coalesce_wait_s=args.tinker_coalesce_wait_s,
        coalesce_max_wait_s=args.tinker_coalesce_max_wait_s,
        model_role=model_role,
        value_head_size=hf_config.hidden_size if critic else None,
        critic_head=args.tinker_critic_head,
        critic_num_bins=args.tinker_critic_num_bins,
        critic_head_only=critic and args.tinker_critic_head_only,
        train_mode=train_mode,
    )
    router_url = "" if critic else f"http://{args.sglang_router_ip}:{args.sglang_router_port}"
    if args.train_backend != "megatron":
        raw_titan = getattr(args, "raw_torchtitan", None)
        tp_size = (getattr(raw_titan, "tensor_model_parallel_size", 1) if raw_titan is not None else 1) or 1
        pp_size = (getattr(raw_titan, "pipeline_model_parallel_size", 1) if raw_titan is not None else 1) or 1
        cp_size = (getattr(raw_titan, "context_parallel_size", 1) if raw_titan is not None else 1) or 1
        dp_size = world_size // (tp_size * pp_size * cp_size)
    routing_cache, full_routing_capture = _build_routing_cache(args, hf_config)
    topk_cache = _build_topk_cache(args)
    deterministic_inference = not critic and bool(args.sglang.common_value("enable_deterministic_inference"))
    backend = MilesBackend(
        trainer,
        router_url,
        lora_layout,
        dp_size=dp_size,
        compact_dp_padding=(
            full
            and args.train_backend == "megatron"
            and args.qkv_format == "thd"
            and args.raw_megatron.base_args["context_parallel_size"] == 1
            and routing_cache is None
        ),
        context_len=engine_context_length,
        max_concurrent_samples=args.tinker_max_concurrent_samples,
        perf_log_path=f"{checkpoint_root}/perf-critic.jsonl" if critic else f"{checkpoint_root}/perf.jsonl",
        model_role=model_role,
        train_mode=train_mode,
        inference_controller=inference_controller,
        routing_cache=routing_cache,
        routing_policy=getattr(args, "tinker_routing_replay_policy", "off"),
        full_routing_capture=full_routing_capture,
        topk_cache=topk_cache,
        deterministic_inference=deterministic_inference,
    )
    service = TinkerService(backend, config)

    server = uvicorn.Server(
        uvicorn.Config(
            build_app(service),
            host=args.tinker_server_host,
            port=args.tinker_server_port,
            log_level="info",
            access_log=False,
        )
    )
    if not os.environ.get("PYTEST_CURRENT_TEST"):
        # Freeze startup modules/types out of cyclic GC and relax gen-2 thresholds so
        # high-rate heartbeat/sample traffic does not trigger stop-the-world GC pauses.
        gc.collect()
        gc.freeze()
        gc.set_threshold(50_000, 20, 20)
    logger.info("tinker dp_size=%d compact_dp_padding=%s", dp_size, backend.compact_dp_padding)
    logger.info(f"tinker gateway serving {config.base_model} on :{args.tinker_server_port}")
    # supervise both: a crashed dispatcher must take the HTTP server down with it,
    # not keep answering /healthz while every training future pends forever
    service_task = asyncio.create_task(service.run())
    server_task = asyncio.create_task(server.serve())
    try:
        done, _ = await asyncio.wait({service_task, server_task}, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        for task in (service_task, server_task):
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task


if __name__ == "__main__":
    args = parse_args(entry="serve", preprocess_args=configure_tinker_args)
    asyncio.run(with_disposer(serve, args))
