import asyncio
import logging

import uvicorn

try:
    import uvloop
except ImportError:  # optional: the sglang image ships it, a bare miles install may not
    uvloop = None

from miles.ray.rollout.inference_controller import InferenceController
from miles.ray.specs.train import compute_critic_args
from miles.ray.train.group import TrainerController
from miles.ray.wiring import launch_worker_manager
from miles.tinker.core.service import TinkerService
from miles.tinker.core.types import GatewayConfig
from miles.tinker.full_backend import FullModelBackend
from miles.tinker.runtime import MilesBackend
from miles.tinker.server.app import build_app
from miles.utils import object_store
from miles.utils.arguments import parse_args
from miles.utils.audit_utils.process_identity import MainProcessIdentity
from miles.utils.http_utils import init_http_client
from miles.utils.logging_utils import configure_logger
from miles.utils.tinker_args import is_critic_only_server

logger = logging.getLogger(__name__)


async def serve(args):
    train_mode = args.tinker_train_mode
    assert train_mode == "full" or args.multi_lora, "--tinker-train-mode lora requires --multi-lora-n-adapters > 0"
    max_tokens_per_datum = args.sglang_context_length if args.sglang_context_length is not None else 32768
    if max_tokens_per_datum <= 0:
        raise ValueError("--sglang-context-length must be positive")
    configure_logger(args, source=MainProcessIdentity())

    # no RolloutExecutor here; the gateway posts /generate itself (a critic-only gateway posts nothing)
    init_http_client(args)

    _worker_manager = launch_worker_manager(args)
    object_store.init_instance(args, contribute_segment=False)

    # --tinker-model-role critic: one critic trainer, and no engines, policy or sampling. Its client trains
    # the policy on another gateway; the two need not share GPUs, offloading or training settings.
    critic_only = is_critic_only_server(args)

    inference_controller = trainer = None
    if not critic_only:
        inference_controller = InferenceController(args)
        await inference_controller.init()

        trainer = TrainerController(
            args=args,
            role="actor",
            with_ref=False,
            with_opd_teacher=False,
            inference_controller=inference_controller,
            rollout_executor=None,
        )
        await trainer.init()

    critic_trainer = None
    if args.tinker_enable_critic or critic_only:
        critic_trainer = TrainerController(
            args=compute_critic_args(args),
            role="critic",
            with_ref=False,
            with_opd_teacher=False,
            inference_controller=None,
            rollout_executor=None,
        )
        await critic_trainer.init()

    checkpoint_root = args.tinker_checkpoint_root or (args.save and f"{args.save}/tinker")
    assert checkpoint_root, "set --tinker-checkpoint-root (or --save to derive <save>/tinker)"
    # the backend keeps its perf log beside the checkpoints, whichever flag named the root
    args.tinker_checkpoint_root = checkpoint_root
    config = GatewayConfig(
        base_model=args.tinker_base_model or args.hf_checkpoint,
        # Full-model slots are logical roles, independent of GPU placement.
        n_slots=args.multi_lora_n_adapters if train_mode == "lora" else (2 if args.tinker_enable_critic else 1),
        checkpoint_root=checkpoint_root,
        checkpoints_to_keep=args.tinker_checkpoints_to_keep,
        # a critic-only gateway has no SGLang context; --sglang-context-length still bounds its datums
        max_tokens_per_datum=max_tokens_per_datum,
        lora_alpha=args.lora_alpha if train_mode == "lora" else None,
        lease_timeout_s=args.tinker_lease_timeout_s,
        unit_token_budget=args.tinker_unit_token_budget,
        train_mode=train_mode,
        enable_critic=args.tinker_enable_critic,
        model_role="critic" if critic_only else "policy",
        retrieve_poll_timeout_s=args.tinker_retrieve_poll_timeout_s,
        sampler_versions_to_keep=args.tinker_sampler_versions_to_keep,
        coalesce_wait_s=args.tinker_coalesce_wait_s,
        max_concurrent_samples=args.tinker_max_concurrent_samples,
    )
    if critic_only:
        backend = MilesBackend(args, critic_trainer, None, role="critic")
    else:
        router_url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}"
        policy_backend = MilesBackend(args, trainer, router_url, inference_controller=inference_controller)
        backend = policy_backend
        if critic_trainer is not None:
            critic_backend = MilesBackend(args, critic_trainer, router_url, role="critic")
            backend = FullModelBackend(policy_backend, critic_backend, offload=args.offload_train)
    service = TinkerService(backend, config)

    server = uvicorn.Server(
        uvicorn.Config(
            build_app(service),
            host="0.0.0.0",
            port=args.tinker_server_port,
            log_level="info",
            # one log line per request costs the loop 5-20% of its time at hundreds of requests per second
            access_log=False,
            # idle keep-alive sockets outlive a stall; at the 5 s default a slow GC pass drops them (SDK ReadError)
            timeout_keep_alive=60,
        )
    )
    logger.info(f"tinker gateway serving {config.base_model} on :{args.tinker_server_port}")
    await asyncio.gather(service.run(), server.serve())


if __name__ == "__main__":
    args = parse_args(entry="serve")
    # commands ship one work unit at a time; its size is the batch size
    args.use_dynamic_global_batch_size = True
    args.delay_split_train_data_by_dp = True
    # one loop serves HTTP and drives the trainer; uvloop (with uvicorn's httptools) cuts its per-request cost by a quarter
    (uvloop.run if uvloop is not None else asyncio.run)(serve(args))
