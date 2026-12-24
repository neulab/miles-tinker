"""Tinker gateway launcher for Inkling-2-Mini full fine-tuning on TorchTitan.

Serves ``serve_tinker.py`` disaggregated with ``--train-backend torchtitan``
and ``--tinker-train-mode full``: training nodes run FSDP + EP over TorchTitan
with BF16 weights dequantized from ``thinkingmachines/Inkling-2-Mini``, while
engine nodes run TP1 SGLang engines serving the same BF16 weights.

Supports ``score_centering`` (with TIS/MIS) via ``--rollout-top-logprobs-num``
(default 32, enabling the gateway's ``TopkCache``), and optional rollout routing
replay (``--r3``) resolved cleanly by ``(tenant, tokens)`` without client
handles.

Usage:
  python examples/tinker/run_inkling2_mini_gateway.py prepare
  MILES_SCRIPT_EXTERNAL_RAY=1 MASTER_ADDR=<ip> \\
    python examples/tinker/run_inkling2_mini_gateway.py serve --tinker-port 10613
"""

from dataclasses import dataclass
import os

import typer

import miles.utils.external_utils.command_utils as U

app = typer.Typer()

HF_REPO = "thinkingmachines/Inkling-2-Mini"


@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    run_id: str = U.create_run_id()

    mode: str = "full"
    model_name: str = HF_REPO
    hf_checkpoint: str | None = None
    model_dir: str = "/root/models"
    checkpoint_root: str | None = None

    # Disaggregated topology: actor_num_nodes train (TorchTitan FSDP + EP),
    # remaining nodes serve SGLang engines (TP=EP=rollout_num_gpus_per_engine by default).
    # For 4x 8-GPU AMD MI355X (288 GB) nodes running long-horizon agentic RL
    # (e.g. mixed-v4 128K), 3 rollout nodes (6x TP4+EP4) : 1 train node (8x FSDP+EP8)
    # is recommended; set actor_num_nodes=2, rollout_num_gpus=16 for 2:2.
    hardware: str = "cuda"  # "cuda" or "rocm" (AMD MI300X/MI355X)
    num_gpus_per_node: int = 8
    actor_num_nodes: int = 1
    actor_num_gpus_per_node: int = 8
    rollout_num_gpus: int = 8
    rollout_num_gpus_per_engine: int = 1
    sglang_ep_size: int | None = None

    # TorchTitan parallelism and training knobs (128K context by default; SGLang
    # adds a 6-token margin so 131066 -> 131072, matching Muse-Glimmer-30B).
    # Inkling2 on TorchTitan supports FSDP (dp_shard / dp_replicate) + EP;
    # TP, PP, and CP must stay 1.
    ep: int = 8
    cp: int = 1
    dp_replicate_size: int = 1
    context_len: int = 131066
    max_tokens_per_gpu: int = 131067
    max_tokens_per_datum: int | None = None
    unit_token_budget: int | None = None
    balance_data: bool = True
    row_norm_projection: bool = True
    titan_fsdp_gather_once: bool = False
    fused_lm_head: bool = True
    fused_lm_head_chunk_size: int = 4096
    optimizer: str = "adam"
    lr: float = 1e-6

    # Top-K logprob capture for score_centering (0 disables TopkCache).
    rollout_top_logprobs_num: int = 32
    # Clean server-side R3 (handle-less, resolved by (tenant, tokens)).
    r3: bool = False

    # Weight pushes: full fine-tuning retracts in-flight requests and drops KV cache.
    pause_generation_mode: str = "retract"
    update_weight_buffer_size: int = 512 * 1024 * 1024

    # Sampling engines (None = hardware-aware default: fa4 on cuda, triton on rocm).
    sglang_mem_fraction_static: float | None = None
    sglang_attention_backend: str | None = None
    sglang_moe_runner_backend: str | None = None
    sglang_bf16_gemm_backend: str | None = None
    sglang_disable_custom_all_reduce: bool | None = None
    sglang_page_size: int = 128
    sglang_chunked_prefill_size: int = 16384
    sglang_max_running_requests: int = 256
    # Tighter cache-aware load-balancing thresholds prevent shared-prefix agentic
    # rollouts from piling up onto a single engine (sglang_router defaults to 64 / 1.5).
    router_balance_abs_threshold: int = 6
    router_balance_rel_threshold: float = 1.2
    # Inference router: "miles" (transparent proxy with prefix-aware routing) or "sglang".
    # None auto-selects "miles" when R3 or rollout top-K capture is enabled, because
    # sglang_router <= 0.3.2 strips custom /generate fields such as return_routed_experts,
    # routed_experts_start_len, and return_flat_raw_output_top_logprobs.
    router: str | None = None

    tinker_port: int = 10613
    max_concurrent_samples: int | None = None
    extra_args: str = ""
    extra_env_vars: str = ""

    def __post_init__(self):
        assert self.mode == "full", f"Inkling-2-Mini gateway currently supports --mode full only, got {self.mode!r}"
        assert self.hardware in ("cuda", "rocm"), f"--hardware must be 'cuda' or 'rocm', got {self.hardware!r}"
        if self.router is None:
            self.router = "miles" if (self.r3 or self.rollout_top_logprobs_num > 0) else "sglang"
        assert self.router in ("sglang", "miles"), f"--router must be 'sglang' or 'miles', got {self.router!r}"
        assert self.rollout_num_gpus_per_engine >= 1 and self.rollout_num_gpus % self.rollout_num_gpus_per_engine == 0, (
            f"--rollout-num-gpus ({self.rollout_num_gpus}) must be divisible by "
            f"--rollout-num-gpus-per-engine ({self.rollout_num_gpus_per_engine})"
        )
        if self.sglang_ep_size is None:
            self.sglang_ep_size = self.rollout_num_gpus_per_engine
        assert self.sglang_ep_size >= 1 and self.rollout_num_gpus_per_engine % self.sglang_ep_size == 0, (
            f"--sglang-ep-size ({self.sglang_ep_size}) must divide "
            f"--rollout-num-gpus-per-engine ({self.rollout_num_gpus_per_engine})"
        )
        if self.sglang_attention_backend is None:
            self.sglang_attention_backend = "triton" if self.hardware == "rocm" else "fa4"
        if self.sglang_moe_runner_backend is None and self.hardware == "rocm":
            self.sglang_moe_runner_backend = "triton"
        if self.sglang_bf16_gemm_backend is None:
            # On ROCm/MI355X, let SGLang pick tuned aiter/hipBLASLt BF16 GEMMs ("auto");
            # on CUDA, keep explicit "torch" matching SGLang's verified cookbook.
            self.sglang_bf16_gemm_backend = "auto" if self.hardware == "rocm" else "torch"
        if self.sglang_disable_custom_all_reduce is None:
            self.sglang_disable_custom_all_reduce = self.hardware == "rocm"
        if self.sglang_mem_fraction_static is None:
            self.sglang_mem_fraction_static = 0.85 if self.hardware == "rocm" else 0.80
        if self.hf_checkpoint is None:
            self.hf_checkpoint = f"{self.model_dir}/Inkling-2-Mini-bf16"
        if self.checkpoint_root is None:
            self.checkpoint_root = f"{self.output_dir}/tinker/{self.run_id}"
        if self.max_tokens_per_datum is None:
            self.max_tokens_per_datum = self.context_len + 1
        if self.unit_token_budget is None:
            train_gpus = self.actor_num_nodes * self.actor_num_gpus_per_node
            self.unit_token_budget = max(self.max_tokens_per_datum * 10, self.max_tokens_per_gpu * train_gpus)
        if self.max_concurrent_samples is None:
            self.max_concurrent_samples = max(512, self.rollout_num_gpus * 32)


@app.command()
@U.dataclass_cli
def prepare(args: ScriptArgs):
    """Download Inkling-2-Mini and convert MXFP4 weights to BF16 for TorchTitan."""
    backend = args.create_backend()
    raw_dir = f"{args.model_dir}/Inkling-2-Mini"
    backend.exec_command_cpu(f"mkdir -p {args.model_dir}")
    backend.exec_command_cpu(f"hf download {args.model_name} --local-dir {raw_dir}")
    if not os.path.exists(f"{args.hf_checkpoint}/model.safetensors.index.json"):
        backend.exec_command_cpu(
            f"python tools/convert_inkling2_to_bf16.py --model-dir {raw_dir} --save-dir {args.hf_checkpoint}"
        )


@app.command()
@U.dataclass_cli
def serve(args: ScriptArgs):
    """Serve the Inkling-2-Mini Tinker gateway."""
    print(
        f"[run] inkling2-mini tinker gateway (torchtitan full-FT): "
        f"{args.actor_num_nodes}x{args.actor_num_gpus_per_node} train + {args.rollout_num_gpus} rollout GPUs "
        f"({args.rollout_num_gpus // args.rollout_num_gpus_per_engine}x TP{args.rollout_num_gpus_per_engine}+EP{args.sglang_ep_size}), "
        f"ctx={args.context_len}, fused_lm_head={args.fused_lm_head}, topk={args.rollout_top_logprobs_num}, "
        f"r3={args.r3}, router={args.router}, port={args.tinker_port}, checkpoints={args.checkpoint_root}"
    )

    # SGLang refuses the final 6 positions of its context to prompts (131066 + 6 = 131072),
    # and TorchTitan requires --seq-length to be a multiple of 128 and >= max_tokens_per_gpu.
    sglang_ctx = args.context_len + 6
    titan_seq_len = ((max(sglang_ctx, args.max_tokens_per_gpu) + 127) // 128) * 128

    train_backend_args = (
        "--train-backend torchtitan "
        "--titan-model-name inkling2 "
        "--titan-model-flavor looped "
        f"--seq-length {titan_seq_len} "
        f"--expert-model-parallel-size {args.ep} "
        f"--context-parallel-size {args.cp} "
        f"--dp-replicate-size {args.dp_replicate_size} "
        "--use-dynamic-batch-size "
        f"--max-tokens-per-gpu {args.max_tokens_per_gpu} "
        f"{'--balance-data ' if args.balance_data else ''}"
        "--tinker-train-mode full "
        f"{'--titan-row-norm-projection ' if args.row_norm_projection else ''}"
        f"{'--titan-fsdp-gather-once ' if args.titan_fsdp_gather_once else ''}"
    )

    head_args = (
        f"--fused-lm-head-logprobs --fused-lm-head-chunk-size {args.fused_lm_head_chunk_size} "
        if args.fused_lm_head
        else ""
    )

    ckpt_args = f"--hf-checkpoint {args.hf_checkpoint} --model-name inkling2 "

    tinker_args = (
        f"--tinker-server-port {args.tinker_port} "
        f"--tinker-checkpoint-root {args.checkpoint_root} "
        f"--tinker-base-model {args.model_name} "
        f"--tinker-max-tokens-per-datum {args.max_tokens_per_datum} "
        f"--tinker-unit-token-budget {args.unit_token_budget} "
        f"--tinker-max-concurrent-samples {args.max_concurrent_samples} "
    )

    topk_args = (
        f"--rollout-top-logprobs-num {args.rollout_top_logprobs_num} "
        if args.rollout_top_logprobs_num > 0
        else ""
    )
    r3_args = "--use-rollout-routing-replay " if args.r3 else ""

    # Initial optimizer config; per-step AdamParams arrive from the Tinker client.
    optimizer_args = f"--optimizer {args.optimizer} --lr {args.lr} --lr-decay-style constant --weight-decay 0.017 "

    sglang_args = (
        f"--rollout-num-gpus-per-engine {args.rollout_num_gpus_per_engine} "
        f"{f'--sglang-ep-size {args.sglang_ep_size} ' if args.sglang_ep_size and args.sglang_ep_size > 1 else ''}"
        f"--sglang-mem-fraction-static {args.sglang_mem_fraction_static} "
        f"--sglang-context-length {sglang_ctx} "
        f"--sglang-attention-backend {args.sglang_attention_backend} "
        f"{f'--sglang-moe-runner-backend {args.sglang_moe_runner_backend} ' if args.sglang_moe_runner_backend else ''}"
        f"{'--sglang-disable-custom-all-reduce ' if args.sglang_disable_custom_all_reduce else ''}"
        f"--sglang-page-size {args.sglang_page_size} "
        f"{f'--sglang-bf16-gemm-backend {args.sglang_bf16_gemm_backend} ' if args.sglang_bf16_gemm_backend and args.sglang_bf16_gemm_backend != 'auto' else ''}"
        f"--sglang-chunked-prefill-size {args.sglang_chunked_prefill_size} "
        f"--sglang-max-running-requests {args.sglang_max_running_requests} "
        f"--router {args.router} "
        f"--router-balance-abs-threshold {args.router_balance_abs_threshold} "
        f"--router-balance-rel-threshold {args.router_balance_rel_threshold} "
        "--sglang-decode-log-interval 1000 "
    )

    update_weight_args = (
        f"--pause-generation-mode {args.pause_generation_mode} "
        f"--update-weight-buffer-size {args.update_weight_buffer_size} "
    )

    topology_args = (
        f"--num-gpus-per-node {args.num_gpus_per_node} "
        f"--actor-num-nodes {args.actor_num_nodes} "
        f"--actor-num-gpus-per-node {args.actor_num_gpus_per_node} "
        f"--rollout-num-gpus {args.rollout_num_gpus} "
    )

    train_args = (
        f"{ckpt_args} {train_backend_args} {head_args} {tinker_args} {topk_args} {r3_args} "
        f"{optimizer_args} {sglang_args} {update_weight_args} {topology_args} {args.extra_args} "
    )

    env_vars = {"SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND": "python"}
    for key in (
        "MILES_RAY_HEAD_FIRST",
        "MILES_INFERENCE_PYTHON",
        "MILES_TORCH_MEMORY_FRACTION",
        "PYTORCH_HIP_ALLOC_CONF",
        "SGLANG_USE_AITER",
        "ROCM_QUICK_REDUCE_QUANTIZATION",
    ):
        if key in os.environ:
            env_vars[key] = os.environ[key]
    for pair in args.extra_env_vars.split():
        if "=" in pair:
            k, v = pair.split("=", 1)
            env_vars[k] = v

    args.create_backend().execute_train(
        train_args=train_args,
        config=args,
        num_gpus_per_node=args.num_gpus_per_node,
        megatron_model_type=None,
        train_script="serve_tinker.py",
        extra_env_vars=env_vars,
    )


@app.callback()
def _callback() -> None:
    pass


if __name__ == "__main__":
    app()
