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
    # remaining nodes serve TP1 SGLang engines.
    num_gpus_per_node: int = 8
    actor_num_nodes: int = 1
    actor_num_gpus_per_node: int = 8
    rollout_num_gpus: int = 8
    rollout_num_gpus_per_engine: int = 1

    # TorchTitan parallelism and training knobs (128K context by default; SGLang
    # adds a 6-token margin so 131066 -> 131072, matching Muse-Glimmer-30B).
    ep: int = 8
    cp: int = 1
    context_len: int = 131066
    max_tokens_per_gpu: int = 131067
    max_tokens_per_datum: int | None = None
    unit_token_budget: int | None = None
    row_norm_projection: bool = True
    optimizer: str = "adam"
    lr: float = 1e-6

    # Top-K logprob capture for score_centering (0 disables TopkCache).
    rollout_top_logprobs_num: int = 32
    # Clean server-side R3 (handle-less, resolved by (tenant, tokens)).
    r3: bool = False

    # Weight pushes: full fine-tuning retracts in-flight requests and drops KV cache.
    pause_generation_mode: str = "retract"
    update_weight_buffer_size: int = 512 * 1024 * 1024

    # Sampling engines.
    sglang_mem_fraction_static: float = 0.80
    sglang_attention_backend: str = "fa4"
    sglang_page_size: int = 128
    sglang_chunked_prefill_size: int = 8192
    sglang_max_running_requests: int = 256

    tinker_port: int = 10613
    extra_args: str = ""
    extra_env_vars: str = ""

    def __post_init__(self):
        assert self.mode == "full", f"Inkling-2-Mini gateway currently supports --mode full only, got {self.mode!r}"
        if self.hf_checkpoint is None:
            self.hf_checkpoint = f"{self.model_dir}/Inkling-2-Mini-bf16"
        if self.checkpoint_root is None:
            self.checkpoint_root = f"{self.output_dir}/tinker/{self.run_id}"
        if self.max_tokens_per_datum is None:
            self.max_tokens_per_datum = self.context_len + 1
        if self.unit_token_budget is None:
            self.unit_token_budget = self.max_tokens_per_datum * 10


@app.command()
@U.dataclass_cli
def prepare(args: ScriptArgs):
    """Download Inkling-2-Mini and convert MXFP4 weights to BF16 for TorchTitan."""
    raw_dir = f"{args.model_dir}/Inkling-2-Mini"
    U.exec_command_cpu(f"mkdir -p {args.model_dir}")
    U.exec_command_cpu(f"hf download {args.model_name} --local-dir {raw_dir}")
    if not os.path.exists(f"{args.hf_checkpoint}/model.safetensors.index.json"):
        U.exec_command_cpu(
            f"python tools/convert_inkling2_to_bf16.py --model-dir {raw_dir} --save-dir {args.hf_checkpoint}"
        )


@app.command()
@U.dataclass_cli
def serve(args: ScriptArgs):
    """Serve the Inkling-2-Mini Tinker gateway."""
    print(
        f"[run] inkling2-mini tinker gateway (torchtitan full-FT): "
        f"{args.actor_num_nodes}x{args.actor_num_gpus_per_node} train + {args.rollout_num_gpus} rollout GPUs, "
        f"ctx={args.context_len}, topk={args.rollout_top_logprobs_num}, r3={args.r3}, "
        f"port={args.tinker_port}, checkpoints={args.checkpoint_root}"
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
        "--use-dynamic-batch-size "
        f"--max-tokens-per-gpu {args.max_tokens_per_gpu} "
        "--tinker-train-mode full "
        f"{'--titan-row-norm-projection ' if args.row_norm_projection else ''}"
    )

    ckpt_args = f"--hf-checkpoint {args.hf_checkpoint} --model-name inkling2 "

    tinker_args = (
        f"--tinker-server-port {args.tinker_port} "
        f"--tinker-checkpoint-root {args.checkpoint_root} "
        f"--tinker-base-model {args.model_name} "
        f"--tinker-max-tokens-per-datum {args.max_tokens_per_datum} "
        f"--tinker-unit-token-budget {args.unit_token_budget} "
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
        f"--sglang-mem-fraction-static {args.sglang_mem_fraction_static} "
        f"--sglang-context-length {sglang_ctx} "
        f"--sglang-attention-backend {args.sglang_attention_backend} "
        f"--sglang-page-size {args.sglang_page_size} "
        "--sglang-bf16-gemm-backend torch "
        f"--sglang-chunked-prefill-size {args.sglang_chunked_prefill_size} "
        f"--sglang-max-running-requests {args.sglang_max_running_requests} "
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
        f"{ckpt_args} {train_backend_args} {tinker_args} {topk_args} {r3_args} "
        f"{optimizer_args} {sglang_args} {update_weight_args} {topology_args} {args.extra_args} "
    )

    env_vars = {"SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND": "python"}
    for pair in args.extra_env_vars.split():
        if "=" in pair:
            k, v = pair.split("=", 1)
            env_vars[k] = v

    U.execute_train(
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
