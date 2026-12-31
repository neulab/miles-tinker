# Deploying a Miles Tinker Gateway

Cluster- and project-specific batch scripts (`sbatch` / `qsub` / site profiles / dataset mounts) belong in the
consuming project repository rather than in `miles-tinker`. This directory provides:

- **`deploy/clients/`** — cluster-agnostic Tinker SDK verification probes (`tinker_sdk_smoke.py`,
  `tinker_onpolicy_check.py`, `tinker_cp_parity.py`, `tinker_r3_probe.py`, `tinker_mfu_bench.py`,
  `perf_report.py`).
- **`deploy/babel/`** — reference Slurm deployment for CMU Babel.
- **Model gateway launchers** live in **`examples/tinker/`** and are invoked from any multi-node Ray cluster
  (Slurm, PBS, or Kubernetes).

---

## 1. Architecture Overview

A disaggregated Tinker gateway splits an \(N\)-node allocation into **trainer nodes** (Megatron or TorchTitan)
and **rollout nodes** (SGLang engines behind `sgl-router`), coordinated over a shared Ray cluster:

```text
Tinker SDK / Platoon client ──HTTP──► serve_tinker.py (FastAPI gateway on Ray head)
                                           │
                          ┌────────────────┴────────────────┐
                          ▼                                 ▼
              Trainer Ray actors                    sgl-router ──► M SGLang engines
      (Megatron or TorchTitan FSDP+EP)               (TP1 / TP2 / TP8 inference)
```

### Node placement conventions
- **Homogeneous nodes (same container on all nodes)**: by default, `miles/ray/placement_group.py` sorts the Ray
  head node last (`sort_bundles_head_last`) so trainer ranks avoid sharing CPU with the driver/client on node 0.
- **Heterogeneous nodes (e.g., host-venv TorchTitan trainer + container SGLang rollout workers)**: set
  `MILES_RAY_HEAD_FIRST=1` so trainer bundles land on the Ray head node (and lowest-IP trainer workers) while
  rollout engines land on the worker nodes.
- **External Ray cluster**: when your batch script starts `ray start --head` / `ray start --address=...` itself,
  export `MILES_SCRIPT_EXTERNAL_RAY=1` so the gateway launcher attaches to the existing Ray cluster instead of
  spawning a local one.

---

## 2. Gateway Launchers & Model Recipes

All launchers accept `--mode {lora,full}`, `--num-gpus-per-node`, `--actor-num-nodes`, `--rollout-num-gpus`,
`--hf-checkpoint`, `--model-name`, `--checkpoint-root`, `--host`, `--port`, and `--extra-args` (forwarded
verbatim to `serve_tinker.py`).

### Inkling-2-Mini (TorchTitan FSDP + EP8, 128K full fine-tuning)
Launcher: `examples/tinker/run_inkling2_mini_gateway.py`

1. **Prepare BF16 weights** (if starting from FP8 weights):
   ```bash
   python tools/convert_inkling2_to_bf16.py --src /path/to/Inkling-2-Mini --dst /path/to/Inkling-2-Mini-bf16
   ```
2. **Launch the gateway** on an already-started Ray cluster (example: 4 × 8-GPU nodes in `3:1` topology —
   1 trainer node with EP8 + 3 rollout nodes with 24 TP1 SGLang engines):
   ```bash
   python examples/tinker/run_inkling2_mini_gateway.py \
     --hf-checkpoint /path/to/Inkling-2-Mini-bf16 \
     --model-name thinkingmachines/Inkling-2-Mini \
     --checkpoint-root /path/to/checkpoints \
     --num-gpus-per-node 8 \
     --actor-num-nodes 1 \
     --actor-num-gpus-per-node 8 \
     --rollout-num-gpus 24 \
     --ep-size 8 \
     --dp-replicate 1 \
     --context-len 131066 \
     --max-tokens-per-datum 131067 \
     --unit-token-budget 1310670 \
     --rollout-top-logprobs-num 32 \
     --host 0.0.0.0 --port 8000
   ```
   - For **2:2** topology (2 trainer nodes = 16 GPUs EP8 × DP2, 16 TP1 engines): pass `--actor-num-nodes 2 --rollout-num-gpus 16 --dp-replicate 2 --unit-token-budget 2097072`.
   - For **Rollout Routing Replay (R3)**: add `--routing-replay`.
   - For **score_centering + TIS** (`score_centering_is: tis`), keep `--rollout-top-logprobs-num 32` (or `>= top_k`) so SGLang caches top-K logprobs per rollout token.
   - Default SGLang router tuning in the launcher uses `--router-balance-abs-threshold 6 --router-balance-rel-threshold 1.2` and `--sglang-chunked-prefill-size 16384`.
   - On **AMD ROCm / heterogeneous clusters**: run the Ray head + TorchTitan trainer in a ROCm PyTorch/TorchTitan host venv and the SGLang rollout workers in an SGLang ROCm container, with `MILES_RAY_HEAD_FIRST=1` and `MILES_INFERENCE_PYTHON=/opt/venv/bin/python3`.

### Muse-Glimmer-30B (Megatron TP4 + TP2 SGLang, 128K full fine-tuning)
Launcher: `examples/tinker/run_qwen3_6_35b_a3b_gateway.py` (`--model-variant glimmer-30b`)

```bash
python examples/tinker/run_qwen3_6_35b_a3b_gateway.py \
  --model-variant glimmer-30b \
  --hf-checkpoint /path/to/Muse-Glimmer-30B \
  --model-name meta-models/Muse-Glimmer-30B \
  --checkpoint-root /path/to/checkpoints \
  --num-gpus-per-node 8 \
  --actor-num-nodes 2 \
  --rollout-num-gpus 24 \
  --tp 4 --no-routing-replay \
  --context-len 131066 \
  --max-tokens-per-gpu 131067 \
  --max-tokens-per-datum 131067 \
  --unit-token-budget 1310670 \
  --extra-args "--sglang-attention-backend fa3 --sglang-language-model-only --lr 1e-6 --router-policy cache_aware --router-balance-abs-threshold 16 --router-balance-rel-threshold 1.5"
```
- Requires a Megatron-Bridge build with the builder-backed Glimmer bridge (`USE_MODEL_CONFIG_FOR_CONVERSION`), matching Megatron-LM, and `transformers>=5.15`.
- `--context-len 131066` maps to SGLang's 131072 `max_position_embeddings` (6-token headroom).

For Glimmer 1.5 with an adaptive speculative assistant, see [Online DFlash-2](../docs/fork/online-dflash.md).

### Qwen3.6-35B-A3B / Qwen3.8-27B / Qwen3.5-4B (Megatron)
Launcher: `examples/tinker/run_qwen3_6_35b_a3b_gateway.py`

- **Qwen3.6-35B-A3B (MoE + R3 + fused fp32 head)**: default `--model-variant 35b-a3b` (TP1/EP8 training, R3 enabled).
- **Qwen3.8-27B (dense, 128K)**: `--model-variant 27b --tp 4 --no-routing-replay --context-len 131072 --max-tokens-per-gpu 131073 --max-tokens-per-datum 131073 --unit-token-budget 1310730`.
- **Qwen3.5-4B (parity / smoke)**: `--model-variant 4b` (supports `--cp 2` context-parallel parity checks).

---

## 3. Health Checks, Timeouts, and Resume

1. **Wait for readiness** before starting your RL client:
   ```bash
   curl -sf "http://${HEAD_IP}:${TINKER_PORT}/api/v1/healthz"
   ```
   `/api/v1/healthz` returns `200` once the gateway, trainer actors, and SGLang engines are ready, and returns `503`
   with a diagnostic reason if all trainer cells die.
2. **Connect clients** by setting:
   ```bash
   export TINKER_BASE_URL="http://${HEAD_IP}:${TINKER_PORT}"
   export TINKER_API_KEY="tml-local-dev-key"   # must start with tml-
   ```
3. **Weight-update keep-alive**: `miles` automatically sets `SGLANG_TIMEOUT_KEEP_ALIVE=600` on engines and expires
   idle pooled HTTP connections after 2 s, preventing keep-alive reset failures during multi-bucket weight syncs.
4. **Checkpoint resume**: restart the gateway with the same `--checkpoint-root` and `TINKER_API_KEY` tenant. Full
   fine-tuning checkpoints include `tinker_meta.json` sidecars so `load_state` / `weights_info` resume cleanly across
   sessions and job restarts.

---

## 4. Verification Probes (`deploy/clients/`)

Run these against any live gateway endpoint before launching a long RL job:

| Script | Purpose |
|---|---|
| `deploy/clients/tinker_sdk_smoke.py` | End-to-end SDK check: session, `forward_backward`, `optim_step`, sampler push, `sample`, `save_state`/`load_state`, stop strings/tokens |
| `deploy/clients/tinker_onpolicy_check.py` | Verifies sampler vs trainer logprob agreement (KL / max abs diff) |
| `deploy/clients/tinker_r3_probe.py` | Verifies Rollout Routing Replay (`routing_id` / `routing_handle` coverage metrics) |
| `deploy/clients/tinker_cp_parity.py` | Compares CP=1 vs CP>1 logprobs, losses, and grad norms against a TP noise reference |
| `deploy/clients/tinker_mfu_bench.py` | Measures sustained training MFU and throughput on RL-shaped datums |

See `docs/fork/README.md` for detailed documentation on full fine-tuning, R3, fused LM head, MFU, and launcher flags.
