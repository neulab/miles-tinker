# Online DFlash-2 training for Glimmer

The Tinker full fine-tuning gateway can adapt the
[Muse-Glimmer-1.5-30B assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)
on the training data of the [matching policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B).
The assistant proposes tokens. SGLang verifies them against the policy. With speculative decoding
alone the draft stays frozen. Add `--train-dflash` to update it alongside the policy.
No client or datum format change is required.

## Launch

Use the [Glimmer gateway recipe](../../deploy/README.md) with the 1.5 policy path in both
`--hf-checkpoint` and `--model-name`. Use a local BF16 assistant directory containing
`config.json` and `model.safetensors`, visible at the same path on all nodes.
One tested layout used TP8 training, TP4 inference, and full recomputation every two layers.
For a client limit of 262138 tokens, reserve at least one additional 16-token block on the engine.
Pass the following settings through the launcher's existing `--extra-args` option.

```bash
--train-dflash --sglang-speculative-algorithm DFLASH \
--sglang-speculative-draft-model-path /path/to/Muse-Glimmer-1.5-30B-assistant \
--sglang-speculative-num-draft-tokens 16 \
--sglang-speculative-accept-threshold-single 1.0 \
--sglang-speculative-accept-threshold-acc 1.0 \
--sglang-context-length 262160
```

Use the single-slot Megatron full trainer, packed THD, PP1, CP1 and sequence parallelism
when TP exceeds one. Keep training and inference disaggregated. Use `broadcast` or
`broadcast_packed` for weight transfer. Use one Miles-managed SGLang configuration with
DP attention off. Integrated MTP flags are incompatible with this separate assistant.

The rollout image needs DFlash-2, separate target and draft weight selectors, and the SGLang
external model registry. The registry was checked with SGLang 0.5.22.dev39+g6b5f3df.
Online engines reserve `SGLANG_EXTERNAL_MODEL_PACKAGE` for the Miles draft class. This class
reads the live context key/value projections because the stock fused path holds a copy from
startup. A conflicting external package fails startup. Keep the Miles package importable
by SGLang workers.

## What trains

Each trainer rank samples up to 16 anchors per optimizer window. It takes detached features
strictly before the anchor from the policy layers specified by the assistant. The context
must fit in the rank's sequence shard and stay within one packed example. The assistant
receives the verified anchor and 15 mask tokens. Supervision stops at the first masked,
zero-weight, zero-advantage or non-continuation label. Forward-only requests supply no samples.

The draft minimizes vocabulary cross entropy plus teacher-forced selector cross entropy on
top-16 hits. The sum is normalized by the global count of supervised draft tokens.
Draft gradients stop at the policy features, embeddings and vocabulary projection.
A separate AdamW optimizer uses the request's Adam settings and its own gradient clipping.
BF16 weights are replicated, with FP32 master weights and moments sharded across training
ranks. Each tensor must divide evenly across those ranks.

A rejected policy step also discards the draft window. A window with no eligible draft targets
can still update the policy. Each sampler publication sends separate policy and assistant
weight streams under one generation pause, then advances one sampler version.

## Recovery and verification

A full checkpoint includes one `dflash-<rank>-of-<world>.pt` shard per trainer rank.
Keep the same topology and assistant configuration on resume. Missing or incompatible shards
fail the load. A weights-only restore resets the draft optimizer and update count.
Resetting the policy to base reloads the original assistant.

Check `draft_updates`, `draft_tokens`, `draft_grad_norm`, `draft_loss`,
`draft_topk_recall` and, when there are hits, `draft_selector_loss` in the optimizer metrics.
Top-k recall measures reference tokens in the candidate set. Measure speculative acceptance
and end-to-end throughput separately on the rollout engines.
