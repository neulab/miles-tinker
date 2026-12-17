"""Restore the three launcher helpers removed in the upstream argument reorganization."""

# An SGLang engine refuses (HTTP 400) a prompt of ``context_length - SGLANG_PROMPT_MARGIN`` tokens or more:
# TpModelWorker.get_worker_info sets max_req_len = context_length - 1 and max_req_input_len = max_req_len - 5,
# and validate_input_length (sglang/srt/managers/utils.py) refuses len(input_ids) >= max_req_input_len. The
# gateway admits prompts up to --rollout-max-context-len - 1 tokens (_clamp_max_new_tokens in
# miles/tinker/runtime.py), so the engines need this many tokens of context over it. The same rule holds in
# the miles-latest-cu13 and dev-202610102218 images; it assumes no speculative decoding (EAGLE reserves its
# draft tokens on top) and a KV pool of at least one context (SGLang takes the smaller of the two).
SGLANG_PROMPT_MARGIN = 6


def engine_context_length(rollout_max_context_len: int) -> int:
    """The SGLang ``--context-length`` that takes every request the gateway admits under
    ``--rollout-max-context-len``: prompts up to ``rollout_max_context_len - 1`` tokens, and completions the
    gateway clamps to ``rollout_max_context_len`` (SGLang caps max_new_tokens at
    ``context_length - 2 - prompt_len``, which this context also covers)."""
    return rollout_max_context_len + SGLANG_PROMPT_MARGIN


def cp_shard_tokens(row_tokens: int, cp: int, pad: int) -> int:
    """Tokens one CP rank holds for a ``row_tokens`` row: two equal zigzag chunks, padded to a multiple of ``pad``."""
    shard = 2 * -(-row_tokens // (2 * cp))
    return -(-shard // pad) * pad


def max_datum_tokens(max_tokens_per_gpu: int, cp: int, pad: int) -> int:
    """The longest row whose CP shard fits one microbatch of ``max_tokens_per_gpu`` tokens per rank."""
    return cp * (max_tokens_per_gpu // pad * pad)
