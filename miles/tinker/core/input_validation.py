import math
import re

from miles.tinker.core.types import LOSS_FN_INPUTS, LOSS_INPUT_KEYS, CommandOp, GatewayConfig, UserInputError


def validate_model_config(lora_config: dict, config: GatewayConfig) -> None:
    """Reject per-model settings that conflict with the fixed server adapter layout."""
    if lora_config.get("seed") is not None:
        raise UserInputError("lora_config.seed is not supported: adapter initialization is not per-model seedable")
    layout = {
        "train_attn": config.trains_attn,
        "train_mlp": config.trains_mlp,
        "train_unembed": config.trains_unembed,
    }
    for field, layout_trains in layout.items():
        requested = lora_config.get(field)
        if requested is not None and requested != layout_trains:
            raise UserInputError(
                f"lora_config.{field}={requested} conflicts with this gateway's adapter layout "
                f"({field}={layout_trains}); the layout is fixed by the gateway target selection at server start"
            )
    rank = lora_config.get("rank", 32)
    if type(rank) is not int or not 1 <= rank <= config.max_lora_rank:
        raise UserInputError(f"lora_config.rank must be an integer in [1, {config.max_lora_rank}], got {rank!r}")


def _critic_inputs(op: CommandOp, payload: dict, gateway: GatewayConfig) -> tuple[str, ...]:
    if payload["loss_fn"] != "ppo":
        raise UserInputError("The critic requires loss_fn='ppo'")
    config = payload.get("loss_fn_config")
    if config is None:
        config = {}
    if not isinstance(config, dict):
        raise UserInputError("loss_fn_config must be an object")
    loss = config.get("critic_loss", "mse")
    if loss not in ("mse", "bce", "hl_gauss"):
        raise UserInputError("critic_loss must be 'mse', 'bce' or 'hl_gauss'")
    if gateway.critic_head == "lm":
        labels = ("negative_token_id", "positive_token_id")
        if loss != "bce" or config.keys() != {"critic_loss", *labels}:
            raise UserInputError("The LM critic requires BCE, negative_token_id and positive_token_id")
        # The SDK can serialize numeric loss options as floats.
        for key in labels:
            value = config[key]
            if type(value) not in (int, float) or not 0 <= value < gateway.vocab_size or int(value) != value:
                raise UserInputError(f"{key} must be an integer in the model vocabulary")
        if config["negative_token_id"] == config["positive_token_id"]:
            raise UserInputError("The LM critic requires distinct prediction token IDs")
        return () if op == CommandOp.FORWARD_ONLY else ("returns", "weights")
    num_bins = gateway.critic_num_bins
    if (loss == "hl_gauss") != (num_bins > 1):
        raise UserInputError(f"critic_loss={loss} is incompatible with --tinker-critic-num-bins {num_bins}")
    if loss == "hl_gauss":
        if config.keys() - {"critic_loss", "vmin", "vmax", "sigma"} or "values" in payload["datums"][0]:
            raise UserInputError("HL-Gauss accepts critic_loss, vmin, vmax and optional sigma, without old values")
        for key in ("vmin", "vmax", "sigma"):
            if key == "sigma" and key not in config:
                continue
            value = config.get(key)
            if type(value) not in (float, int) or not math.isfinite(value):
                raise UserInputError(f"HL-Gauss requires a finite {key}")
        if config["vmin"] >= config["vmax"] or ("sigma" in config and config["sigma"] <= 0):
            raise UserInputError("HL-Gauss requires vmin < vmax and positive sigma")
        return () if op == CommandOp.FORWARD_ONLY else ("returns", "weights")
    if config.keys() - {"critic_loss", "value_clip"}:
        raise UserInputError("The scalar critic accepts only critic_loss and value_clip")
    if op == CommandOp.FORWARD_ONLY:
        if "value_clip" in config:
            raise UserInputError("Scoring does not use value_clip")
        return ()
    clipped = "values" in payload["datums"][0]
    if loss == "bce":
        if clipped or "value_clip" in config:
            raise UserInputError("BCE does not support old values or value_clip")
        return ("returns", "weights")
    if "value_clip" in config:
        radius = config["value_clip"]
        if not clipped or type(radius) not in (float, int) or not math.isfinite(radius) or radius < 0:
            raise UserInputError("value_clip requires old values and a finite nonnegative radius")
    return ("returns", "weights", "values") if clipped else ("returns", "weights")


def _in_support(targets, lo: float, hi: float, weights=None) -> bool:
    # The gateway decodes dense arrays. Direct callers can also provide Python lists.
    if isinstance(targets, (list, tuple)):
        return all(lo <= y <= hi or (weights is not None and weights[i] == 0) for i, y in enumerate(targets))
    valid = (targets >= lo) & (targets <= hi)
    if weights is not None:
        valid |= weights == 0
    return bool(valid.all())


def validate_batch_payload(op: CommandOp, payload: dict, config: GatewayConfig) -> None:
    critic = config.model_role == "critic"
    if critic and op in (CommandOp.SAVE_WEIGHTS_FOR_SAMPLER, CommandOp.SAVE_WEIGHTS_EXTERNAL):
        raise UserInputError("A critic cannot export sampling weights")
    if not op.is_batch():
        return
    datums = payload["datums"]
    if not datums:
        raise UserInputError("forward_backward with no data")
    if len(datums) > config.max_datums_per_request:
        raise UserInputError(f"{len(datums)} datums exceeds max_datums_per_request={config.max_datums_per_request}")
    required_inputs = _critic_inputs(op, payload, config) if critic else LOSS_FN_INPUTS.get(payload["loss_fn"])
    if required_inputs is None:
        raise UserInputError(f"unknown loss_fn {payload['loss_fn']!r}; known: {sorted(LOSS_FN_INPUTS)}")
    loss_fn_config = payload.get("loss_fn_config")
    if not critic and loss_fn_config is not None:
        if not isinstance(loss_fn_config, dict):
            raise UserInputError("loss_fn_config must be an object")
        config_keys = {
            "ppo": ("clip_low_threshold", "clip_high_threshold"),
            "cispo": ("clip_low_threshold", "clip_high_threshold"),
            "dro": ("beta",),
            "score_centering": (
                "tis_clip",
                "mis_low",
                "mis_high",
                "score_centering_tis_clip",
                "score_centering_mis_low",
                "score_centering_mis_high",
            ),
        }.get(payload["loss_fn"], ())
        for key in config_keys:
            if key in loss_fn_config:
                value = loss_fn_config[key]
                if type(value) not in (int, float) or not math.isfinite(value):
                    raise UserInputError(f"loss_fn_config[{key!r}] must be a finite number")
        if payload["loss_fn"] == "score_centering":
            mode = loss_fn_config.get("score_centering_is", "none")
            if mode not in ("none", "tis", "mis"):
                raise UserInputError(
                    f"loss_fn_config['score_centering_is'] must be one of ('none', 'tis', 'mis'), got {mode!r}"
                )
            tis_clip = loss_fn_config.get("tis_clip", loss_fn_config.get("score_centering_tis_clip"))
            if tis_clip is not None and tis_clip <= 0:
                raise UserInputError(f"loss_fn_config['tis_clip'] must be > 0, got {tis_clip!r}")
            mis_low = loss_fn_config.get("mis_low", loss_fn_config.get("score_centering_mis_low"))
            mis_high = loss_fn_config.get("mis_high", loss_fn_config.get("score_centering_mis_high"))
            if mis_low is not None and mis_low < 0:
                raise UserInputError(f"loss_fn_config['mis_low'] must be >= 0, got {mis_low!r}")
            if mis_high is not None and mis_high <= 0:
                raise UserInputError(f"loss_fn_config['mis_high'] must be > 0, got {mis_high!r}")
            if mis_low is not None and mis_high is not None and mis_low >= mis_high:
                raise UserInputError(
                    f"loss_fn_config['mis_low'] ({mis_low}) must be < loss_fn_config['mis_high'] ({mis_high})"
                )
    total_tokens = 0
    for index, datum in enumerate(datums):
        validate_token_ids(datum["tokens"], config.vocab_size, f"datum {index}: model_input")
        validate_token_ids(datum["target_tokens"], config.vocab_size, f"datum {index}: target_tokens")
        if len(datum["tokens"]) > config.max_tokens_per_datum:
            raise UserInputError(f"datum {index}: {len(datum['tokens'])} tokens exceeds {config.max_tokens_per_datum}")
        total_tokens += len(datum["tokens"])
        for wire_key in required_inputs:
            values = datum.get(LOSS_INPUT_KEYS[wire_key])
            if values is None:
                raise UserInputError(
                    f"datum {index}: loss_fn {payload['loss_fn']!r} needs loss_fn_inputs[{wire_key!r}]"
                )
            if len(values) != datum["target_len"]:
                raise UserInputError(
                    f"datum {index}: loss_fn_inputs[{wire_key!r}] has {len(values)} values "
                    f"for {datum['target_len']} target tokens"
                )
        if critic and (loss_fn_config or {}).get("critic_loss") == "bce" and "returns" in required_inputs:
            if not _in_support(datum["returns"], 0, 1):
                raise UserInputError(f"datum {index}: BCE returns must be in [0, 1]")
        if critic and config.critic_num_bins > 1 and "returns" in required_inputs:
            if not _in_support(datum["returns"], loss_fn_config["vmin"], loss_fn_config["vmax"], datum["weights"]):
                raise UserInputError(f"datum {index}: HL-Gauss returns must be in [vmin, vmax]")
        unread = [
            wire_key
            for wire_key, datum_key in LOSS_INPUT_KEYS.items()
            if wire_key not in required_inputs and datum_key in datum
        ]
        if unread:
            raise UserInputError(
                f"datum {index}: loss_fn {payload['loss_fn']!r} does not read loss_fn_inputs {unread}"
            )
    if total_tokens > config.max_tokens_per_request:
        raise UserInputError(f"{total_tokens} tokens exceeds max_tokens_per_request={config.max_tokens_per_request}")


def validate_sample_payload(payload: dict, config: GatewayConfig) -> None:
    validate_token_ids(payload["prompt_tokens"], config.vocab_size, "prompt")
    max_tokens = payload["sampling_params"]["max_tokens"]
    if type(max_tokens) is not int or max_tokens < 0:
        raise UserInputError("sampling_params.max_tokens must be a nonnegative integer")
    prompt_length = len(payload["prompt_tokens"])
    # compute_logprobs scores a full sampled sequence with max_tokens=1; at the window it is clamped to 0
    scoring = bool(payload.get("prompt_logprobs") or payload.get("topk_prompt_logprobs"))
    if prompt_length > config.max_tokens_per_sample or (
        max_tokens > 0 and prompt_length == config.max_tokens_per_sample and not scoring
    ):
        raise UserInputError(
            f"prompt is too long: {prompt_length} prompt tokens leave no generation budget "
            f"in the {config.max_tokens_per_sample}-token context window"
        )
    num_samples = payload.get("num_samples", 1)
    if type(num_samples) is not int or not 1 <= num_samples <= config.max_samples_per_request:
        raise UserInputError(f"num_samples must be an integer in [1, {config.max_samples_per_request}]")
    topk = payload.get("topk_prompt_logprobs", 0)
    if type(topk) is not int or topk < 0:
        raise UserInputError("topk_prompt_logprobs must be a nonnegative integer")


def validate_seq_id(value, name: str, minimum: int = 1) -> int:
    # request seq_ids are 1-based (last_enqueued_seq_id starts at 0); idempotency keys are 0-based
    if not isinstance(value, int) or value < minimum:
        raise UserInputError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def validate_checkpoint_segment(segment: str) -> None:
    """Reject client path segments that could escape the checkpoint root."""
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", segment) is None:
        raise UserInputError(f"invalid checkpoint path segment {segment!r}")


def validate_model_id_segment(segment: str) -> None:
    """Validate the model_id segment of a tinker:// URI (allows ':' as in session:train:seq)."""
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}", segment) is None:
        raise UserInputError(f"invalid checkpoint path segment {segment!r}")


# the SDK's range for ttl_seconds
MIN_TTL_S = 3600
MAX_TTL_S = 10 * 365 * 24 * 3600


def validate_ttl_seconds(ttl_seconds) -> None:
    if ttl_seconds is not None and not (type(ttl_seconds) is int and MIN_TTL_S <= ttl_seconds <= MAX_TTL_S):
        raise UserInputError(
            f"ttl_seconds must be an integer between {MIN_TTL_S} and {MAX_TTL_S}, got {ttl_seconds!r}"
        )


def validate_save_options(ttl_seconds: int | None, user_metadata: dict | None) -> None:
    validate_ttl_seconds(ttl_seconds)
    if user_metadata is not None:
        raise UserInputError("user_metadata is not supported by this gateway")


def validate_token_ids(tokens: list, vocab_size: int, field: str) -> None:
    if any(type(token) is not int or not 0 <= token < vocab_size for token in tokens):
        raise UserInputError(f"{field} must contain integer token IDs in [0, {vocab_size})")


def validate_checkpoint_metadata(meta, shown_path: str) -> None:
    fields = {
        "tenant_digest": (str,),
        "base_model": (str,),
        "lora_rank": (int,),
        "lora_alpha": (int, float),
        "train_attn": (bool,),
        "train_mlp": (bool,),
        "train_unembed": (bool,),
    }
    if not isinstance(meta, dict) or any(type(meta.get(key)) not in types for key, types in fields.items()):
        raise UserInputError(f"checkpoint {shown_path!r} has invalid or unsupported metadata")
    if meta.get("train_mode", "lora") not in ("lora", "full"):
        raise UserInputError(f"checkpoint {shown_path!r} has invalid or unsupported metadata")
    if meta.get("train_mode", "lora") == "full":
        return  # full fine-tuning checkpoints carry no adapter
    if meta["lora_rank"] <= 0 or not math.isfinite(meta["lora_alpha"]):
        raise UserInputError(f"checkpoint {shown_path!r} has invalid LoRA metadata")
