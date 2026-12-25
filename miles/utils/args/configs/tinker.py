from miles.utils.args.schema import A, Arg, BaseConfig


def is_tinker_critic(args) -> bool:
    """Native training and standalone loss callers can use namespaces without gateway settings."""
    return (
        getattr(args, "tinker_model_role", "policy") == "critic"
    )  # config-access-exempt: native namespaces omit gateway flags


class TinkerConfig(BaseConfig):
    tinker_lora_groups: list[str] | None = None

    tinker_model_role: A[
        str, Arg(choices=["policy", "critic"], help="Serve a policy or a standalone full-training value model")
    ] = "policy"
    tinker_critic_head: A[
        str, Arg(choices=["value", "lm"], help="Use a value head or the pretrained LM head (TP=1)")
    ] = "value"
    tinker_critic_head_only: A[
        bool, Arg(help="Freeze the standalone critic backbone and train only the value projection and its bias")
    ] = False
    tinker_critic_num_bins: A[
        int, Arg(help="Value head outputs per token. Use 1 for MSE or BCE and 101 for standard HL-Gauss.")
    ] = 1
    tinker_critic_head_init_std: A[
        float | None, Arg(help="Standard deviation of initial critic head weights (default: 1 / (hidden_size + 1)).")
    ] = None
    tinker_server_host: A[str, Arg()] = "0.0.0.0"
    tinker_server_port: A[int, Arg()] = 10613
    tinker_base_model: A[
        str | None,
        Arg(help="Model name advertised by the gateway (default: --hf-checkpoint)"),
    ] = None
    tinker_checkpoint_root: A[
        str | None,
        Arg(help="Directory for tinker:// checkpoints (required by serve_tinker.py)"),
    ] = None
    tinker_public_url: A[
        str | None,
        Arg(
            help="URL clients reach the gateway at, e.g. https://gw.example.com/tinker/ behind a TLS or path-prefix "
            "ingress; download URLs are built from it (default: the URL each request arrived at)"
        ),
    ] = None
    tinker_train_mode: A[
        str,
        Arg(
            choices=["lora", "full"],
            help="'lora' serves multi-LoRA slots; 'full' fine-tunes the base weights for a single tenant",
        ),
    ] = "lora"
    tinker_lease_timeout_s: A[
        float,
        Arg(help="Seconds without a heartbeat before a session's models and slots are released"),
    ] = 600.0
    tinker_max_concurrent_samples: A[
        int,
        Arg(help="Maximum in-flight /generate posts across all sampling requests"),
    ] = 512
    tinker_coalesce_wait_s: A[
        float,
        Arg(help="Idle seconds a forward_backward batch waits for more chunks of a request still arriving (0 disables)"),
    ] = 0.3
    tinker_coalesce_max_wait_s: A[
        float,
        Arg(help="Cap on the total coalesce wait for one batch, however many chunks keep arriving"),
    ] = 2.0
    tinker_retrieve_poll_timeout_s: A[
        float,
        Arg(help="Long-poll cap on /retrieve_future in seconds; keep below the SDK's 45 s (default: 30)"),
    ] = 30.0
    tinker_unit_token_budget: A[
        int,
        Arg(help="Maximum tokens the scheduler packs into one training work unit (default: 262144)"),
    ] = 262_144
    rollout_max_context_len: A[
        int | None,
        Arg(help="Limit gateway generation to this context, leaving engine-only prompt and speculative padding."),
    ] = None
    tinker_max_tokens_per_datum: A[
        int | None,
        Arg(help="Optional cap on tokens (model_input + target) of one Datum (default: model/trainer limit)"),
    ] = None
    tinker_max_tokens_per_request: A[
        int,
        Arg(help="Maximum total tokens of one forward/forward_backward request (default: 4000000)"),
    ] = 4_000_000
    tinker_sampler_versions_to_keep: A[
        int,
        Arg(help="LoRA: sampler adapter versions kept loaded on the engines per model (default: 3)"),
    ] = 3
    tinker_routing_replay_policy: A[
        str,
        Arg(
            choices=["strict", "natural"],
            help=(
                "With --use-rollout-routing-replay: a datum without cached routing fails the request "
                "('strict') or trains through the live router with a logged metric ('natural', default)"
            ),
        ),
    ] = "natural"
    tinker_routing_capture_mode: A[
        str,
        Arg(
            choices=["auto", "full", "incremental"],
            help=(
                "R3 capture: auto uses weight-version-gated incremental routing (fresh full capture after each "
                "base weight push, incremental within an epoch); full always transfers every prefix row."
            ),
        ),
    ] = "auto"
    tinker_routing_cache_max_bytes: A[
        int,
        Arg(help="Byte cap of the gateway's rollout routing cache; unpinned leaves are evicted LRU (default: 128 GiB)"),
    ] = 137_438_953_472
    tinker_routing_cache_ttl_s: A[
        float,
        Arg(help="Seconds a cached rollout routing survives after capture (default: 21600)"),
    ] = 21600.0
    tinker_routing_prefix_stride: A[
        int,
        Arg(help="Token stride of the routing cache's prefix-hash index (default: 256)"),
    ] = 256
    tinker_r3_check: A[
        bool,
        Arg(help="Enable routing_replay_manager.enable_check_replay_result on the gateway's trainer"),
    ] = False
    tinker_topk_cache_max_bytes: A[
        int,
        Arg(help="Byte cap of the gateway's rollout top-K logprob cache for score_centering (default: 32 GiB)"),
    ] = 34_359_738_368
    tinker_topk_cache_ttl_s: A[
        float,
        Arg(help="Seconds a cached rollout top-K entry survives after capture (default: 21600)"),
    ] = 21600.0
    tinker_topk_prefix_stride: A[
        int,
        Arg(help="Token stride of the top-K cache's prefix-hash index (default: 256)"),
    ] = 256
