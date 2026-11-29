from miles.utils.args.schema import A, Arg, BaseConfig


class TinkerConfig(BaseConfig):
    tinker_lora_groups: list[str] | None = None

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
