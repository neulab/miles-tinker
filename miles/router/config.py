from miles.utils.pydantic_utils import FrozenStrictBaseModel


class MilesRouterConfig(FrozenStrictBaseModel):
    host: str
    port: int
    max_connections: int | None
    timeout: float | None
    health_check_interval: float
    health_check_failure_threshold: int
    prefix_routing: bool
    balance_abs_threshold: int
    balance_rel_threshold: float


def compute_miles_router_config(args, *, host: str, port: int) -> MilesRouterConfig:
    router_args = getattr(args, "router_args", None) or {}
    balance_abs = router_args.get("balance_abs_threshold")
    balance_rel = router_args.get("balance_rel_threshold")
    policy = getattr(args, "sglang_router_policy", None) or router_args.get("policy")
    return MilesRouterConfig(
        host=host,
        port=port,
        max_connections=args.miles_router_max_connections,
        timeout=args.miles_router_timeout,
        health_check_interval=args.rollout_health_check_interval,
        health_check_failure_threshold=args.miles_router_health_check_failure_threshold,
        prefix_routing=policy in (None, "cache_aware"),
        balance_abs_threshold=64 if balance_abs is None else int(balance_abs),
        balance_rel_threshold=1.5 if balance_rel is None else float(balance_rel),
    )
