"""Keyed SGLang engines (miles.utils.engine_auth): every engine and router request carries
``Authorization: Bearer <key>``, the key comes from a file (never argv), and a fake engine that
enforces SGLang 0.5.20's auth rule accepts every call the weight sync and the gateway make.

SGLang 0.5.20 (http_server.py, utils/auth.py): with --api-key, every route but /health and /metrics
needs the API key; with --admin-api-key, the admin routes need the admin key. MSL's lent pools run
one key for both (``"single_key": true``)."""

import asyncio
import json
from argparse import Namespace

import aiohttp
import httpx
import pytest
from aiohttp import web

from miles.backends.sglang_utils import keyed_router
from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient, probe_server_healthy
from miles.backends.sglang_utils.sglang_router_api_client import SGLangRouterApiClient
from miles.utils import engine_auth
from miles.utils.http_utils import GeneralHttpClientProvider

KEY = "sk-test-single-key"
OPEN_ROUTES = {"/health", "/metrics"}
ADMIN_ROUTES = {
    "/update_weights_from_disk",
    "/update_weights_from_tensor",
    "/update_weights_from_distributed",
    "/init_weights_update_group",
    "/destroy_weights_update_group",
    "/update_weight_version",
    "/pull_weights",
    "/pause_generation",
    "/continue_generation",
    "/flush_cache",
    "/release_memory_occupation",
    "/resume_memory_occupation",
    "/weights_checker",
    "/begin_weight_update",
    "/end_weight_update",
    "/load_lora_adapter_from_tensors",
    "/unload_lora_adapter",
    "/register_lora_adapter",
    "/start_profile",
    "/stop_profile",
}
RESPONSES = {
    "/server_info": {"tp_size": 1},
    "/model_info": {"weight_version": "7"},
}


class FakeEngine:
    """An SGLang engine's auth gate: 401 unless the request carries the key its route needs."""

    def __init__(self, api_key: str | None = KEY, admin_key: str | None = KEY) -> None:
        self.api_key, self.admin_key = api_key, admin_key
        self.seen: list[tuple[str, str | None]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        auth = request.headers.get("authorization")
        self.seen.append((path, auth))
        if path not in OPEN_ROUTES:
            needed = self.admin_key if (path in ADMIN_ROUTES and self.admin_key) else self.api_key
            if needed and auth != f"Bearer {needed}":
                return httpx.Response(401, json={"error": "Unauthorized"})
        return httpx.Response(200, json=RESPONSES.get(path, {"success": True}))


@pytest.fixture
def engine(monkeypatch):
    fake = FakeEngine()
    client = httpx.AsyncClient(transport=httpx.MockTransport(fake.handler))
    monkeypatch.setattr(GeneralHttpClientProvider, "client", classmethod(lambda cls: client))
    return fake


async def _every_engine_call(api: SGLangApiClient) -> None:
    await api.health_generate()
    await api.get_server_info()
    assert await api.get_weight_version() == "7"
    await api.pull_weights(target_version=3, local_checkpoint_dir="/l", source_dir="/s")
    await api.pause_generation(mode="retract")
    await api.flush_cache()
    await api.update_weights_from_disk(model_path="/l", weight_version="3")
    await api.update_weight_version("3")
    await api.continue_generation()
    await api.release_memory_occupation(tags=["kv_cache"])
    await api.resume_memory_occupation(tags=["kv_cache"])
    await api.check_weights(action="snapshot")


async def test_every_engine_call_carries_the_key(engine):
    await _every_engine_call(SGLangApiClient(server_url="http://engine:30000", api_key=KEY))
    assert engine.seen and all(auth == f"Bearer {KEY}" for _, auth in engine.seen)
    assert {"/pull_weights", "/update_weights_from_disk", "/update_weight_version", "/server_info"} <= {
        path for path, _ in engine.seen
    }


async def test_without_the_key_a_keyed_engine_refuses(engine):
    api = SGLangApiClient(server_url="http://engine:30000")
    with pytest.raises(httpx.HTTPStatusError) as raised:
        await api.get_server_info()
    assert raised.value.response.status_code == 401
    with pytest.raises(httpx.HTTPStatusError):
        await api.update_weights_from_disk(model_path="/l")
    assert not await probe_server_healthy("http://engine:30000", api_key=None)
    assert await probe_server_healthy("http://engine:30000", api_key=KEY)


async def test_a_separate_admin_key_is_not_supported(monkeypatch):
    """One key is sent everywhere: an engine with a different admin key refuses the weight-sync routes
    (MSL pools must run single_key)."""
    fake = FakeEngine(api_key=KEY, admin_key="sk-admin-other")
    client = httpx.AsyncClient(transport=httpx.MockTransport(fake.handler))
    monkeypatch.setattr(GeneralHttpClientProvider, "client", classmethod(lambda cls: client))
    api = SGLangApiClient(server_url="http://engine:30000", api_key=KEY)
    await api.get_server_info()
    with pytest.raises(httpx.HTTPStatusError):
        await api.update_weights_from_disk(model_path="/l")


async def test_router_client_carries_the_key(engine):
    router = SGLangRouterApiClient(router_url="http://router:8000", api_key=KEY)
    await router.add_worker(worker_url="http://engine:30000", worker_type="regular", use_legacy_api=False)
    await router.add_worker(worker_url="http://engine:30000", worker_type="regular", use_legacy_api=True)
    assert [auth for _, auth in engine.seen] == [f"Bearer {KEY}"] * 2


async def test_external_engine_probe_sends_the_key(engine, monkeypatch):
    # external_engines' launch-side imports pull in Megatron/TE (CUDA); the probe needs none of them
    import sys
    import types

    for name, attrs in {
        "miles.backends.sglang_utils.sglang_config": {"resolve_sglang_config": None},
        "miles.backends.sglang_utils.sglang_engine": {"build_server_url": lambda host, port: f"http://{host}:{port}"},
        "miles.ray.specs.inference": {"compute_engine_pool_id": lambda model_idx, group_index: "pool"},
    }.items():
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    # imported fresh against the stubs, and dropped again (or restored) when the test ends
    monkeypatch.setitem(sys.modules, "miles.ray.rollout.external_engines", types.ModuleType("placeholder"))
    del sys.modules["miles.ray.rollout.external_engines"]
    from miles.ray.rollout.external_engines import ExternalEngineProvider
    from miles.utils.rollout_external_args import parse_external_engine_addr

    provider = ExternalEngineProvider(
        addrs=[parse_external_engine_addr("engine:30000")],
        cell_meta={"num_gpus_per_engine": 1},
        api_key=KEY,
        poll_interval_seconds=1.0,
        down_after_failed_probes=1,
    )
    assert await provider._probe(provider._addrs[0])
    assert engine.seen == [("/health", f"Bearer {KEY}")]


def test_key_is_not_in_the_client_repr():
    assert KEY not in repr(SGLangApiClient(server_url="http://e:1", api_key=KEY))
    assert KEY not in repr(SGLangRouterApiClient(router_url="http://r:1", api_key=KEY))


# ------------------------------------------------------------------ key resolution


@pytest.fixture
def key_file(tmp_path):
    engine_auth.read_api_key_file.cache_clear()
    path = tmp_path / "engine.key"
    path.write_text(f"  {KEY}\n")
    path.chmod(0o600)
    yield str(path)
    engine_auth.read_api_key_file.cache_clear()


def test_key_from_the_flag_file_then_env_then_legacy(key_file, monkeypatch, tmp_path):
    monkeypatch.delenv(engine_auth.KEY_FILE_ENV, raising=False)
    assert engine_auth.resolve_engine_api_key(Namespace(engine_api_key_file=key_file, sglang_api_key="legacy")) == KEY
    assert engine_auth.resolve_engine_api_key(Namespace(engine_api_key_file=None, sglang_api_key="legacy")) == "legacy"
    assert engine_auth.resolve_engine_api_key(Namespace(engine_api_key_file=None, sglang_api_key=None)) is None
    monkeypatch.setenv(engine_auth.KEY_FILE_ENV, key_file)
    assert engine_auth.resolve_engine_api_key(Namespace(engine_api_key_file=None, sglang_api_key="legacy")) == KEY
    assert engine_auth.resolve_engine_api_key(None) == KEY


def test_empty_or_missing_key_file_is_an_error(tmp_path):
    engine_auth.read_api_key_file.cache_clear()
    empty = tmp_path / "empty.key"
    empty.write_text("\n")
    with pytest.raises(ValueError, match="empty"):
        engine_auth.read_api_key_file(str(empty))
    with pytest.raises(ValueError, match="not readable"):
        engine_auth.read_api_key_file(str(tmp_path / "missing.key"))


def test_keyed_router_takes_the_key_from_its_file_only():
    path, argv = keyed_router.split_key_file_argv(["--host", "h", "--api-key-file", "/k", "--port", "1"])
    assert (path, argv) == ("/k", ["--host", "h", "--port", "1"])
    with pytest.raises(SystemExit):
        keyed_router.split_key_file_argv(["--host", "h"])
    with pytest.raises(SystemExit):
        keyed_router.split_key_file_argv(["--api-key-file", "/k", "--api-key", "x"])


def test_router_launch_command_names_the_file_not_the_key(key_file):
    """specs_router: with a key file the router starts through keyed_router and the key is not on argv."""
    argv = keyed_router.router_launch_argv(["python3"], ["--host", "h", "--port", "1"], key_file)
    assert argv[:3] == ["python3", "-m", "miles.backends.sglang_utils.keyed_router"]
    assert argv[argv.index("--api-key-file") + 1] == key_file and KEY not in " ".join(argv)
    assert keyed_router.router_launch_argv(["python3"], ["--host", "h"], None) == [
        "python3", "-m", "sglang_router.launch_router", "--host", "h"
    ]


# ------------------------------------------------------------------ /generate


async def test_generate_posts_carry_the_key(key_file):
    from miles.tinker.runtime import MilesBackend, post_generate

    seen = []

    async def generate(request):
        seen.append(request.headers.get("Authorization"))
        if request.headers.get("Authorization") != f"Bearer {KEY}":
            return web.json_response({"error": "Unauthorized"}, status=401)
        return web.json_response({"text": "", "meta_info": {"weight_version": "3"}})

    app = web.Application()
    app.router.add_post("/generate", generate)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    args = Namespace(
        engine_api_key_file=key_file, sglang_api_key=None, actor_num_nodes=1, actor_num_gpus_per_node=1,
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1, context_parallel_size=1,
        expert_model_parallel_size=1, expert_tensor_parallel_size=1,
    )
    backend = MilesBackend.__new__(MilesBackend)
    backend.args, backend._generate_client = args, None
    try:
        result = await post_generate(backend._generate_session(), f"http://127.0.0.1:{port}/generate", {"x": 1})
        assert result["meta_info"]["weight_version"] == "3"
        assert seen == [f"Bearer {KEY}"]
    finally:
        await backend._generate_client.close()
        await runner.cleanup()
