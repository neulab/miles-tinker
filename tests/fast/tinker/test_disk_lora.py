"""disk-lora weight sync (``--update-weight-transfer-mode disk-lora``): versioned LoRA adapters pushed to engines the
trainer did not start (a lent MSL pool), through the filesystem and SGLang's /load_lora_adapter.

Fake engines implement SGLang 0.5.20's LoRA load API and auth rule: /load_lora_adapter, /unload_lora_adapter are
admin routes (the single pool key), a second load of a registered name answers 400 "already loaded", an engine
started without --enable-lora refuses every load, and /generate serves the adapter a request names (400 for an
unknown one). One process, a world-size-1 gloo group."""

import json
import os
import socket

import httpx
import pytest
import safetensors.torch
import torch
import torch.distributed as dist

from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient
from miles.backends.training_utils.weight_update.protocols import disk_lora
from miles.backends.training_utils.weight_update.protocols.disk_lora import UpdateLoraFromDisk
from miles.utils import async_utils
from miles.utils.http_utils import GeneralHttpClientProvider

KEY = "sk-test-pool-key"
ADMIN = {"/load_lora_adapter", "/unload_lora_adapter", "/update_weight_version"}
CONFIG = {"peft_type": "LORA", "r": 16, "lora_alpha": 32, "target_modules": ["q_proj", "v_proj"]}


class FakeEngine:
    def __init__(self, url: str, enable_lora: bool = True) -> None:
        self.url, self.enable_lora = url, enable_lora
        self.adapters: dict[str, str] = {}
        self.log: list[tuple[str, dict]] = []

    def handle(self, path: str, body: dict, auth: str | None) -> httpx.Response:
        self.log.append((path, body))
        if path not in ("/health", "/metrics") and auth != f"Bearer {KEY}":
            return httpx.Response(401, json={"error": "Unauthorized"})
        if path == "/model_info":
            return httpx.Response(200, json={"weight_version": "0"})
        if path == "/server_info":
            return httpx.Response(200, json={"enable_lora": self.enable_lora, "tp_size": 1})
        if path == "/load_lora_adapter":
            if not self.enable_lora:
                return httpx.Response(400, json={"success": False, "error_message": "LoRA is not enabled"})
            name, lpath = body["lora_name"], body["lora_path"]
            if name in self.adapters:
                return httpx.Response(
                    400, json={"success": False, "error_message": f"LoRA adapter {name} is already loaded"}
                )
            cfg = json.loads(open(os.path.join(lpath, "adapter_config.json")).read())
            tensors = safetensors.torch.load_file(os.path.join(lpath, "adapter_model.safetensors"))
            assert cfg["r"] == 16 and tensors, (cfg, tensors)
            self.adapters[name] = lpath
            return httpx.Response(200, json={"success": True, "error_message": ""})
        if path == "/unload_lora_adapter":
            if self.adapters.pop(body["lora_name"], None) is None:
                return httpx.Response(400, json={"success": False, "error_message": "not loaded"})
            return httpx.Response(200, json={"success": True})
        if path == "/generate":
            name = body.get("lora_path")
            if name is not None and name not in self.adapters:
                return httpx.Response(400, json={"error": f"Got LoRA adapter that has never been loaded: {name}"})
            return httpx.Response(200, json={"text": f"served by {name or 'base'}", "meta_info": {"weight_version": "0"}})
        return httpx.Response(200, json={"success": True})


class FakePool:
    def __init__(self, *engines: FakeEngine) -> None:
        self.engines = {e.url: e for e in engines}

    def handler(self, request: httpx.Request) -> httpx.Response:
        url = f"{request.url.scheme}://{request.url.host}:{request.url.port}"
        body = json.loads(request.content or b"{}") if request.method == "POST" else {}
        return self.engines[url].handle(request.url.path, body, request.headers.get("authorization"))


@pytest.fixture(scope="module", autouse=True)
def gloo_world():
    """A world-size-1 gloo group for the protocol's collectives; torn down after the module (other test modules
    expect no initialized process group)."""
    mine = not dist.is_initialized()
    if mine:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    yield
    if mine:
        dist.destroy_process_group()


@pytest.fixture
def pool(monkeypatch):
    engines = [FakeEngine("http://10.0.0.1:30000"), FakeEngine("http://10.0.0.1:30001")]
    fake = FakePool(*engines)
    client = httpx.AsyncClient(transport=httpx.MockTransport(fake.handler))
    monkeypatch.setattr(GeneralHttpClientProvider, "client", classmethod(lambda cls: client))
    monkeypatch.setattr(disk_lora, "get_gloo_group", lambda: None)
    monkeypatch.setattr(disk_lora, "get_data_replica_rank_and_size", lambda ps, placement: (0, 1))
    return fake


def _args(tmp_path, offset="auto"):
    from argparse import Namespace

    return Namespace(
        update_weight_disk_dir=str(tmp_path / "adapters"), weight_version_offset=offset, weight_version_state_file=None
    )


def _clients(pool, key=KEY):
    return [SGLangApiClient(server_url=url, api_key=key) for url in pool.engines]


def _push(proto: UpdateLoraFromDisk, name: str, scale: float = 1.0) -> None:
    """What WeightUpdater._sync does for push_adapter on a sessionless protocol."""
    proto.set_adapter_configs({name: CONFIG})
    proto.send_bucket(
        [
            (f"{name}:base_model.model.layers.0.self_attn.q_proj.lora_A.weight", torch.full((16, 8), scale)),
            (f"{name}:base_model.model.layers.0.self_attn.q_proj.lora_B.weight", torch.zeros(8, 16)),
        ]
    )
    proto.after_base_weights()
    proto.finalize(0)


def _connect(proto, clients):
    proto.connect(clients, None, None, parallel_state=None, placement=None, selector="all")


def _generate(engine_url: str, lora: str | None) -> httpx.Response:
    async def go():
        return await GeneralHttpClientProvider.client().post(
            f"{engine_url}/generate", json={"text": "x", "lora_path": lora}, headers={"authorization": f"Bearer {KEY}"}
        )

    return async_utils.run(go())


def _record(tmp_path) -> dict:
    return json.loads((tmp_path / "adapters" / "current.json").read_text())


def test_push_two_versions_bumps_the_record_after_every_engine_loaded(tmp_path, pool):
    proto = UpdateLoraFromDisk(_args(tmp_path))
    _connect(proto, _clients(pool))
    assert proto.version_offset == 0  # fresh: no state file, engines report the pool base "0"
    assert not (tmp_path / "adapters" / "current.json").exists()

    _push(proto, "m1@1")
    rec = _record(tmp_path)
    assert (rec["name"], rec["version"], rec["stream_version"]) == ("m1@1", 1, 1)
    assert sorted(rec["engines"]) == sorted(pool.engines)
    d = tmp_path / "adapters" / "m1@1"
    assert {"adapter_model.safetensors", "adapter_config.json", "version.json"} <= set(os.listdir(d))
    assert json.loads((d / "adapter_config.json").read_text()) == CONFIG
    assert not [p for p in os.listdir(tmp_path / "adapters") if p.endswith(".partial")]
    for e in pool.engines.values():
        assert e.adapters == {"m1@1": str(d)}

    _push(proto, "m1@2", scale=2.0)
    assert (_record(tmp_path)["name"], _record(tmp_path)["version"]) == ("m1@2", 2)
    for url, e in pool.engines.items():
        assert set(e.adapters) == {"m1@1", "m1@2"}  # the old version keeps serving in-flight calls
        assert _generate(url, "m1@2").json()["text"] == "served by m1@2"
        assert _generate(url, "m1@1").json()["text"] == "served by m1@1"
    tensors = safetensors.torch.load_file(str(tmp_path / "adapters" / "m1@2" / "adapter_model.safetensors"))
    assert float(tensors["base_model.model.layers.0.self_attn.q_proj.lora_A.weight"][0, 0]) == 2.0
    assert json.loads((tmp_path / "adapters.version.json").read_text())["engine_version"] == 2


def test_a_failed_load_keeps_the_previous_record(tmp_path, pool):
    proto = UpdateLoraFromDisk(_args(tmp_path))
    _connect(proto, _clients(pool))
    _push(proto, "m1@1")
    broken = next(iter(pool.engines.values()))
    broken.enable_lora = False  # e.g. an engine restarted with the wrong flags
    broken.adapters.clear()
    with pytest.raises(RuntimeError, match="load_lora_adapter m1@2"):
        _push(proto, "m1@2")
    assert _record(tmp_path)["name"] == "m1@1"  # the forwarder keeps naming the version every engine holds


def test_an_engine_without_enable_lora_is_refused(tmp_path, monkeypatch):
    fake = FakePool(FakeEngine("http://10.0.0.2:30000", enable_lora=False))
    client = httpx.AsyncClient(transport=httpx.MockTransport(fake.handler))
    monkeypatch.setattr(GeneralHttpClientProvider, "client", classmethod(lambda cls: client))
    monkeypatch.setattr(disk_lora, "get_gloo_group", lambda: None)
    monkeypatch.setattr(disk_lora, "get_data_replica_rank_and_size", lambda ps, placement: (0, 1))
    proto = UpdateLoraFromDisk(_args(tmp_path))
    _connect(proto, _clients(fake))
    with pytest.raises(RuntimeError, match="LoRA is not enabled"):
        _push(proto, "m1@1")
    assert not (tmp_path / "adapters" / "current.json").exists()


def test_without_the_key_every_load_is_refused(tmp_path, pool):
    proto = UpdateLoraFromDisk(_args(tmp_path, offset="0"))
    _connect(proto, _clients(pool, key=None))
    with pytest.raises(RuntimeError, match="401"):
        _push(proto, "m1@1")
    assert all(not e.adapters for e in pool.engines.values())


def test_restart_continues_the_versions(tmp_path, pool):
    proto = UpdateLoraFromDisk(_args(tmp_path))
    _connect(proto, _clients(pool))
    for v in (1, 2, 3):
        _push(proto, f"m1@{v}")
    # a new backend: a new model id, its sampler versions restart at 1
    proto2 = UpdateLoraFromDisk(_args(tmp_path))
    _connect(proto2, _clients(pool))
    assert proto2.version_offset == 3
    _push(proto2, "m2@1")
    assert (_record(tmp_path)["name"], _record(tmp_path)["version"]) == ("m2@1", 4)


def test_retire_unloads_and_drops_the_directory_but_never_the_current_one(tmp_path, pool):
    proto = UpdateLoraFromDisk(_args(tmp_path))
    clients = _clients(pool)
    _connect(proto, clients)
    _push(proto, "m1@1")
    _push(proto, "m1@2")
    # actor.unload_adapter: engines unload, then the protocol retires the directory
    async_utils.wait_futures([async_utils.submit(c.unload_lora_adapter("m1@1")) for c in clients])
    proto.retire_adapter("m1@1")
    assert not (tmp_path / "adapters" / "m1@1").exists()
    assert all(set(e.adapters) == {"m1@2"} for e in pool.engines.values())
    proto.retire_adapter("m1@2")  # still named by current.json: kept on disk
    assert (tmp_path / "adapters" / "m1@2").is_dir()


def test_a_restarted_engine_gets_the_resident_adapters_at_reconnect(tmp_path, pool):
    proto = UpdateLoraFromDisk(_args(tmp_path))
    _connect(proto, _clients(pool))
    _push(proto, "m1@1")
    _push(proto, "m1@2")
    url = next(iter(pool.engines))
    pool.engines[url] = FakeEngine(url)  # restarted by its node agent: the base only
    assert _generate(url, "m1@2").status_code == 400
    _connect(proto, _clients(pool))  # a new engine generation -> the actor reconnects before its next command
    assert set(pool.engines[url].adapters) == {"m1@1", "m1@2"}
    assert _generate(url, "m1@2").json()["text"] == "served by m1@2"
    # the engine that kept its adapters answered "already loaded": not an error
    assert all(set(e.adapters) == {"m1@1", "m1@2"} for e in pool.engines.values())


def test_base_tensors_are_refused(tmp_path, pool):
    proto = UpdateLoraFromDisk(_args(tmp_path))
    _connect(proto, _clients(pool))
    proto.set_adapter_configs({"m1@1": CONFIG})
    with pytest.raises(ValueError, match="adapters only"):
        proto.send_bucket([("model.layers.0.mlp.weight", torch.zeros(2))])
    assert proto.begin_sync(1, None) is False


def test_external_mode_accepts_disk_lora():
    from argparse import Namespace

    from miles.utils.rollout_external_args import validate_rollout_external_args

    args = Namespace(
        rollout_external=True,
        rollout_external_engine_addrs=["10.0.0.1:30000"],
        colocate=False,
        eval_num_gpus=0,
        update_weight_transfer_mode="disk-lora",
        rollout_num_gpus=None,
        rollout_num_gpus_per_engine=1,
    )
    validate_rollout_external_args(args)
    assert args.rollout_num_gpus == 1


def test_updater_hands_the_slot_config_to_a_sessionless_protocol():
    from miles.backends.training_utils.weight_update.updater import WeightUpdater
    from miles.utils.multi_lora import AdapterSpec

    updater = WeightUpdater.__new__(WeightUpdater)
    updater._lora_sync_config = dict(CONFIG, r=32)
    cfg = updater._adapter_config(AdapterSpec(slot=0, rank=16, alpha=32.0))
    assert (cfg["r"], cfg["lora_alpha"], cfg["target_modules"]) == (16, 32.0, CONFIG["target_modules"])
