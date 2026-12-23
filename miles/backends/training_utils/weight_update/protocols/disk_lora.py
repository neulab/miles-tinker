"""LoRA adapter sync over a shared filesystem (``--update-weight-transfer-mode disk-lora``).

The tinker LoRA gateway (``--tinker-train-mode lora``, multi-LoRA slots) publishes every sampler version as its own
adapter name (``<model_id>@<version>``, ``WeightUpdater.push_adapter``). The broadcast protocol streams those tensors
over an NCCL group the trainer opens with every engine, which only works for engines that can join the trainer's
group and that get paused for each push. Engines that someone else runs (``--rollout-external``: a pool lent to the
trainer) take the adapter from disk instead:

1. the sender rank (it holds the whole gathered adapter, PP = 1 under multi-LoRA) writes the step's adapter as a PEFT
   directory ``<--update-weight-disk-dir>/<lora_name>/`` (``adapter_model.safetensors`` with the HF-named tensors the
   broadcast path streams, ``adapter_config.json`` = the config the broadcast path registers, ``version.json``);
2. rank 0 has every engine load it with SGLang's ``/load_lora_adapter`` (``lora_name``, ``lora_path``) in parallel.
   A load is atomic per engine: the name is either fully registered or absent, and requests naming older versions keep
   running on them; no pause, no drain, no base-weight change;
3. only after every engine loaded it, rank 0 publishes ``<disk dir>/current.json`` ``{"name", "version", "path",
   ...}``: the newest adapter every engine holds, for whoever routes requests to the engines (MSL's forwarder names it
   per call and records its ``version``). ``version`` = the sampler version in the name + ``--weight-version-offset``
   (``auto`` continues from ``<disk dir>.version.json`` across trainer restarts), the same engine-facing numbering as
   disk-delta in full fine-tuning: the launch push is 1, the weights after k optimizer steps k + 1.

Retired versions (``actor.unload_adapter``) leave the engines and the disk (``retire_adapter``). An engine that comes
back as a new generation (restarted by its owner) gets the resident adapters re-loaded at the next connect.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import time
from argparse import Namespace
from collections.abc import Mapping, Sequence

import safetensors.torch
import torch
import torch.distributed as dist

from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient
from miles.backends.training_utils.parallel import ParallelState
from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement
from miles.backends.training_utils.weight_update.protocol import WeightTransferProtocol
from miles.backends.training_utils.weight_update.protocols.delta import (
    read_version_state,
    resolve_version_offset,
    write_version_state,
)
from miles.backends.training_utils.weight_update.utils import get_data_replica_rank_and_size
from miles.utils import async_utils
from miles.utils.distributed_utils import get_gloo_group

logger = logging.getLogger(__name__)

RECORD_NAME = "current.json"
ADAPTER_FILE = "adapter_model.safetensors"
CONFIG_FILE = "adapter_config.json"
VERSION_FILE = "version.json"
_VERSION_IN_NAME = re.compile(r"@(\d+)$")


def adapter_dir_name(lora_name: str) -> str:
    """A filesystem-safe directory name for an engine-side adapter name."""
    return re.sub(r"[^A-Za-z0-9_.@=-]", "_", lora_name)


def stream_version_of(lora_name: str) -> int | None:
    """The sampler version a tinker adapter name carries (``<model_id>@<version>``), else None."""
    m = _VERSION_IN_NAME.search(lora_name)
    return int(m.group(1)) if m else None


def already_loaded(result) -> bool:
    """SGLang refuses a second /load_lora_adapter of a registered name; for a re-load that is success."""
    msg = str((result or {}).get("error_message") or (result or {}).get("message") or "") if isinstance(
        result, Mapping
    ) else ""
    return "already loaded" in msg.lower() or "already exists" in msg.lower()


def load_on_engines(
    rollout_engines: Sequence[SGLangApiClient], adapters: Sequence[tuple[str, str]], *, tolerate_loaded: bool
) -> dict[str, list[str]]:
    """Load each ``(lora_name, path)`` on every engine, engines in parallel. Returns {engine url: [errors]} (empty
    when every load succeeded; an "already loaded" answer counts as success when ``tolerate_loaded``)."""
    errors: dict[str, list[str]] = {}
    for lora_name, path in adapters:
        results = async_utils.wait_futures(
            [async_utils.submit(_load_one(client, lora_name, path)) for client in rollout_engines]
        )
        for client, result in zip(rollout_engines, results, strict=True):
            ok = isinstance(result, Mapping) and result.get("success") is not False
            if not ok and not (tolerate_loaded and already_loaded(result)):
                errors.setdefault(client.server_url, []).append(f"{lora_name}: {result}")
    return errors


async def _load_one(client: SGLangApiClient, lora_name: str, path: str):
    try:
        return await client.load_lora_adapter(lora_name=lora_name, lora_path=path)
    except Exception as error:  # noqa: BLE001  reported per engine
        return {"success": False, "error_message": f"{type(error).__name__}: {error}"}


class UpdateLoraFromDisk(WeightTransferProtocol):
    supports_lora = True
    # Adapter loads are atomic per engine and never touch the base weights: no pause / begin / end frame.
    use_weight_update_session = False

    def __init__(self, args: Namespace) -> None:
        super().__init__(args)
        self.disk_dir = args.update_weight_disk_dir
        os.makedirs(self.disk_dir, exist_ok=True)
        self.record_file = os.path.join(self.disk_dir, RECORD_NAME)
        self._offset_spec = str(getattr(args, "weight_version_offset", "0") or "0")
        self._version_state_file = getattr(args, "weight_version_state_file", None) or (
            f"{os.path.normpath(self.disk_dir)}.version.json"
        )
        self.version_offset: int | None = None
        self._configs: dict[str, dict] = {}
        self._tensors: dict[str, dict[str, torch.Tensor]] = {}
        self._resident: dict[str, str] = {}  # lora_name -> adapter dir, loaded on the engines
        self._counter = 0  # versions for names without "@<version>"

    # -------- engine set --------

    def connect(
        self,
        rollout_engines: Sequence[SGLangApiClient],
        engine_gpu_counts: Sequence[int] | None,
        engine_gpu_offsets: Sequence[int] | None,
        parallel_state: ParallelState,
        placement: WeightUpdatePlacement,
        selector: str,
    ) -> None:
        self.rollout_engines = rollout_engines
        self.group_name = "miles-disk-lora"
        replica_rank, _ = get_data_replica_rank_and_size(parallel_state, placement)
        self.is_sender = replica_rank == 0
        if self.version_offset is None:
            self._resolve_version_offset()
        if dist.get_rank() == 0 and self._resident:
            # a new engine generation (restarted by its owner) holds no adapters: give it the resident ones
            errors = load_on_engines(rollout_engines, list(self._resident.items()), tolerate_loaded=True)
            if errors:
                logger.warning(f"[disk lora] re-loading resident adapters failed on {errors}")
        dist.barrier(group=get_gloo_group())

    def _resolve_version_offset(self) -> None:
        decided: list[int | None] = [None]
        if dist.get_rank() == 0:
            reported = None
            if self._offset_spec == "auto" and self.rollout_engines:
                reported = async_utils.wait_futures(
                    [async_utils.submit(client.get_weight_version()) for client in self.rollout_engines]
                )
            decided[0] = resolve_version_offset(
                self._offset_spec, state_version=read_version_state(self._version_state_file), engine_versions=reported
            )
            logger.info(
                "[disk lora] adapter versions continue from %d (--weight-version-offset %s; state file %s)",
                decided[0],
                self._offset_spec,
                self._version_state_file,
            )
        dist.broadcast_object_list(decided, src=0, group=get_gloo_group())
        self.version_offset = int(decided[0])

    def engine_version(self, stream_version: int) -> int:
        return stream_version + (self.version_offset or 0)

    # -------- a sync --------

    def begin_sync(self, weight_version: int, iter_buckets) -> bool:
        # The base never changes under LoRA and adapters only move through push_adapter: nothing to do here.
        return False

    def set_adapter_configs(self, configs: Mapping[str, dict]) -> None:
        """Per-adapter PEFT config of the adapters this sync streams (the updater's register config)."""
        self._configs = {name: dict(config) for name, config in configs.items()}
        self._tensors = {name: {} for name in configs}

    def send_bucket(self, bucket: list[tuple[str, torch.Tensor]]) -> None:
        for name, tensor in bucket:
            if ":" not in name:
                raise ValueError(f"disk-lora syncs adapters only; got base tensor {name!r}")
            lora_name, hf_key = name.split(":", 1)
            self._tensors.setdefault(lora_name, {})[hf_key] = tensor.detach().to("cpu", copy=True).contiguous()

    def finalize(self, weight_version: int) -> None:
        names = sorted(self._configs)
        partial = {name: os.path.join(self.disk_dir, f".{adapter_dir_name(name)}.partial") for name in names}
        rank = dist.get_rank()
        t_write = time.time()
        if self.is_sender:
            for name in names:
                tensors = self._tensors.get(name) or {}
                if not tensors:
                    continue
                os.makedirs(partial[name], exist_ok=True)
                fname = ADAPTER_FILE if rank == 0 else f"adapter_model-rank{rank:05d}.safetensors"
                tmp = os.path.join(partial[name], fname + ".tmp")
                safetensors.torch.save_file(tensors, tmp, metadata={"format": "pt"})
                os.replace(tmp, os.path.join(partial[name], fname))
        self._tensors = {}
        dist.barrier(group=get_gloo_group())
        self._write_s = time.time() - t_write
        if rank == 0:
            for name in names:
                self._publish(name, partial[name])
        dist.barrier(group=get_gloo_group())
        self._configs = {}

    def _publish(self, lora_name: str, partial_dir: str) -> None:
        t0 = time.time()
        if not os.path.isfile(os.path.join(partial_dir, ADAPTER_FILE)):
            raise RuntimeError(f"[disk lora] no adapter tensors were written for {lora_name!r}")
        stream_version = stream_version_of(lora_name)
        if stream_version is None:
            self._counter += 1
            stream_version = self._counter
        version = self.engine_version(stream_version)
        nbytes = sum(os.path.getsize(os.path.join(partial_dir, f)) for f in os.listdir(partial_dir))
        _write_json(os.path.join(partial_dir, CONFIG_FILE), self._configs[lora_name])
        _write_json(
            os.path.join(partial_dir, VERSION_FILE),
            {"name": lora_name, "version": version, "stream_version": stream_version, "time": time.time()},
        )
        final = os.path.join(self.disk_dir, adapter_dir_name(lora_name))
        shutil.rmtree(final, ignore_errors=True)
        os.replace(partial_dir, final)
        written = time.time()
        errors = load_on_engines(self.rollout_engines or [], [(lora_name, final)], tolerate_loaded=True)
        if errors:
            raise RuntimeError(f"LoRA weight sync failed: /load_lora_adapter {lora_name} on {errors}")
        self._resident[lora_name] = final
        engines = [client.server_url for client in (self.rollout_engines or [])]
        _write_json(
            self.record_file,
            {"name": lora_name, "version": version, "stream_version": stream_version, "path": final,
             "engines": engines, "time": time.time()},
        )
        write_version_state(self._version_state_file, version, stream_version)
        self.update_weight_metrics = {
            "perf/update_weights_wire_bytes": nbytes,
            "perf/update_weights_write_s": getattr(self, "_write_s", 0.0),
            "perf/update_weights_load_s": time.time() - written,
        }
        logger.info(
            "[disk lora v=%d] %s: %.1f MB written in %.1fs, loaded on %d engines in %.1fs",
            version, lora_name, nbytes / 1e6, getattr(self, "_write_s", 0.0), len(engines), time.time() - written,
        )

    def retire_adapter(self, lora_name: str) -> None:
        """After the engines unloaded ``lora_name`` (rank 0): drop its directory, unless current.json still names it."""
        path = self._resident.pop(lora_name, None) or os.path.join(self.disk_dir, adapter_dir_name(lora_name))
        try:
            current = json.loads(open(self.record_file).read()).get("name")
        except (OSError, ValueError):
            current = None
        if current != lora_name:
            shutil.rmtree(path, ignore_errors=True)


def _write_json(path: str, data: dict) -> None:
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
