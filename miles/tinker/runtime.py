"""Translate gateway datums to trainer batches and sampling requests to SGLang."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import inspect
import json
import logging
import os
import secrets
import time
from pathlib import Path
from typing import TextIO

import httpx
import numpy as np
import pybase64

from miles.backends.training_utils.checkpoint.adapter.commit import TENANT_FILENAME
from miles.backends.training_utils.checkpoint.adapter.commit import OwnershipError as AdapterOwnershipError
from miles.backends.training_utils.checkpoint.adapter.commit import (
    UncommittedAdapterDir,
    commit_adapter_dir,
    delete_adapter_dir,
    delete_retired_adapter_dirs,
    delete_unreferenced_adapter_dirs,
    format_sglang_lora_name,
    lock_checkpoint_root,
    resolve_adapter_dir,
    write_adapter_dir,
)
from miles.backends.training_utils.checkpoint.adapter.parametrization import (
    PARAMETRIZATION_FILENAME,
    read_parametrization,
)
from miles.ray.rollout.train_data_conversion import ROLLOUT_DATA_VALUE_SPEC
from miles.tinker.core.types import OwnershipError, UserInputError
from miles.tinker.core.utils import FULL_CHECKPOINT_META_FILENAME, PRE_COMMIT_META_FILENAME
from miles.tinker.memory import process_memory_metrics
from miles.tinker.routing_cache import UNCOVERED, RoutingCache, RoutingCaptureError, RoutingEntry
from miles.tinker.topk_cache import TopkCache, TopkCaptureError, decode_output_top_logprobs
from miles.utils import object_store
from miles.utils.http_utils import post
from miles.utils.lora.hf_lora_targets import GDN_IN_PROJ_COMPONENTS_BY_MODULE, HfLoraTargets
from miles.utils.lora.utils import matches_lora_target
from tinker.types.topk_logprobs import MASK_LOGPROB

logger = logging.getLogger(__name__)

# internal datum key -> trainer batch key
DATUM_TO_BATCH_KEYS = {
    "returns": "returns",
    "values": "values",
    "weights": "loss_weights",
    "advantages": "advantages",
    "sampling_logprobs": "rollout_log_probs",
}

ROUTING_POLICY_NATURAL = "natural"
ROUTING_POLICY_STRICT = "strict"
PREFIX_HIT_LOG_LIMIT = 8
ROUTING_WINDOW_KEYS = ("routing_covered_datums", "routing_uncovered_datums", "routing_uncovered_rows")


def _pad_to_dp_multiple(slot_datums: list, dp_size: int, *, compact: bool = False) -> list:
    """Equalize DP shares with zero-mask datums; their outputs are dropped after the loss pass."""
    remainder = len(slot_datums) % dp_size
    if remainder == 0:
        return slot_datums
    slot, datum = slot_datums[-1]
    if compact:
        # A packed sequence needs one input and one target. Masking a full-length
        # copy suppresses its gradient but still runs the transformer over it.
        filler = {"tokens": [0, 0], "target_tokens": [0], "target_len": 1, "padding": True}
        for key in DATUM_TO_BATCH_KEYS:
            if key in datum:
                filler[key] = [0.0]
    else:
        filler = dict(datum) | {"padding": True}
    return slot_datums + [(slot, filler)] * (dp_size - remainder)


def _build_train_data(
    slot_datums: list,
    *,
    with_adapter_slots: bool = True,
    routing=None,
    topk=None,
) -> dict:
    """Miles response_lengths select label positions here, including prompt targets.

    Full fine-tuning has no adapters: its batches carry no ``adapter_slots``."""
    datums = [datum for _, datum in slot_datums]
    train_data = {
        "tokens": [datum["tokens"] for datum in datums],
        "target_tokens": [datum["target_tokens"] for datum in datums],
        "loss_masks": [[0 if datum.get("padding") else 1] * datum["target_len"] for datum in datums],
        "response_lengths": [datum["target_len"] for datum in datums],
        "total_lengths": [len(datum["tokens"]) for datum in datums],
        "sample_indices": list(range(len(datums))),
        "dynamic_global_batch_size": len(datums),
    }
    if with_adapter_slots:
        train_data["adapter_slots"] = [slot for slot, _ in slot_datums]
    else:
        # Full mode schedules each datum as a separate rollout in the same step.
        train_data["rollout_ids"] = list(range(len(datums)))
    for datum_key, batch_key in DATUM_TO_BATCH_KEYS.items():
        if datum_key in datums[0]:
            train_data[batch_key] = [datum[datum_key] for datum in datums]
    if routing is not None:
        train_data["rollout_routed_experts"] = [routing(datum) for datum in datums]
    if topk is not None:
        ids_list, logps_list = [], []
        for datum in datums:
            ids, logps = topk(datum)
            ids_list.append(ids)
            logps_list.append(logps)
        train_data["rollout_topk_token_ids"] = ids_list
        train_data["rollout_topk_log_probs"] = logps_list
    return train_data


def commit_adapter(root: str, name: str, written: UncommittedAdapterDir, overwrite: bool) -> None:
    """The gateway is the committer of every adapter dir under its checkpoint root."""
    commit_adapter_dir(Path(root), name, written, overwrite=overwrite)


def delete_retired_adapters(root: str) -> None:
    delete_retired_adapter_dirs(Path(root))


def take_checkpoint_root(checkpoint_root: str) -> TextIO:
    """Lock the root for this gateway, then recover every adapter root under it (``<model_id>/<kind>``)."""
    lock = lock_checkpoint_root(Path(checkpoint_root))
    for adapter_root in Path(checkpoint_root).glob("*/*"):
        if adapter_root.is_dir():
            delete_unreferenced_adapter_dirs(adapter_root)
    return lock


def _is_pre_commit_dir(root: str, name: str) -> bool:
    checkpoint_dir = Path(root) / name
    # by content, not by link: an overwrite interrupted after adopting a pre-commit dir leaves <name> linked to it
    return (
        (checkpoint_dir / PRE_COMMIT_META_FILENAME).is_file()
        and not (checkpoint_dir / PARAMETRIZATION_FILENAME).is_file()
        and not (checkpoint_dir / FULL_CHECKPOINT_META_FILENAME).is_file()
    )


def resolve_adapter(root: str, name: str, tenant: str, model_id: str) -> dict | None:
    """A committed adapter's physical dir, sglang name and parametrization; None for a dir written before commits."""
    if _is_pre_commit_dir(root, name):
        return None
    try:
        committed = resolve_adapter_dir(Path(root), name, tenant=tenant)
        if committed is None:
            return None
        full_meta_file = committed.path / FULL_CHECKPOINT_META_FILENAME
        if full_meta_file.is_file():
            parametrization = json.loads(full_meta_file.read_text())
        else:
            parametrization = asdict(read_parametrization(committed.path))
    except AdapterOwnershipError as error:
        raise OwnershipError(f"adapter {name!r} does not belong to this tenant") from error
    # ValueError covers undecodable and unparseable files; KeyError and TypeError a parsed file of the wrong schema
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise UserInputError(f"cannot read adapter {name!r}: {error}") from error
    return {
        "path": str(committed.path),
        "lora_name": format_sglang_lora_name(model_id, name, committed.commit_id),
        "parametrization": parametrization,
    }


def resolve_checkpoint_files(root: str, name: str, tenant: str | None) -> dict | None:
    """A committed checkpoint's physical dir, commit id and the files a client may download (not the
    gateway-private tenant.json); None when it does not exist or was written before commits. ``tenant`` None skips
    the ownership check."""
    if _is_pre_commit_dir(root, name):
        return None
    try:
        committed = resolve_adapter_dir(Path(root), name, tenant=tenant)
    except AdapterOwnershipError as error:
        raise OwnershipError(f"checkpoint {name!r} does not belong to this tenant") from error
    if committed is None:
        return None
    files = sorted(p.name for p in committed.path.iterdir() if p.is_file() and p.name != TENANT_FILENAME)
    return {"path": str(committed.path), "commit_id": committed.commit_id, "files": files}


def delete_adapter(root: str, name: str, tenant: str | None) -> None:
    try:
        delete_adapter_dir(Path(root), name, tenant=tenant)
    except AdapterOwnershipError as error:
        raise OwnershipError(f"checkpoint {name!r} does not belong to this tenant") from error


# a fused HF module's adapter is recorded under its components' leaves
_FUSED_LEAF_BY_COMPONENT = {
    component: leaf for leaf, components in GDN_IN_PROJ_COMPONENTS_BY_MODULE.items() for component in components
} | {"gate_proj": "gate_up_proj", "up_proj": "gate_up_proj"}


def classify_lora_groups(target_modules, layout: HfLoraTargets) -> dict[str, bool]:
    """The train_* flags of an adapter from the HF targets it records."""
    groups = {
        "train_attn": layout.attention + layout.whole_fused_attention,
        "train_mlp": layout.mlp,
        "train_unembed": layout.unembed,
    }
    # a checkpoint records routed experts stacked (experts.down_proj) where the layout names them per expert
    groups = {
        flag: (*globs, *(g.replace(".experts.*.", ".experts.") for g in globs)) for flag, globs in groups.items()
    }
    flags = dict.fromkeys(groups, False)
    for module in target_modules:
        parent, _, leaf = module.rpartition(".")
        names = (
            (module, f"{parent}.{_FUSED_LEAF_BY_COMPONENT[leaf]}") if leaf in _FUSED_LEAF_BY_COMPONENT else (module,)
        )
        hits = [flag for flag, globs in groups.items() if any(matches_lora_target(n, g) for n in names for g in globs)]
        if not hits:
            # a checkpoint another gateway wrote may come from another model
            raise UserInputError(f"adapter target {module!r} is in no LoRA group of this model")
        flags.update(dict.fromkeys(hits, True))
    return flags


class MilesBackend:
    def __init__(
        self,
        trainer,
        router_url: str,
        lora_layout: HfLoraTargets | None = None,
        dp_size: int = 1,
        context_len: int | None = None,
        max_concurrent_samples: int = 512,
        perf_log_path: str | None = None,
        train_mode: str = "lora",
        inference_controller=None,
        routing_cache: RoutingCache | None = None,
        routing_policy: str = ROUTING_POLICY_NATURAL,
        full_routing_capture: bool = False,
        topk_cache: TopkCache | None = None,
        deterministic_inference: bool = False,
        compact_dp_padding: bool = False,
        model_role: str = "policy",
    ) -> None:
        self.trainer = trainer
        self.model_role = model_role
        self.train_mode = train_mode
        # full fine-tuning publishes sampler weights by pushing the base weights to the engines
        self.inference_controller = inference_controller
        self.router_url = router_url
        self.lora_layout = lora_layout
        self.dp_size = dp_size
        self.compact_dp_padding = compact_dp_padding
        self.context_len = context_len  # engine context; generations are clamped to fit it
        # bounds in-flight /generate posts across every sampling request
        self._generate_slots = asyncio.Semaphore(max_concurrent_samples)
        # one JSON line per stepped slot and optim window: the trainer's MFU and throughput
        self.perf_log_path = Path(perf_log_path) if perf_log_path else None
        self._window_counts: dict[int, dict[str, int | float]] = {}  # slot -> exact counts since its last step
        # Gateway-side caches: handle-less R3 routing and SGLang top-K logprobs for score_centering
        self.routing = routing_cache
        self.routing_policy = routing_policy
        self.full_routing_capture = full_routing_capture
        self.topk_cache = topk_cache
        self.deterministic_inference = deterministic_inference
        self.uses_tenant_caches = self.routing is not None or self.topk_cache is not None
        self._prefix_hit_logs_left = PREFIX_HIT_LOG_LIMIT
        self._cache_executor = (
            ThreadPoolExecutor(max_workers=4, thread_name_prefix="tinker-cache") if self.uses_tenant_caches else None
        )

    def lora_groups(self, target_modules) -> dict[str, bool]:
        assert self.lora_layout is not None, "lora_layout is required for LoRA adapter group classification"
        return classify_lora_groups(target_modules, self.lora_layout)

    async def trainer_dead(self) -> bool:
        return await self.trainer.has_errored_cell()

    async def health_problem(self) -> str | None:
        if self.trainer is not None and hasattr(self.trainer, "has_alive_cell"):
            alive = self.trainer.has_alive_cell()
            if inspect.isawaitable(alive):
                alive = await alive
            if not alive:
                return "the trainer is dead: a failed command took down every trainer cell; restart the gateway"
        return None

    def sweep(self) -> None:
        """Periodic housekeeping: evict expired entries from the R3 and top-K caches."""
        if self.routing is not None:
            stats = self.routing.sweep()
            memory = process_memory_metrics()
            snapshot = {**memory, "cache_entries": stats["entries"], "cache_bytes": stats["bytes"]}
            logger.info("tinker R3 memory: %s", json.dumps(snapshot))
            map_limit = memory.get("gateway_memory_map_limit", 0)
            if map_limit and memory.get("gateway_memory_maps", 0) >= 0.8 * map_limit:
                logger.warning("tinker R3 memory maps above 80%% of vm.max_map_count: %s", memory)
        if self.topk_cache is not None:
            self.topk_cache.sweep()

    async def load_slot(self, slot: int, rank: int, alpha: float, source: dict | None = None) -> dict | None:
        self._window_counts.pop(slot, None)  # a (re)loaded slot starts a fresh optim window
        return _slot_failure(await self.trainer.load_slot(slot, rank, alpha, source=source))

    async def unload_slot(self, slot: int) -> dict | None:
        self._window_counts.pop(slot, None)
        return _slot_failure(await self.trainer.unload_slot(slot))

    async def forward_backward(
        self, batch_id: int, slot_datums: list, loss_fn: str, loss_fn_config: dict
    ) -> list[dict] | dict:
        return await self._execute_batch("forward_backward", batch_id, slot_datums, loss_fn, loss_fn_config)

    async def forward_only(
        self, batch_id: int, slot_datums: list, loss_fn: str, loss_fn_config: dict
    ) -> list[dict] | dict:
        return await self._execute_batch("forward_only", batch_id, slot_datums, loss_fn, loss_fn_config)

    async def _execute_batch(
        self, method: str, batch_id: int, slot_datums: list, loss_fn: str, loss_fn_config: dict
    ) -> list[dict] | dict:
        train_data, routing_note = await self._prepare_train_data(slot_datums, loss_fn)
        train_data["loss_fn"] = loss_fn
        train_data["loss_fn_config"] = loss_fn_config
        if method == "forward_backward":
            self._note_window(slot_datums, routing_note)
        worker_results = await self._call_trainer(method, batch_id, train_data)
        by_index: dict[int, dict] = {}
        critic = self.model_role == "critic"
        for worker_result in worker_results:
            if "error" in worker_result:
                return worker_result
            for datum_output in worker_result["per_datum"]:
                index = int(datum_output["sample_index"])
                if index not in by_index:
                    entry = {
                        "loss": float(datum_output["loss"]),
                        **(
                            {"values": np.asarray(datum_output["values"], dtype=np.float32)}
                            if critic
                            else {"logprobs": datum_output["logprobs"].tolist()}
                        ),
                    }
                    if datum_output.get("metrics"):
                        entry["metrics"] = {k: float(v) for k, v in datum_output["metrics"].items()}
                    by_index[index] = entry
        return [by_index[index] for index in range(len(slot_datums))]

    async def _prepare_train_data(self, slot_datums: list, loss_fn: str) -> tuple[dict, dict | None]:
        need_routing = self.routing is not None
        need_topk = self.topk_cache is not None and loss_fn == "score_centering"
        if not need_routing and not need_topk:
            return (
                _build_train_data(
                    _pad_to_dp_multiple(slot_datums, self.dp_size, compact=self.compact_dp_padding),
                    with_adapter_slots=self.train_mode != "full",
                ),
                None,
            )
        loop = asyncio.get_running_loop()
        started = time.perf_counter()
        train_data, covered = await loop.run_in_executor(
            self._cache_executor, self._materialize_batch, slot_datums, need_routing, need_topk
        )
        routing_note = {"covered": covered, "materialize_s": time.perf_counter() - started} if need_routing else None
        return train_data, routing_note

    def _materialize_batch(
        self, slot_datums: list, need_routing: bool, need_topk: bool
    ) -> tuple[dict, list[bool]]:
        padded = _pad_to_dp_multiple(slot_datums, self.dp_size, compact=self.compact_dp_padding)
        covered: list[bool] = []
        routing_fn = None
        if need_routing:
            routing = self.routing
            assert routing is not None
            shape = (routing.num_layers, routing.topk)

            def routing_fn(datum: dict) -> np.ndarray:
                num_rows = len(datum["tokens"]) - 1
                if datum.get("padding"):
                    return np.full((num_rows, *shape), -1, dtype=np.int32)
                rows = routing.materialize(datum.get("tenant", ""), None, datum["tokens"])
                covered.append(rows is not None)
                if rows is None:
                    return np.full((num_rows, *shape), UNCOVERED, dtype=np.int32)
                return rows

        topk_fn = None
        if need_topk:
            topk_cache = self.topk_cache
            assert topk_cache is not None
            k = topk_cache.topk

            def topk_fn(datum: dict) -> tuple[np.ndarray, np.ndarray]:
                target_len = datum["target_len"]
                if datum.get("padding"):
                    return np.full((target_len, k), -1, dtype=np.int32), np.full((target_len, k), -np.inf, dtype=np.float32)
                materialized = topk_cache.materialize(datum.get("tenant", ""), datum["tokens"], target_len=target_len)
                supervised = np.asarray(datum["advantages"]) != 0
                if materialized is None:
                    if supervised.any():
                        raise UserInputError("Score centering: missing sampler candidates for a supervised datum")
                    return np.full((target_len, k), -1, dtype=np.int32), np.full((target_len, k), -np.inf, dtype=np.float32)
                ids, logps = materialized
                missing = supervised & ((ids < 0).any(axis=1) | ~np.isfinite(logps).all(axis=1))
                if missing.any():
                    raise UserInputError(
                        f"Score centering: {missing.sum()} of {supervised.sum()} supervised tokens lack full top-{k} "
                        f"coverage (first missing target {missing.argmax()})"
                    )
                return materialized

        train_data = _build_train_data(
            padded,
            with_adapter_slots=self.train_mode != "full",
            routing=routing_fn,
            topk=topk_fn,
        )
        if need_topk:
            logger.info(
                "tinker score centering: %d datums, %d supervised tokens covered at K=%d, cache=%s",
                len(slot_datums),
                sum(np.count_nonzero(datum["advantages"]) for _, datum in slot_datums),
                k,
                topk_cache.stats(),
            )
        if need_routing and self.routing_policy == ROUTING_POLICY_STRICT:
            uncovered = [i for i, ok in enumerate(covered) if not ok]
            if uncovered:
                raise UserInputError(
                    "; ".join(f"datum {i}: R3 is enabled but no routing is cached for it" for i in uncovered)
                )
        return train_data, covered

    async def _call_trainer(self, method: str, batch_id: int, train_data: dict) -> list:
        store = object_store.get_instance()
        if self._cache_executor is not None:
            data_ref = await asyncio.get_running_loop().run_in_executor(
                self._cache_executor, lambda: store.put(value=train_data, value_spec=ROLLOUT_DATA_VALUE_SPEC)
            )
        else:
            data_ref = store.put(value=train_data, value_spec=ROLLOUT_DATA_VALUE_SPEC)
        try:
            return await getattr(self.trainer, method)(
                batch_id=batch_id, data_ref=data_ref
            )  # config-access-exempt: attribute selected at runtime from method
        finally:
            store.remove(data_ref)

    async def optim_step(self, adam_params_by_slot: dict[int, dict]) -> dict[int, dict]:
        worker_results = await self.trainer.optim_step(adam_params_by_slot=adam_params_by_slot)
        metrics_by_slot = {}
        extra_cache_metrics = self._cache_metrics()
        for slot, metrics in worker_results[0].items():
            # the trainer counts padded rows; the gateway knows each slot's exact window
            counts = self._window_counts.pop(slot, _empty_window(self.routing is not None))
            # Only full training has a single slot, so its padded and unpadded
            # window totals can be compared without attributing work across slots.
            if self.train_mode == "full" and "num_datums" in metrics and "num_tokens" in metrics:
                counts["num_dp_padding_datums"] = metrics["num_datums"] - counts["num_datums"]
                counts["num_dp_padding_tokens"] = metrics["num_tokens"] - counts["num_tokens"]
            metrics_by_slot[slot] = (
                metrics if "error" in metrics else {**extra_cache_metrics, **metrics, **counts}
            )
            if "error" not in metrics:
                self._log_perf(slot, metrics_by_slot[slot])
        return metrics_by_slot

    def _cache_metrics(self) -> dict:
        out: dict = {}
        if self.routing is not None:
            stats = self.routing.stats()
            out.update(process_memory_metrics())
            out.update(
                {
                    "routing_capture_rejected": stats["capture_rejected"],
                    "routing_cache_entries": stats["entries"],
                    "routing_cache_bytes": stats["bytes"],
                    "routing_cache_pinned": stats["pinned"],
                    "routing_cache_evictions": stats["evictions"],
                    "routing_prefix_hits": stats["prefix_hits"],
                    "routing_full_capture": int(self.full_routing_capture),
                    "routing_full_captures": stats["full_captures"],
                    "routing_full_capture_rows": stats["full_capture_rows"],
                    "routing_verified_prefix_rows": stats["verified_prefix_rows"],
                    "routing_full_prefix_mismatches": stats["full_prefix_mismatches"],
                    "routing_weight_version": stats["weight_version"],
                }
            )
        if self.topk_cache is not None:
            stats = self.topk_cache.stats()
            out.update(
                {
                    "topk_cache_entries": stats["entries"],
                    "topk_cache_bytes": stats["bytes"],
                    "topk_cache_hits": stats["hits"],
                    "topk_cache_prefix_fallback_hits": stats["prefix_fallback_hits"],
                    "topk_cache_misses": stats["misses"],
                    "topk_cache_evictions": stats["evictions"],
                    "topk_capture_rejected": stats["capture_rejected"],
                }
            )
        return out

    def _note_window(self, slot_datums: list, routing_note: dict | None = None) -> None:
        touched = set()
        for index, (slot, datum) in enumerate(slot_datums):
            counts = self._window_counts.setdefault(slot, _empty_window(self.routing is not None))
            counts["num_tokens"] += len(datum["tokens"])
            counts["num_datums"] += 1
            if slot not in touched:
                counts["num_units"] += 1
                touched.add(slot)
                if routing_note is not None:
                    counts["routing_materialize_s"] += routing_note["materialize_s"]
            if routing_note is not None:
                if routing_note["covered"][index]:
                    counts["routing_covered_datums"] += 1
                else:
                    counts["routing_uncovered_datums"] += 1
                    counts["routing_uncovered_rows"] += len(datum["tokens"]) - 1

    def _log_perf(self, slot: int, metrics: dict) -> None:
        record = {"time": time.time(), "slot": slot, **metrics}
        logger.info(f"tinker perf: {json.dumps(record)}")
        if self.perf_log_path is not None:
            self.perf_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.perf_log_path.open("a") as log:
                log.write(json.dumps(record) + "\n")

    async def save_slot(
        self, slot: int, root: str, name: str, tenant_digest: str, parametrization_fields: dict
    ) -> UncommittedAdapterDir:
        """The uncommitted state every rank agreed on; a failed save raises."""
        worker_results = await self.trainer.save_slot(
            slot=slot,
            root=root,
            name=name,
            tenant_digest=tenant_digest,
            parametrization_fields=parametrization_fields,
        )
        return worker_results[0]

    async def export_slot(
        self, slot: int, root: str, name: str, tenant_digest: str, parametrization_fields: dict
    ) -> UncommittedAdapterDir:
        """The uncommitted export every rank agreed on; a worker failure raises out of the trainer call."""
        if self.train_mode == "full":
            await self._push_base_weights()
            # engines hold one copy of the base weights: the sampler path carries ownership + metadata only
            meta = {"train_mode": "full", **parametrization_fields}
            with write_adapter_dir(Path(root), name, tenant_digest=tenant_digest) as written:
                (written.path / FULL_CHECKPOINT_META_FILENAME).write_text(json.dumps(meta, indent=2))
            return written
        results = await self.trainer.export_slot(
            slot=slot,
            root=root,
            name=name,
            tenant_digest=tenant_digest,
            parametrization_fields=parametrization_fields,
        )
        return results[0]

    async def export_external(
        self,
        slot: int,
        root: str,
        name: str,
        tenant_digest: str,
        parametrization_fields: dict,
        age_encryption_recipients: list[str],
    ) -> UncommittedAdapterDir:
        worker_results = await self.trainer.export_external_slot(
            slot=slot,
            root=root,
            name=name,
            tenant_digest=tenant_digest,
            parametrization_fields=parametrization_fields,
            age_encryption_recipients=age_encryption_recipients,
        )
        return worker_results[0]

    commit_adapter = staticmethod(commit_adapter)
    delete_retired_adapters = staticmethod(delete_retired_adapters)
    resolve_adapter = staticmethod(resolve_adapter)
    resolve_checkpoint_files = staticmethod(resolve_checkpoint_files)
    delete_adapter = staticmethod(delete_adapter)

    async def _push_base_weights(self) -> None:
        info = await self.inference_controller.start_update_weights()
        try:
            output = await self.trainer.update_weights(info=info)
        except BaseException:
            await self.inference_controller.abort_update_weights()
            raise
        if self.routing is not None:
            new_version = self.routing.advance_weight_version()
            logger.info("tinker R3: advanced routing weight_version to %d after base weight push", new_version)
        await self.inference_controller.end_update_weights(
            snapshot_cell_id_to_hashes=info.snapshot_cell_id_to_hashes,
            failed_cell_ids=output.failed_cell_ids,
        )

    # -------- sampling --------

    async def sample(self, payload: dict, lora_name: str | None, lora_path: str | None = None) -> dict:
        request = self._generate_request(payload, lora_name, lora_path)
        capture = self._begin_routing_capture(payload, request)
        try:
            try:
                responses = await asyncio.gather(
                    *[self._post_generate(_with_sample_seed(request, index)) for index in range(payload["num_samples"])]
                )
            except httpx.HTTPStatusError as error:
                if 400 <= error.response.status_code < 500 and error.response.status_code not in (408, 429):
                    raise UserInputError(error.response.text) from error
                return {"error": f"{error}: {error.response.text}"}
            except httpx.HTTPError as error:
                return {"error": str(error)}

            sequences = [_to_sequence(response) for response in responses]
            for sequence in sequences:
                if "error" in sequence:
                    return sequence

            if capture is not None:
                capture_error = await self._record_routing_capture(capture, responses, sequences)
                if capture_error is not None:
                    return {"error": capture_error}
            if self.topk_cache is not None:
                topk_error = await self._record_topk_capture(
                    payload.get("tenant", ""), payload["prompt_tokens"], responses, sequences
                )
                if topk_error is not None:
                    return {"error": topk_error}
        finally:
            if capture is not None and self.routing is not None:
                capture.release(self.routing)

        result = {"sequences": sequences}
        if payload["prompt_logprobs"]:
            result["prompt_logprobs"] = _prompt_logprobs(responses[0])
        if payload["topk_prompt_logprobs"]:
            result["topk_prompt_logprobs"] = _topk_prompt_logprobs(responses[0], payload["topk_prompt_logprobs"])
        return result

    def _begin_routing_capture(self, payload: dict, request: dict) -> "_RoutingCapture | None":
        if self.routing is None:
            return None
        tenant = payload.get("tenant", "")
        prompt_tokens = payload["prompt_tokens"]
        request["return_routed_experts"] = True
        weight_version = self.routing.weight_version
        capture = _RoutingCapture(tenant=tenant, prompt_tokens=prompt_tokens, weight_version=weight_version)
        if self.full_routing_capture:
            return capture
        found = self.routing.find_prefix_parent(tenant, prompt_tokens, weight_version=weight_version)
        if found is not None:
            capture.parent, capture.start_len = found
            capture.pins = 1
            for _ in range(payload["num_samples"] - 1):
                self.routing.pin(capture.parent)
                capture.pins += 1
            request["routed_experts_start_len"] = capture.start_len
            if self._prefix_hit_logs_left > 0:
                self._prefix_hit_logs_left -= 1
                logger.info(
                    f"tinker R3: prefix parent hit routing_id={capture.parent.routing_id} "
                    f"routed_experts_start_len={capture.start_len} prompt_len={len(prompt_tokens)} "
                    f"weight_version={weight_version}"
                )
        return capture

    async def _record_routing_capture(
        self, capture: "_RoutingCapture", responses: list[dict], sequences: list[dict]
    ) -> str | None:
        loop = asyncio.get_running_loop()
        routing = self.routing
        assert routing is not None
        try:
            decoded_rows = await asyncio.gather(
                *[
                    loop.run_in_executor(
                        self._cache_executor,
                        _decode_routed_experts,
                        response,
                        len(capture.prompt_tokens),
                        capture.start_len,
                        routing.num_layers,
                        routing.topk,
                        routing.num_experts,
                    )
                    for response in responses
                ]
            )
        except RoutingCaptureError as error:
            routing.note_capture_rejected()
            return f"routing capture rejected: {error}"

        for sequence, delta_rows in zip(sequences, decoded_rows, strict=True):
            try:
                if self.full_routing_capture:
                    await loop.run_in_executor(
                        self._cache_executor,
                        routing.record_full,
                        capture.tenant,
                        capture.prompt_tokens,
                        sequence["tokens"],
                        delta_rows,
                        capture.weight_version,
                    )
                else:
                    routing.record(
                        capture.tenant,
                        capture.prompt_tokens,
                        sequence["tokens"],
                        delta_rows,
                        capture.parent,
                        capture.start_len,
                        weight_version=capture.weight_version,
                    )
            except RoutingCaptureError as error:
                return f"routing capture rejected: {error}"
            if capture.parent is not None:
                capture.pins -= 1
        return None

    async def _record_topk_capture(
        self, tenant: str, prompt_tokens: list[int], responses: list[dict], sequences: list[dict]
    ) -> str | None:
        loop = asyncio.get_running_loop()
        topk_cache = self.topk_cache
        assert topk_cache is not None
        try:
            decoded = await asyncio.gather(
                *[
                    loop.run_in_executor(
                        self._cache_executor,
                        decode_output_top_logprobs,
                        response["meta_info"],
                        topk_cache.topk,
                    )
                    for response in responses
                ]
            )
        except TopkCaptureError as error:
            topk_cache.note_capture_rejected()
            return f"top-K capture rejected: {error}"

        for sequence, (gen_ids, gen_logps) in zip(sequences, decoded, strict=True):
            try:
                await loop.run_in_executor(
                    self._cache_executor,
                    topk_cache.record,
                    tenant,
                    prompt_tokens,
                    sequence["tokens"],
                    gen_ids,
                    gen_logps,
                )
            except TopkCaptureError as error:
                return f"top-K capture rejected: {error}"
        return None

    async def _post_generate(self, body: dict) -> dict:
        async with self._generate_slots:
            return await post(f"{self.router_url}/generate", body)

    def _generate_request(self, payload: dict, lora_name: str | None, lora_path: str | None = None) -> dict:
        # every SDK SamplingParams field, which core has already validated
        params = payload["sampling_params"]
        sampling_params = {
            "max_new_tokens": _clamp_max_new_tokens(
                params["max_tokens"], len(payload["prompt_tokens"]), self.context_len
            ),
            "temperature": params["temperature"],
            "top_p": params["top_p"],
            "top_k": params["top_k"],
            "no_stop_trim": True,
        }
        seed = params["seed"]
        if seed is None and self.deterministic_inference:
            # SGLang's deterministic sampler defaults unseeded calls to 42; give independent calls distinct seeds.
            seed = secrets.randbits(31)
        if seed is not None:
            sampling_params["sampling_seed"] = seed
        stop = params["stop"]
        if stop is not None:
            if stop == []:
                # tinker defines stop=[] as disabling every stop token, EOS included
                sampling_params["ignore_eos"] = True
            elif isinstance(stop, list) and isinstance(stop[0], int):
                sampling_params["stop_token_ids"] = stop
            else:
                sampling_params["stop"] = stop
        request = {"input_ids": payload["prompt_tokens"], "sampling_params": sampling_params, "return_logprob": True}
        if payload["prompt_logprobs"] or payload["topk_prompt_logprobs"]:
            request["logprob_start_len"] = 0
        requested_topk = int(payload.get("topk_prompt_logprobs") or 0)
        if self.topk_cache is not None:
            request["top_logprobs_num"] = max(requested_topk, self.topk_cache.topk)
            # SGLang 0.5.22.dev only has flat *input* top-K and rejects the b64
            # flag for output-only requests. Use the native nested output there.
            if os.environ.get("MILES_TINKER_FLAT_TOPK", "1") != "0":
                request["return_flat_raw_output_top_logprobs"] = True
                request["return_flat_raw_top_logprobs_b64"] = True
        elif requested_topk:
            request["top_logprobs_num"] = requested_topk
        if lora_name is not None:
            request["lora_path"] = lora_name
            if lora_path is not None:
                # request-carried backfill source: the engine refills an evicted version itself
                request["lora_backfill_paths"] = {lora_name: lora_path}
        return request


@dataclass
class _RoutingCapture:
    tenant: str
    prompt_tokens: list[int]
    parent: RoutingEntry | None = None
    start_len: int = 0
    pins: int = 0
    weight_version: int = 0

    def release(self, routing: RoutingCache) -> None:
        if self.parent is not None:
            for _ in range(self.pins):
                routing.unpin(self.parent)
        self.pins = 0


def _decode_routed_experts(
    response: dict, prompt_len: int, start_len: int, num_layers: int, topk: int, num_experts: int
) -> np.ndarray:
    meta = response["meta_info"]
    encoded = meta.get("routed_experts")
    if not encoded:
        raise RoutingCaptureError(
            "response carries no routed_experts (engines need enable_return_routed_experts: --use-rollout-routing-replay)"
        )
    raw = np.frombuffer(pybase64.b64decode(encoded.encode("ascii")), dtype=np.int32)
    ntok = prompt_len + len(meta["output_token_logprobs"]) - 1 - start_len
    per_row = num_layers * topk
    if raw.size == (ntok + 1) * per_row:
        raw = raw[: ntok * per_row]
    if ntok < 0 or raw.size != ntok * per_row:
        raise RoutingCaptureError(
            f"routed_experts buffer {raw.size} != ntok({ntok}) x layers({num_layers}) x topk({topk}); "
            f"prompt={prompt_len} output={len(meta['output_token_logprobs'])} start_len={start_len}"
        )
    rows = raw.reshape(ntok, num_layers, topk)
    if rows.size and (int(rows.min()) < 0 or int(rows.max()) >= num_experts):
        raise RoutingCaptureError(
            f"expert ids outside [0, {num_experts}): min {int(rows.min())} max {int(rows.max())}"
        )
    return rows.astype(np.uint8)


def _empty_window(routing: bool = False) -> dict[str, int | float]:
    window: dict[str, int | float] = {"num_tokens": 0, "num_datums": 0, "num_units": 0}
    if routing:
        window.update(dict.fromkeys(ROUTING_WINDOW_KEYS, 0))
        window["routing_materialize_s"] = 0.0
    return window


def _clamp_max_new_tokens(max_tokens: int, prompt_len: int, context_len: int | None) -> int:
    """Fit the generation into the engine context instead of letting the engine reject the request."""
    if not context_len:
        return max_tokens
    room = context_len - prompt_len
    if room <= 0:
        raise UserInputError(f"prompt of {prompt_len} tokens leaves no room in a {context_len}-token context")
    return min(max_tokens, room)


def _slot_failure(worker_results: list) -> dict | None:
    return next((result for result in worker_results if result is not None), None)


def _with_sample_seed(request: dict, index: int) -> dict:
    """Give each sample a distinct seed when the caller pins the request seed."""
    request = dict(request)
    params = dict(request["sampling_params"])
    if (seed := params.get("sampling_seed")) is not None:
        params["sampling_seed"] = seed + index
    request["sampling_params"] = params
    return request


def _prompt_logprobs(response: dict) -> list[float]:
    entries = response["meta_info"]["input_token_logprobs"]
    return [float("nan") if entry[0] is None else float(entry[0]) for entry in entries]


def _topk_prompt_logprobs(response: dict, k: int) -> dict:
    token_ids, logprobs = [], []
    for position in response["meta_info"]["input_top_logprobs"]:
        candidates = position or []
        candidate_token_ids = [entry[1] for entry in candidates][:k]
        candidate_logprobs = [float(entry[0]) for entry in candidates][:k]
        token_ids.append(candidate_token_ids + [0] * (k - len(candidate_token_ids)))
        logprobs.append(candidate_logprobs + [MASK_LOGPROB] * (k - len(candidate_logprobs)))
    return {"token_ids": token_ids, "logprobs": logprobs}


def _to_sequence(response: dict) -> dict:
    output_token_logprobs = response["meta_info"]["output_token_logprobs"]
    finish = response["meta_info"]["finish_reason"]["type"]
    if finish == "abort":
        # a truncated sequence must fail the request, not pass as a completed sample
        return {"error": "the engine aborted this sample; resubmit the request"}
    return {
        "tokens": [entry[1] for entry in output_token_logprobs],
        "logprobs": [entry[0] for entry in output_token_logprobs],
        "stop_reason": "length" if finish == "length" else "stop",
    }
