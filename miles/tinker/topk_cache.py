"""Gateway-side store of SGLang output top-K log-probabilities for score centering.

Score centering (arXiv:2609.20807) requires, for every generated token in a
training datum, the sampler's top-K candidate token IDs and log-probabilities.
Standard Tinker ``SampleResponse`` objects do not carry per-token output top-K
lists, so the gateway requests them from SGLang at ``sample()`` time, stores
them here indexed by ``(tenant, tokens)`` with multi-turn prefix chaining, and
materializes aligned ``[target_len, K]`` arrays onto ``train_data`` when
``forward_backward(..., loss_fn="score_centering")`` arrives.

Index alignment
- A sequence ``S = prompt_tokens + generated_tokens`` has ``target_len = len(S) - 1``
  training label positions: target position ``t`` predicts ``S[t + 1]`` from
  ``S[:t + 1]``.
- Therefore ``generated_tokens[j]`` (at sequence index ``pos = len(prompt) + j``)
  aligns to target index ``t = pos - 1 = len(prompt) - 1 + j``.
- Prompt and tool-observation positions have no sampler output top-K and are
  padded with ``token_id = -1`` and ``log_prob = -inf`` (masked out by
  ``score_centering_loss_function``).
"""

import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from miles.rollout.generate_utils.rollout_topk_logprobs import _decode_flat_output_top_logprobs
from miles.tinker.routing_cache import (
    DEFAULT_PREFIX_STRIDE,
    DEFAULT_TTL_S,
    _as_tokens,
    _lcp,
    _prefix_digests,
    _push_prefix_candidate,
    _remove_prefix_candidate,
)

DEFAULT_TOPK_MAX_BYTES = 34_359_738_368  # 32 GiB


class TopkCaptureError(ValueError):
    """The engine's output top-K payload does not fit the sample response."""


def decode_output_top_logprobs(meta: Mapping[str, Any], k: int) -> tuple[np.ndarray, np.ndarray]:
    """Extract ``(ids [G, K] int32, logps [G, K] float32)`` from an SGLang ``meta_info`` dict.

    Supports SGLang's fast base64 flat format (``return_flat_raw_output_top_logprobs=True``
    with ``return_flat_raw_top_logprobs_b64=True``) and falls back to the JSON list format
    ``output_top_logprobs`` when flat base64 fields are absent.
    """
    n = len(meta.get("output_token_logprobs") or [])
    if n == 0:
        return np.empty((0, k), dtype=np.int32), np.empty((0, k), dtype=np.float32)

    if "output_top_logprobs_val_flat_b64" in meta:
        try:
            flat_ids, flat_logps = _decode_flat_output_top_logprobs(meta)
        except ValueError as error:
            raise TopkCaptureError(str(error)) from error
        if len(flat_ids) != n:
            raise TopkCaptureError(
                f"output top-K row count {len(flat_ids)} != generated token count {n}"
            )
        if flat_ids.shape[1] < k:
            raise TopkCaptureError(
                f"SGLang returned {flat_ids.shape[1]} output top logprobs per token, fewer than k={k}"
            )
        return (
            np.ascontiguousarray(flat_ids[:, :k], dtype=np.int32),
            np.ascontiguousarray(flat_logps[:, :k], dtype=np.float32),
        )

    raw_list = meta.get("output_top_logprobs")
    if raw_list is None:
        raise TopkCaptureError(
            "response carries neither flat nor list output_top_logprobs; "
            "ensure the engine supports top_logprobs_num / return_flat_raw_output_top_logprobs"
        )
    if len(raw_list) != n:
        raise TopkCaptureError(f"output_top_logprobs length {len(raw_list)} != generated token count {n}")

    ids = np.full((n, k), -1, dtype=np.int32)
    logps = np.full((n, k), -np.inf, dtype=np.float32)
    for row_idx, candidates in enumerate(raw_list):
        if not candidates:
            continue
        limit = min(len(candidates), k)
        for col_idx in range(limit):
            entry = candidates[col_idx]
            logp, token_id = entry[0], entry[1]
            if logp is not None and token_id is not None and token_id >= 0:
                ids[row_idx, col_idx] = int(token_id)
                logps[row_idx, col_idx] = float(logp)
    return ids, logps


def _covered_token_span(prompt_len: int, gen_len: int, valid_limit: int, expected_t: int) -> tuple[int, int]:
    if gen_len == 0:
        return 0, 0
    pos_start = max(1, prompt_len)
    pos_end = min(prompt_len + gen_len, valid_limit, expected_t + 1)
    return pos_start, pos_end


@dataclass(slots=True)
class TopkEntry:
    entry_id: int
    tenant: str
    tokens: np.ndarray  # int32 [S] = prompt + generated
    prompt_len: int
    gen_ids: np.ndarray  # int32 [G, K]
    gen_logps: np.ndarray  # float32 [G, K]
    parent_id: int | None
    parent_lcp: int
    created_at: float
    last_used_at: float
    child_count: int = 0
    cut_keys: tuple[tuple[str, int, bytes], ...] = ()

    @property
    def nbytes(self) -> int:
        return int(self.tokens.nbytes + self.gen_ids.nbytes + self.gen_logps.nbytes)


class TopkCache:
    """Prefix-chained LRU/TTL cache of SGLang output top-K distributions."""

    def __init__(
        self,
        *,
        topk: int,
        max_bytes: int = DEFAULT_TOPK_MAX_BYTES,
        ttl_s: float = DEFAULT_TTL_S,
        prefix_stride: int = DEFAULT_PREFIX_STRIDE,
        clock=time.monotonic,
    ) -> None:
        if topk < 1:
            raise ValueError(f"topk must be positive, got {topk}")
        if prefix_stride < 1:
            raise ValueError("prefix_stride must be positive")
        self.topk = int(topk)
        self.max_bytes = int(max_bytes)
        self.ttl_s = float(ttl_s)
        self.prefix_stride = int(prefix_stride)
        self._clock = clock
        self._lock = threading.RLock()
        self._entries: dict[int, TopkEntry] = {}
        # Tuples of ints (not deques) so CPython's cyclic GC untracks them and gen-2 GC stays O(1) ms.
        self._by_prefix: dict[tuple[str, int, bytes], tuple[int, ...]] = {}
        # Each active turn has one durable anchor at the last regular cut
        # before its end. Other prefix buckets are bounded and may lose a
        # short response among concurrent siblings sharing the same prompt.
        self._by_turn: dict[tuple[str, int, bytes], tuple[int, ...]] = {}
        self._bytes = 0
        self._next_id = 1
        self._records = 0
        self._hits = 0
        self._prefix_fallback_hits = 0
        self._misses = 0
        self._evictions = 0
        self._capture_rejected = 0

    def record(
        self,
        tenant: str,
        prompt_tokens,
        generated_tokens,
        gen_ids: np.ndarray,
        gen_logps: np.ndarray,
    ) -> int:
        """Store one turn's generated top-K ids/logprobs, linking to any prefix parent."""
        prompt = _as_tokens(prompt_tokens)
        generated = _as_tokens(generated_tokens)
        tokens = np.concatenate([prompt, generated])
        expected_shape = (int(generated.size), self.topk)
        ids = np.ascontiguousarray(gen_ids, dtype=np.int32)
        logps = np.ascontiguousarray(gen_logps, dtype=np.float32)
        if ids.shape != expected_shape or logps.shape != expected_shape:
            with self._lock:
                self._capture_rejected += 1
            raise TopkCaptureError(
                f"top-K arrays shape {ids.shape}/{logps.shape} != expected {expected_shape}"
            )

        now = self._clock()
        with self._lock:
            parent, parent_lcp = self._find_parent_locked(tenant, prompt)
            entry_id = self._next_id
            self._next_id += 1
            entry = TopkEntry(
                entry_id=entry_id,
                tenant=tenant,
                tokens=tokens,
                prompt_len=int(prompt.size),
                gen_ids=ids,
                gen_logps=logps,
                parent_id=parent.entry_id if parent is not None else None,
                parent_lcp=parent_lcp,
                created_at=now,
                last_used_at=now,
            )
            if parent is not None:
                parent.child_count += 1
                parent.last_used_at = now
            self._index(entry)
            self._entries[entry_id] = entry
            self._bytes += entry.nbytes
            self._records += 1
            if self._bytes > self.max_bytes:
                self._sweep_locked(now)
            return entry_id

    def note_capture_rejected(self) -> None:
        with self._lock:
            self._capture_rejected += 1

    def materialize(
        self, tenant: str, tokens, *, target_len: int | None = None
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Return ``(ids [T, K] int32, logps [T, K] float32)`` aligned to target positions, or None.

        Checks for an exact full-token match first; if absent, falls back to the
        longest verified prefix match so truncated datums or datums with trailing
        tool observations still recover all earlier generated turns.
        """
        seq = _as_tokens(tokens)
        expected_t = int(target_len) if target_len is not None else max(0, int(seq.size) - 1)
        if seq.size == 0 or expected_t == 0:
            return None

        now = self._clock()
        with self._lock:
            entry, lcp, exact = self._resolve_locked(tenant, seq, expected_t)
            if entry is None or lcp <= 1:
                self._misses += 1
                return None
            chain = self._collect_chain_locked(entry, lcp, now)
            if exact:
                self._hits += 1
            else:
                self._prefix_fallback_hits += 1

        out_ids = np.full((expected_t, self.topk), -1, dtype=np.int32)
        out_logps = np.full((expected_t, self.topk), -np.inf, dtype=np.float32)
        for prompt_len, gen_ids, gen_logps, valid_limit in chain:
            pos_start, pos_end = _covered_token_span(prompt_len, int(gen_ids.shape[0]), valid_limit, expected_t)
            if pos_end <= pos_start:
                continue
            src_start = pos_start - prompt_len
            src_end = pos_end - prompt_len
            dst_start = pos_start - 1
            dst_end = pos_end - 1
            out_ids[dst_start:dst_end] = gen_ids[src_start:src_end]
            out_logps[dst_start:dst_end] = gen_logps[src_start:src_end]
        return out_ids, out_logps

    def sweep(self) -> dict[str, int]:
        with self._lock:
            self._sweep_locked(self._clock())
            return self.stats()

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "bytes": self._bytes,
                "records": self._records,
                "hits": self._hits,
                "prefix_fallback_hits": self._prefix_fallback_hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "capture_rejected": self._capture_rejected,
            }

    def __len__(self) -> int:
        return len(self._entries)

    # -------- internals --------

    def _index(self, entry: TopkEntry) -> None:
        # When linked to a live parent (pinned via child_count >= 1), all cuts strictly
        # before the anchor at parent_lcp are already indexed by the parent; only index
        # the anchor cut + cuts beyond parent_lcp to avoid O(turns^2) index growth.
        anchor = entry.parent_lcp if entry.parent_id is not None else 0
        cut_keys = []
        for cut_len, digest in _prefix_digests(entry.tokens, self.prefix_stride, min_cut_anchor=anchor):
            key = (entry.tenant, cut_len, digest)
            _push_prefix_candidate(self._by_prefix, key, entry.entry_id)
            cut_keys.append(key)
        entry.cut_keys = tuple(cut_keys)
        if len(cut_keys) >= 2:
            key = cut_keys[-2]
            self._by_turn[key] = (entry.entry_id, *self._by_turn.get(key, ()))

    def _unindex(self, entry: TopkEntry) -> None:
        if len(entry.cut_keys) >= 2:
            _remove_prefix_candidate(self._by_turn, entry.cut_keys[-2], entry.entry_id)
        for key in entry.cut_keys:
            _remove_prefix_candidate(self._by_prefix, key, entry.entry_id)

    def _live_candidates(self, key: tuple) -> list[TopkEntry]:
        ids = self._by_prefix.get(key, ())
        if turns := self._by_turn.get(key):
            ids = tuple(dict.fromkeys((*ids, *turns)))
        if not ids:
            return []
        return [self._entries[i] for i in ids if i in self._entries]

    def _find_parent_locked(self, tenant: str, prompt: np.ndarray) -> tuple[TopkEntry | None, int]:
        if prompt.size == 0:
            return None, 0
        cuts = _prefix_digests(prompt, self.prefix_stride)
        for cut_len, digest in reversed(cuts):
            candidates = self._live_candidates((tenant, cut_len, digest))
            if not candidates:
                continue
            # Pick the candidate sharing the longest prefix (and among ties, the one whose
            # full sequence fits inside the prompt so earlier turns chain cleanly).
            best_entry: TopkEntry | None = None
            best_key = (-1, -1, -1)
            for entry in candidates:
                if entry.prompt_len >= prompt.size:
                    continue  # A sibling prompt cannot contribute generated rows.
                lcp = _lcp(entry.tokens, prompt)
                if lcp <= max(1, entry.prompt_len):
                    continue
                is_complete = int(lcp >= entry.tokens.size)
                score = (lcp, is_complete, entry.entry_id)
                if score > best_key:
                    best_key = score
                    best_entry = entry
            if best_entry is not None:
                return best_entry, best_key[0]
        return None, 0

    def _has_covered_rows_locked(self, leaf: TopkEntry, lcp: int, expected_t: int) -> bool:
        node: TopkEntry | None = leaf
        valid_limit = lcp
        while node is not None and valid_limit > 1:
            pos_start, pos_end = _covered_token_span(
                node.prompt_len, int(node.gen_ids.shape[0]), valid_limit, expected_t
            )
            if pos_end > pos_start:
                return True
            if node.parent_id is None:
                break
            valid_limit = min(valid_limit, node.parent_lcp)
            node = self._entries.get(node.parent_id)
        return False

    def _resolve_locked(self, tenant: str, seq: np.ndarray, expected_t: int) -> tuple[TopkEntry | None, int, bool]:
        cuts = _prefix_digests(seq, self.prefix_stride)
        if not cuts:
            return None, 0, False
        # 1. Exact full-sequence match (last cut is always len(seq)).
        exact_cut_len, exact_digest = cuts[-1]
        for entry in self._live_candidates((tenant, exact_cut_len, exact_digest)):
            if (
                entry.tokens.size == seq.size
                and np.array_equal(entry.tokens, seq)
                and self._has_covered_rows_locked(entry, int(seq.size), expected_t)
            ):
                return entry, int(seq.size), True
        # 2. Longest verified prefix match that covers at least one generated target row.
        for cut_len, digest in reversed(cuts):
            candidates = self._live_candidates((tenant, cut_len, digest))
            if not candidates:
                continue
            best_entry: TopkEntry | None = None
            best_key = (-1, -1)
            for entry in candidates:
                lcp = _lcp(entry.tokens, seq)
                if lcp <= 1 or not self._has_covered_rows_locked(entry, lcp, expected_t):
                    continue
                score = (lcp, entry.entry_id)
                if score > best_key:
                    best_key = score
                    best_entry = entry
            if best_entry is not None:
                return best_entry, best_key[0], False
        return None, 0, False

    def _collect_chain_locked(
        self, leaf: TopkEntry, lcp: int, now: float
    ) -> list[tuple[int, np.ndarray, np.ndarray, int]]:
        chain: list[tuple[int, np.ndarray, np.ndarray, int]] = []
        node: TopkEntry | None = leaf
        valid_limit = lcp
        while node is not None and valid_limit > 1:
            node.last_used_at = now
            chain.append((node.prompt_len, node.gen_ids, node.gen_logps, valid_limit))
            if node.parent_id is None:
                break
            valid_limit = min(valid_limit, node.parent_lcp)
            node = self._entries.get(node.parent_id)
        chain.reverse()
        return chain

    def _drop(self, entry: TopkEntry) -> None:
        self._entries.pop(entry.entry_id, None)
        self._unindex(entry)
        self._bytes -= entry.nbytes
        if entry.parent_id is not None:
            parent = self._entries.get(entry.parent_id)
            if parent is not None:
                parent.child_count = max(0, parent.child_count - 1)

    def _sweep_locked(self, now: float) -> None:
        while True:
            expired = [
                e for e in self._entries.values() if e.child_count == 0 and now - e.created_at >= self.ttl_s
            ]
            if not expired:
                break
            for entry in expired:
                self._drop(entry)
                self._evictions += 1
        while self._bytes > self.max_bytes:
            victims = sorted(
                (e for e in self._entries.values() if e.child_count == 0),
                key=lambda e: e.last_used_at,
            )
            if not victims:
                break
            for entry in victims:
                self._drop(entry)
                self._evictions += 1
                if self._bytes <= self.max_bytes:
                    break
