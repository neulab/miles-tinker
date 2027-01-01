"""Unit tests for TopkCache and MilesBackend handle-less R3 + top-K score_centering wiring."""

import base64

import numpy as np
import pybase64
import pytest
import torch

from miles.backends.megatron_utils.tinker_mtp import target_mask
from miles.tinker.core.types import UserInputError
from miles.tinker.routing_cache import UNCOVERED, RoutingCache
from miles.tinker.runtime import ROUTING_POLICY_NATURAL, ROUTING_POLICY_STRICT, MilesBackend
from miles.tinker.topk_cache import TopkCache, TopkCaptureError, decode_output_top_logprobs
from tinker import types as tinker_types


def _flat_topk_meta(
    gen_tokens: list[int],
    gen_logps: list[float],
    ids: np.ndarray,
    logps: np.ndarray,
    *,
    routed_experts: np.ndarray | None = None,
) -> dict:
    meta = {
        "finish_reason": {"type": "stop"},
        "output_token_logprobs": [[lp, tok] for tok, lp in zip(gen_tokens, gen_logps, strict=True)],
        "output_top_logprobs_shape": list(ids.shape),
        "output_top_logprobs_null_prefix": 0,
        "output_top_logprobs_idx_flat_b64": base64.b64encode(
            np.asarray(ids, dtype="<i4").tobytes()
        ).decode("ascii"),
        "output_top_logprobs_idx_flat_b64_dtype": "int32",
        "output_top_logprobs_val_flat_b64": base64.b64encode(
            np.asarray(logps, dtype="<f4").tobytes()
        ).decode("ascii"),
        "output_top_logprobs_val_flat_b64_dtype": "float32",
    }
    if routed_experts is not None:
        meta["routed_experts"] = pybase64.b64encode(np.asarray(routed_experts, dtype=np.int32).tobytes()).decode(
            "ascii"
        )
    return {"meta_info": meta}


class TestTopkCache:
    def test_decode_flat_and_list_formats(self):
        ids = np.array([[10, 11, 12], [20, 21, 22]], dtype=np.int32)
        logps = np.array([[-0.2, -1.5, -3.0], [-0.5, -1.2, -2.5]], dtype=np.float32)
        resp = _flat_topk_meta([10, 20], [-0.2, -0.5], ids, logps)

        dec_ids, dec_logps = decode_output_top_logprobs(resp["meta_info"], k=2)
        np.testing.assert_array_equal(dec_ids, ids[:, :2])
        np.testing.assert_allclose(dec_logps, logps[:, :2])

        # List fallback format
        list_meta = {
            "output_token_logprobs": [[-0.2, 10], [-0.5, 20]],
            "output_top_logprobs": [
                [(-0.2, 10), (-1.5, 11)],
                [(-0.5, 20)],  # shorter than k -> padded with -1 / -inf
            ],
        }
        l_ids, l_logps = decode_output_top_logprobs(list_meta, k=2)
        np.testing.assert_array_equal(l_ids, np.array([[10, 11], [20, -1]], dtype=np.int32))
        assert l_logps[0, 0] == pytest.approx(-0.2)
        assert l_logps[1, 1] == float("-inf")

        with pytest.raises(TopkCaptureError, match="fewer than k=4"):
            decode_output_top_logprobs(resp["meta_info"], k=4)

    def test_single_and_multiturn_index_alignment(self):
        cache = TopkCache(topk=2, prefix_stride=4)

        # Turn 1: prompt len 4, generated len 2 -> full len 6 (target indices 3..4)
        p1 = [1, 2, 3, 4]
        g1 = [10, 11]
        ids1 = np.array([[10, 100], [11, 101]], dtype=np.int32)
        lp1 = np.array([[-0.1, -2.0], [-0.2, -2.1]], dtype=np.float32)
        cache.record("tenant-a", p1, g1, ids1, lp1)

        # Turn 2: prompt = p1 + g1 + obs(2 tokens) = len 8, generated len 3 -> full len 11 (target indices 7..9)
        obs1 = [50, 51]
        p2 = p1 + g1 + obs1
        g2 = [20, 21, 22]
        ids2 = np.array([[20, 200], [21, 201], [22, 202]], dtype=np.int32)
        lp2 = np.array([[-0.3, -3.0], [-0.4, -3.1], [-0.5, -3.2]], dtype=np.float32)
        cache.record("tenant-a", p2, g2, ids2, lp2)

        full_seq = p2 + g2  # len 11 -> target_len 10
        out = cache.materialize("tenant-a", full_seq)
        assert out is not None
        out_ids, out_lp = out
        assert out_ids.shape == (10, 2)
        assert out_lp.shape == (10, 2)

        # Prompt positions [0..2]: padded (-1, -inf)
        assert np.all(out_ids[:3] == -1)
        assert np.all(np.isneginf(out_lp[:3]))
        # Turn 1 generated targets [3..4] predict g1 = [10, 11]
        np.testing.assert_array_equal(out_ids[3:5], ids1)
        np.testing.assert_allclose(out_lp[3:5], lp1)
        # Observation positions [5..6] predict obs1 = [50, 51]: padded (-1, -inf)
        assert np.all(out_ids[5:7] == -1)
        assert np.all(np.isneginf(out_lp[5:7]))
        # Turn 2 generated targets [7..9] predict g2 = [20, 21, 22]
        np.testing.assert_array_equal(out_ids[7:10], ids2)
        np.testing.assert_allclose(out_lp[7:10], lp2)

        # Tenant isolation
        assert cache.materialize("tenant-b", full_seq) is None

    @pytest.mark.parametrize("first_len", [32, 96])
    def test_interleaved_siblings_keep_their_own_short_turns(self, first_len):
        # Each first reply ends before (or exactly on) the next 256-token cut.
        # Later tool responses finish out of order, displacing those first
        # replies from the bounded bucket shared by all eight siblings.
        now = [0.0]
        cache = TopkCache(topk=1, ttl_s=10, clock=lambda: now[0])
        prompt = [1] * 4000
        for i in range(8):
            ids = np.full((first_len, 1), 10 + i)
            cache.record("t", prompt, [10 + i] * first_len, ids, -ids / 10)
        for i in reversed(range(8)):
            # Drop a final stop token to exercise the preceding cut as well.
            p2 = prompt + [10 + i] * (first_len - 1) + [7] * 400
            cache.record("t", p2, [20 + i], [[20 + i]], [[-0.25]])
            ids, lps = cache.materialize("t", p2 + [20 + i])
            first = slice(len(prompt) - 1, len(prompt) + first_len - 2)
            np.testing.assert_array_equal(ids[first], 10 + i)
            np.testing.assert_allclose(lps[first], -(10 + i) / 10)
            assert ids[-1, 0] == 20 + i
            assert np.all(ids[first.stop:-1] == -1)
        now[0] = 11
        cache.sweep()
        assert not cache._by_turn and not cache._by_prefix and not len(cache)

    def test_identical_tool_calls_do_not_pin_siblings_or_leak_index_entries(self):
        now = [0.0]
        cache = TopkCache(topk=1, max_bytes=24_000, ttl_s=10, clock=lambda: now[0])
        prompt = [1] * 950
        tool_call = [8, 9, 10, 11]
        for _ in range(16):
            now[0] += 0.01
            entry_id = cache.record("t", prompt, tool_call, [[1]] * 4, [[-0.5]] * 4)
            assert cache._entries[entry_id].parent_id is None
        # Every sibling sampled the same tool call, then received its own result.
        for i in range(16):
            now[0] += 0.01
            p2 = prompt + tool_call + [80 + i] * 400
            cache.record("t", p2, [20 + i], [[20 + i]], [[-0.25]])
            ids, _ = cache.materialize("t", p2 + [20 + i])
            np.testing.assert_array_equal(ids[949:953], 1)
            assert ids[-1, 0] == 20 + i
            assert cache.stats()["bytes"] <= cache.max_bytes
            # One auxiliary index reference per live turn and no stale anchors.
            refs = [e for bucket in cache._by_turn.values() for e in bucket]
            assert sorted(refs) == sorted(cache._entries)
        assert cache.stats()["evictions"] > 0
        now[0] = 11
        cache.sweep()
        assert not cache._by_turn and not cache._by_prefix and not len(cache)

    def test_longest_prefix_fallback_for_trailing_obs_and_truncation(self):
        cache = TopkCache(topk=2, prefix_stride=4)
        p1 = [1, 2, 3, 4]
        g1 = [10, 11, 12]
        ids1 = np.array([[10, 110], [11, 111], [12, 112]], dtype=np.int32)
        lp1 = np.array([[-0.1, -1.0], [-0.2, -1.1], [-0.3, -1.2]], dtype=np.float32)
        cache.record("t", p1, g1, ids1, lp1)

        # Datum with trailing observation [90, 91] appended after Turn 1
        with_obs = cache.materialize("t", p1 + g1 + [90, 91])
        assert with_obs is not None
        ids_obs, lp_obs = with_obs
        assert ids_obs.shape == (8, 2)
        np.testing.assert_array_equal(ids_obs[3:6], ids1)
        assert np.all(ids_obs[6:] == -1)

        # Datum truncated before final generated token
        truncated = cache.materialize("t", p1 + g1[:2])
        assert truncated is not None
        ids_tr, _ = truncated
        assert ids_tr.shape == (5, 2)
        np.testing.assert_array_equal(ids_tr[3:5], ids1[:2])
        assert cache.stats()["prefix_fallback_hits"] == 2

    def test_ttl_and_lru_eviction_respect_children(self):
        now = [0.0]
        cache = TopkCache(topk=2, max_bytes=10_000, ttl_s=10.0, prefix_stride=4, clock=lambda: now[0])
        p1 = [1, 2, 3, 4]
        g1 = [10, 11]
        ids = np.ones((2, 2), dtype=np.int32)
        lps = -np.ones((2, 2), dtype=np.float32)
        cache.record("t", p1, g1, ids, lps)
        now[0] = 5.0
        cache.record("t", p1 + g1 + [50, 51], [20, 21], ids, lps)
        assert len(cache) == 2

        # At t=11, parent is past TTL (11 > 10) but child is alive (11 - 5 < 10) -> parent stays!
        now[0] = 11.0
        cache.sweep()
        assert len(cache) == 2

        # At t=16, child expires -> parent loses its last child and cascades out too!
        now[0] = 16.0
        cache.sweep()
        assert len(cache) == 0

    def test_prefix_index_is_gc_untracked_and_incremental_on_long_chains(self):
        import gc

        cache = TopkCache(topk=2, prefix_stride=256)
        p1 = list(range(1000))
        g1 = [2000 + i for i in range(10)]  # total 1010 (between cuts 768 and 1024)
        ids1 = np.full((10, 2), 1, dtype=np.int32)
        lp1 = np.full((10, 2), -0.5, dtype=np.float32)
        e1 = cache.record("t", p1, g1, ids1, lp1)

        # Turn 2 extends turn 1 by 10 tokens (sub-stride continuation: 1010 -> 1020, still < 1024)
        p2 = p1 + g1 + [3000, 3001]
        g2 = [4000 + i for i in range(8)]  # total 1020
        ids2 = np.full((8, 2), 2, dtype=np.int32)
        lp2 = np.full((8, 2), -0.25, dtype=np.float32)
        e2 = cache.record("t", p2, g2, ids2, lp2)

        # Turn 3 extends turn 2 past 1024
        p3 = p2 + g2 + [5000 + i for i in range(20)]  # 1040
        g3 = [6000 + i for i in range(10)]  # total 1050
        ids3 = np.full((10, 2), 3, dtype=np.int32)
        lp3 = np.full((10, 2), -0.1, dtype=np.float32)
        e3 = cache.record("t", p3, g3, ids3, lp3)

        # Child entries skip redundant pre-anchor cuts (e1 indexed 9 cuts; e2/e3 only anchor + tail)
        assert len(cache._entries[e2].cut_keys) < len(cache._entries[e1].cut_keys)
        assert len(cache._entries[e3].cut_keys) < len(cache._entries[e1].cut_keys)

        # Full chain resolves every turn including the sub-stride turn 2
        res = cache.materialize("t", p3 + g3)
        assert res is not None
        out_ids, _ = res
        np.testing.assert_array_equal(out_ids[999:1009], ids1)
        np.testing.assert_array_equal(out_ids[1011:1019], ids2)
        np.testing.assert_array_equal(out_ids[1039:1049], ids3)

        # Prefix index keys, values, and cut_keys tuples are untracked by cyclic GC
        gc.collect()
        gc.collect()
        for key, vals in cache._by_prefix.items():
            assert not gc.is_tracked(key)
            assert not gc.is_tracked(vals)
        for entry in cache._entries.values():
            assert not gc.is_tracked(entry.cut_keys)


async def test_miles_backend_handleless_r3_and_topk_score_centering(monkeypatch):
    routing = RoutingCache(num_layers=2, topk=2, num_experts=8, prefix_stride=4)
    topk_cache = TopkCache(topk=2, prefix_stride=4)

    posted_bodies: list[dict] = []

    p1 = [1, 2, 3, 4]
    g1 = [10, 11]
    r1 = np.arange(5 * 2 * 2, dtype=np.int32).reshape(5, 2, 2) % 8
    ids1 = np.array([[10, 12], [11, 13]], dtype=np.int32)
    lp1 = np.array([[-0.2, -1.5], [-0.3, -1.6]], dtype=np.float32)

    obs = [50, 51]
    p2 = p1 + g1 + obs
    g2 = [20, 21]
    r2_full = np.concatenate([r1, (np.arange(4 * 2 * 2, dtype=np.int32).reshape(4, 2, 2) + 3) % 8], axis=0)
    ids2 = np.array([[20, 22], [21, 23]], dtype=np.int32)
    lp2 = np.array([[-0.4, -1.7], [-0.5, -1.8]], dtype=np.float32)

    responses_queue = [
        _flat_topk_meta(g1, [-0.2, -0.3], ids1, lp1, routed_experts=r1),
        _flat_topk_meta(g2, [-0.4, -0.5], ids2, lp2, routed_experts=r2_full),
    ]

    async def fake_post(url, body):
        posted_bodies.append(body)
        return responses_queue.pop(0)

    monkeypatch.setattr("miles.tinker.runtime.post", fake_post)

    class _FakeTrainer:
        def __init__(self):
            self.alive = True

        async def has_alive_cell(self):
            return self.alive

    trainer = _FakeTrainer()
    backend = MilesBackend(
        trainer=trainer,
        router_url="http://router",
        lora_layout=None,
        train_mode="full",
        routing_cache=routing,
        routing_policy=ROUTING_POLICY_STRICT,
        full_routing_capture=True,
        topk_cache=topk_cache,
        deterministic_inference=True,
    )
    assert backend.uses_tenant_caches is True
    assert await backend.health_problem() is None
    trainer.alive = False
    assert "trainer is dead" in (await backend.health_problem())

    sample_params = tinker_types.SamplingParams(max_tokens=4).model_dump()
    res1 = await backend.sample(
        {
            "tenant": "alice",
            "prompt_tokens": p1,
            "sampling_params": sample_params,
            "num_samples": 1,
            "prompt_logprobs": False,
            "topk_prompt_logprobs": 0,
        },
        lora_name=None,
    )
    res2 = await backend.sample(
        {
            "tenant": "alice",
            "prompt_tokens": p2,
            "sampling_params": sample_params,
            "num_samples": 1,
            "prompt_logprobs": False,
            "topk_prompt_logprobs": 0,
        },
        lora_name=None,
    )

    # Clean standard Tinker responses: NO routing_id leaked to client!
    assert "routing_id" not in res1["sequences"][0]
    assert "routing_id" not in res2["sequences"][0]
    # Requests set deterministic seed, no_stop_trim, R3, and flat output top-K!
    assert posted_bodies[0]["return_routed_experts"] is True
    assert posted_bodies[0]["top_logprobs_num"] == 2
    assert posted_bodies[0]["return_flat_raw_output_top_logprobs"] is True
    assert posted_bodies[0]["return_flat_raw_top_logprobs_b64"] is True
    assert posted_bodies[0]["sampling_params"]["no_stop_trim"] is True
    assert "sampling_seed" in posted_bodies[0]["sampling_params"]

    # Now run forward_backward with score_centering — handle-less!
    captured_train_data: dict = {}

    async def fake_call_trainer(method, batch_id, train_data):
        captured_train_data.update(train_data)
        return [
            {
                "per_datum": [
                    {
                        "sample_index": 0,
                        "loss": 1.25,
                        "logprobs": torch.tensor([-0.1] * 9),
                        "metrics": {"sc_active_tokens": 4.0, "sc_head_mass": 3.6},
                    }
                ]
            }
        ]

    backend._call_trainer = fake_call_trainer
    full_tokens = p2 + g2
    datum = {
        "tenant": "alice",
        "tokens": full_tokens,
        "target_len": len(full_tokens) - 1,
        "target_tokens": full_tokens[1:],
        "sampling_logprobs": [0.0] * (len(full_tokens) - 1),
        "advantages": [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0],
    }
    outputs = await backend.forward_backward(
        batch_id=1,
        slot_datums=[(0, datum)],
        loss_fn="score_centering",
        loss_fn_config={"score_centering_is": "tis", "tis_clip": 2.0},
    )

    # Verify handle-less R3 and multi-turn top-K were materialized cleanly onto train_data!
    assert "rollout_routed_experts" in captured_train_data
    np.testing.assert_array_equal(captured_train_data["rollout_routed_experts"][0], r2_full)
    assert "rollout_topk_token_ids" in captured_train_data
    assert "rollout_topk_log_probs" in captured_train_data
    mat_ids = captured_train_data["rollout_topk_token_ids"][0]
    mat_lp = captured_train_data["rollout_topk_log_probs"][0]
    np.testing.assert_array_equal(mat_ids[3:5], ids1)
    np.testing.assert_array_equal(mat_ids[7:9], ids2)
    assert np.all(mat_ids[:3] == -1) and np.all(mat_ids[5:7] == -1)
    np.testing.assert_allclose(mat_lp[3:5], lp1)
    np.testing.assert_allclose(mat_lp[7:9], lp2)
    # Verify per-datum metrics survived unpacking!
    assert outputs[0]["metrics"] == {"sc_active_tokens": 4.0, "sc_head_mass": 3.6}

    # Strict R3 policy rejects an uncached datum with UserInputError
    # Isolate missing routing from missing score-centering candidates. This datum
    # must have three aligned labels, logprobs and advantages, plus valid top-K.
    uncached = {
        **datum,
        "tokens": [99, 98, 97, 96],
        "target_len": 3,
        "target_tokens": [98, 97, 96],
        "sampling_logprobs": [-0.2, -0.3, -0.4],
        "advantages": [1.0, 1.0, 1.0],
    }
    topk_cache.record("alice", [99], [98, 97, 96], [[98, 7], [97, 8], [96, 9]], [[-0.2, -2], [-0.3, -2], [-0.4, -2]])
    with pytest.raises(UserInputError, match="no routing is cached"):
        await backend.forward_backward(2, [(0, uncached)], "score_centering", {})

    # Natural R3 policy fills UNCOVERED (-1) and proceeds
    backend.routing_policy = ROUTING_POLICY_NATURAL
    captured_train_data.clear()
    await backend.forward_backward(3, [(0, uncached)], "score_centering", {})
    assert np.all(captured_train_data["rollout_routed_experts"][0] == UNCOVERED)


@pytest.mark.asyncio
async def test_push_base_weights_forwards_failed_cell_ids():
    class _Info:
        snapshot_cell_id_to_hashes = {"cell-0": "h0", "cell-1": "h1"}

    class _Output:
        failed_cell_ids = ("cell-1",)

    class _Trainer:
        async def update_weights(self, *, info):
            assert info is info_obj
            return _Output()

    class _InferenceController:
        def __init__(self):
            self.end_kwargs = None

        async def start_update_weights(self):
            return info_obj

        async def abort_update_weights(self):
            raise AssertionError("abort should not be called on success")

        async def end_update_weights(self, *, snapshot_cell_id_to_hashes, failed_cell_ids):
            self.end_kwargs = {
                "snapshot_cell_id_to_hashes": snapshot_cell_id_to_hashes,
                "failed_cell_ids": failed_cell_ids,
            }

    info_obj = _Info()
    ic = _InferenceController()
    backend = MilesBackend(
        trainer=_Trainer(),
        router_url="http://router",
        lora_layout=None,
        train_mode="full",
        inference_controller=ic,
    )
    await backend._push_base_weights()
    assert ic.end_kwargs == {
        "snapshot_cell_id_to_hashes": {"cell-0": "h0", "cell-1": "h1"},
        "failed_cell_ids": ("cell-1",),
    }


@pytest.mark.asyncio
async def test_incremental_routing_resets_prefix_reuse_on_weight_push_and_separates_padding(monkeypatch):
    """Weight-version-gated incremental capture:
    - Reuses prefix parents incrementally within a weight version.
    - Advances weight_version in _push_base_weights() so the first turn after a push sends start_len=0.
    - Marks DP padding datums with -1 and uncovered real datums with UNCOVERED (-2).
    """
    L, K, E = 2, 2, 8
    routing = RoutingCache(num_layers=L, topk=K, num_experts=E, prefix_stride=4)

    p1 = [1, 2, 3, 4]
    g1 = [10, 11]
    r1 = np.array([[[0, 1], [2, 3]]] * (len(p1) + len(g1) - 1), dtype=np.int32)

    p2 = p1 + g1 + [20, 21]
    g2 = [30, 31]
    r2_full = np.array([[[4, 5], [6, 7]]] * (len(p2) + len(g2) - 1), dtype=np.int32)

    p3 = p2 + g2 + [40]
    g3 = [50]
    r3_delta = np.array([[[1, 2], [3, 4]]] * (len(p3) + len(g3) - 1 - (len(p2) + len(g2) - 1)), dtype=np.int32)

    def _resp(gen, r_arr):
        return {
            "meta_info": {
                "finish_reason": {"type": "stop"},
                "output_token_logprobs": [[-0.5, tok] for tok in gen],
                "routed_experts": pybase64.b64encode(r_arr.astype(np.int32).tobytes()).decode("ascii"),
            }
        }

    queue = [_resp(g1, r1), _resp(g2, r2_full), _resp(g3, r3_delta)]
    posted: list[dict] = []

    async def fake_post(url, body):
        posted.append(body)
        return queue.pop(0)

    monkeypatch.setattr("miles.tinker.runtime.post", fake_post)

    class _Info:
        snapshot_cell_id_to_hashes = {}

    class _Output:
        failed_cell_ids = ()

    class _Trainer:
        async def update_weights(self, *, info):
            return _Output()

    class _IC:
        async def start_update_weights(self):
            return _Info()

        async def abort_update_weights(self):
            pass

        async def end_update_weights(self, *, snapshot_cell_id_to_hashes, failed_cell_ids):
            pass

    backend = MilesBackend(
        trainer=_Trainer(),
        router_url="http://router",
        lora_layout=None,
        dp_size=2,
        train_mode="full",
        inference_controller=_IC(),
        routing_cache=routing,
        routing_policy=ROUTING_POLICY_NATURAL,
        full_routing_capture=False,
    )
    sp = tinker_types.SamplingParams(max_tokens=4).model_dump()
    req = lambda prompt: {
        "tenant": "alice",
        "prompt_tokens": prompt,
        "sampling_params": sp,
        "num_samples": 1,
        "prompt_logprobs": False,
        "topk_prompt_logprobs": 0,
    }

    # Turn 1 under v0: full capture (no parent yet)
    await backend.sample(req(p1), lora_name=None)
    assert "routed_experts_start_len" not in posted[0]
    assert routing.weight_version == 0

    # Push base weights -> bumps weight_version to 1
    await backend._push_base_weights()
    assert routing.weight_version == 1

    # Turn 2 under v1: must NOT reuse v0 parent -> full capture under v1 (no start_len)
    await backend.sample(req(p2), lora_name=None)
    assert "routed_experts_start_len" not in posted[1]

    # Turn 3 under v1: reuses Turn 2's v1 parent incrementally!
    await backend.sample(req(p3), lora_name=None)
    assert posted[2]["routed_experts_start_len"] == len(p2) + len(g2) - 1

    # Materialize: v0 Turn 1 still hits, v1 Turn 3 hits, uncached real datum gets UNCOVERED (-2), DP padding gets -1
    uncached = {
        "tenant": "alice",
        "tokens": [99, 98, 97],
        "target_len": 2,
        "target_tokens": [98, 97],
        "sampling_logprobs": [0.0, 0.0],
        "advantages": [1.0, 1.0],
    }
    train_data, covered = backend._materialize_batch([(0, uncached)], need_routing=True, need_topk=False)
    assert covered == [False]
    assert np.all(train_data["rollout_routed_experts"][0] == UNCOVERED)
    assert np.all(train_data["rollout_routed_experts"][1] == -1)

    t1_datum = {
        "tenant": "alice",
        "tokens": p1 + g1,
        "target_len": len(p1) + len(g1) - 1,
        "target_tokens": (p1 + g1)[1:],
        "sampling_logprobs": [0.0] * (len(p1) + len(g1) - 1),
        "advantages": [1.0] * (len(p1) + len(g1) - 1),
    }
    t3_datum = {
        "tenant": "alice",
        "tokens": p3 + g3,
        "target_len": len(p3) + len(g3) - 1,
        "target_tokens": (p3 + g3)[1:],
        "sampling_logprobs": [0.0] * (len(p3) + len(g3) - 1),
        "advantages": [1.0] * (len(p3) + len(g3) - 1),
    }
    train_data2, covered2 = backend._materialize_batch(
        [(0, t1_datum), (0, t3_datum)], need_routing=True, need_topk=False
    )
    assert covered2 == [True, True]
    np.testing.assert_array_equal(train_data2["rollout_routed_experts"][0], r1)
    np.testing.assert_array_equal(train_data2["rollout_routed_experts"][1], np.concatenate([r2_full, r3_delta]))


def test_nested_topk_and_supervised_coverage_after_compaction(monkeypatch):
    monkeypatch.setenv("MILES_TINKER_FLAT_TOPK", "0")
    cache = TopkCache(topk=2)
    backend = MilesBackend(None, "", topk_cache=cache, train_mode="full")
    prompt, gen = [1] * 260, [7, 8]
    params = tinker_types.SamplingParams(max_tokens=4).model_dump()
    request = backend._generate_request(
        dict(prompt_tokens=prompt, sampling_params=params, prompt_logprobs=False, topk_prompt_logprobs=0), None
    )
    assert request["top_logprobs_num"] == 2 and "return_flat_raw_top_logprobs_b64" not in request
    cache.record("t", prompt, gen, [[7, 10], [8, 11]], [[-0.1, -3.0], [-0.2, -4.0]])
    datum = dict(
        tenant="t",
        tokens=prompt + gen,
        target_len=261,
        target_tokens=prompt[1:] + gen,
        advantages=[0.0] * 259 + [0.5, -0.5],
    )
    data, _ = backend._materialize_batch([(0, datum)], need_routing=False, need_topk=True)
    assert data["rollout_topk_token_ids"][0][-2:, 0].tolist() == gen
    datum["advantages"][0] = 0.5
    with pytest.raises(UserInputError, match="lack full top-2 coverage"):
        backend._materialize_batch([(0, datum)], need_routing=False, need_topk=True)
    datum["tenant"] = "another"
    with pytest.raises(UserInputError, match="missing sampler candidates"):
        backend._materialize_batch([(0, datum)], need_routing=False, need_topk=True)


async def test_compact_dp_padding_excludes_filler_from_score_centering_and_mtp():
    cache = TopkCache(topk=2)
    ids = np.array([[3, 8], [4, 9]], dtype=np.int32)
    logps = np.array([[-0.1, -2.0], [-0.2, -2.1]], dtype=np.float32)
    cache.record("alice", [1, 2], [3, 4], ids, logps)
    backend = MilesBackend(
        None, "http://router", dp_size=2, train_mode="full", compact_dp_padding=True, topk_cache=cache
    )
    datum = {
        "tenant": "alice",
        "tokens": [1, 2, 3, 4],
        "target_tokens": [2, 3, 4],
        "target_len": 3,
        "advantages": [0.0, 1.0, 1.0],
        "sampling_logprobs": [0.0, -0.1, -0.2],
    }
    batch, _ = await backend._prepare_train_data([(0, datum)], "score_centering")
    assert batch["total_lengths"] == [4, 2]
    assert batch["response_lengths"] == [3, 1]
    assert batch["advantages"] == [datum["advantages"], [0.0]]
    assert batch["rollout_log_probs"] == [datum["sampling_logprobs"], [0.0]]
    real_ids, pad_ids = batch["rollout_topk_token_ids"]
    real_logps, pad_logps = batch["rollout_topk_log_probs"]
    np.testing.assert_array_equal(real_ids[1:], ids)
    np.testing.assert_array_equal(real_logps[1:], logps)
    assert pad_ids.shape == pad_logps.shape == (1, 2)
    assert (pad_ids == -1).all() and np.isneginf(pad_logps).all()
    assert cache.stats()["misses"] == 0

    batch["loss_masks"] = [torch.tensor(mask) for mask in batch["loss_masks"]]
    batch["input_loss_masks"] = torch.ones(1, 8)
    assert target_mask(batch, qkv_format="thd").tolist() == [[0, 1, 1, 0, 0, 0, 0, 0]]


def test_topk_cache_prompt_only_sibling_misses_without_touching_lru():
    now = [1.0]
    cache = TopkCache(topk=2, prefix_stride=4, clock=lambda: now[0])
    prompt = [1, 2, 3, 4, 5, 6, 7, 8]
    ids = np.array([[10, 110], [11, 111], [12, 112]], dtype=np.int32)
    logps = np.array([[-0.1, -1.0], [-0.2, -1.1], [-0.3, -1.2]], dtype=np.float32)
    eid = cache.record("t", prompt, [10, 11, 12], ids, logps)

    now[0] = 50.0
    assert cache.materialize("t", prompt + [99, 98, 97]) is None
    stats = cache.stats()
    assert stats["prefix_fallback_hits"] == 0
    assert stats["misses"] == 1
    assert cache._entries[eid].last_used_at == 1.0


def test_topk_cache_prompt_only_longer_entry_does_not_mask_covered_shorter_or_parent():
    cache = TopkCache(topk=2, prefix_stride=4)
    p0 = [1, 2, 3, 4]
    g_real = [10, 11, 12, 13, 14, 15]
    ids_real = np.arange(12, dtype=np.int32).reshape(6, 2) + 100
    lps_real = np.full((6, 2), -0.5, dtype=np.float32)
    long_prompt = p0 + g_real[:4] + [50, 51, 52, 53]
    cache.record("t", long_prompt, [88, 89], np.ones((2, 2), dtype=np.int32), -np.ones((2, 2), dtype=np.float32))
    cache.record("t", p0, g_real, ids_real, lps_real)

    res = cache.materialize("t", long_prompt + [77, 78])
    assert res is not None
    np.testing.assert_array_equal(res[0][3:7], ids_real[:4])

    # Multi-turn parent chain still recovers earlier turn when child matches only in its prompt.
    mt_cache = TopkCache(topk=2, prefix_stride=4)
    ids1 = np.array([[10, 110], [11, 111], [12, 112]], dtype=np.int32)
    lps1 = np.array([[-0.1, -1.0], [-0.2, -1.1], [-0.3, -1.2]], dtype=np.float32)
    mt_cache.record("t", p0, [10, 11, 12], ids1, lps1)
    p2 = p0 + [10, 11, 12, 50, 51]
    mt_cache.record("t", p2, [20, 21], np.full((2, 2), 20, dtype=np.int32), np.full((2, 2), -0.4, dtype=np.float32))
    mt_res = mt_cache.materialize("t", p2 + [99, 98])
    assert mt_res is not None
    np.testing.assert_array_equal(mt_res[0][3:6], ids1)
