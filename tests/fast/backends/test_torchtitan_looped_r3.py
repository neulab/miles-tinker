"""CPU unit tests for looped-core TorchTitan R3 (Inkling-2-Mini) and routing shape extraction."""

from __future__ import annotations

import sys
import types
from argparse import Namespace

import pytest
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from miles.backends.torchtitan_utils import routing_replay as titan_rr
from miles.backends.training_utils.replay import routing_replay as rr
from miles.backends.training_utils.replay.data import register_replay_list_sequential
from miles.utils.replay_base import routing_replay_manager


class _StubTokenChoiceTopKRouter(nn.Module):
    """Minimal stand-in for ``torchtitan.models.common.moe.TokenChoiceTopKRouter``."""

    def __init__(self, dim: int, num_experts: int, top_k: int) -> None:
        super().__init__()
        self.top_k = top_k
        self.num_experts = num_experts
        self.gate = nn.Linear(dim, num_experts, bias=False)
        self.observed: list[tuple[str, int, torch.Tensor]] = []

    def _select_experts(self, scores_TE: torch.Tensor, expert_bias_E=None, **router_kwargs) -> torch.Tensor:
        return scores_TE.topk(self.top_k, dim=-1).indices

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scores = torch.sigmoid(self.gate(x))
        selected = self._select_experts(scores)
        self.observed.append((routing_replay_manager.stage, titan_rr._get_active_loop_pass(), selected.detach().clone()))
        gathered = scores.gather(1, selected)
        return x + gathered.mean(dim=-1, keepdim=True)


class _LoopedToyModel(nn.Module):
    """Mimics ``Inkling2Model``: prelude -> looped core (num_passes) -> postlude with AC."""

    def __init__(
        self,
        *,
        num_layers: int = 6,
        core_start: int = 1,
        core_end: int = 4,
        num_passes: int = 3,
        dim: int = 8,
        num_experts: int = 4,
        top_k: int = 2,
        activation_checkpoint: bool = True,
    ) -> None:
        super().__init__()
        self.core = range(core_start, core_end)
        self.num_passes = num_passes
        self.activation_checkpoint = activation_checkpoint
        self.layers = nn.ModuleDict(
            {str(i): _StubTokenChoiceTopKRouter(dim, num_experts, top_k) for i in range(num_layers)}
        )

    def _run_layer(self, layer: nn.Module, x: torch.Tensor, *, pass_idx: int = 0) -> torch.Tensor:
        if not (self.activation_checkpoint and torch.is_grad_enabled()):
            with titan_rr.loop_pass(pass_idx):
                return layer(x)

        def run(x_: torch.Tensor) -> torch.Tensor:
            with titan_rr.loop_pass(pass_idx):
                return layer(x_)

        return checkpoint(run, x, use_reentrant=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        layers = list(self.layers.values())
        for layer in layers[: self.core.start]:
            x = self._run_layer(layer, x)
        for pass_idx in range(self.num_passes):
            for layer in layers[self.core.start : self.core.stop]:
                x = self._run_layer(layer, x, pass_idx=pass_idx)
        for layer in layers[self.core.stop :]:
            x = self._run_layer(layer, x)
        return x


@pytest.fixture(autouse=True)
def _stub_torchtitan_router_and_reset_replay(monkeypatch):
    """Provide ``torchtitan.models.common.moe.TokenChoiceTopKRouter`` on CPU-only test envs and reset R3 state."""
    fake_moe = types.ModuleType("torchtitan.models.common.moe")
    fake_moe.TokenChoiceTopKRouter = _StubTokenChoiceTopKRouter  # type: ignore[attr-defined]
    fake_common = types.ModuleType("torchtitan.models.common")
    fake_common.moe = fake_moe  # type: ignore[attr-defined]
    fake_models = types.ModuleType("torchtitan.models")
    fake_models.common = fake_common  # type: ignore[attr-defined]
    fake_tt = types.ModuleType("torchtitan")
    fake_tt.models = fake_models  # type: ignore[attr-defined]

    for mod_name, mod in (
        ("torchtitan", fake_tt),
        ("torchtitan.models", fake_models),
        ("torchtitan.models.common", fake_common),
        ("torchtitan.models.common.moe", fake_moe),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)

    from miles.platforms import current_platform

    monkeypatch.setattr(current_platform, "dynamic_shapes", False)
    monkeypatch.setattr(current_platform, "current_device", lambda: "cpu")

    prev_enabled = routing_replay_manager.enabled
    prev_stage = routing_replay_manager.stage
    routing_replay_manager.reset_registrations()
    routing_replay_manager.enabled = True
    routing_replay_manager.stage = rr.FALLTHROUGH
    yield
    routing_replay_manager.reset_registrations()
    routing_replay_manager.enabled = prev_enabled
    routing_replay_manager.stage = prev_stage


def test_router_stream_indices_and_count_match_inkling2_layout():
    inkling_shell = types.SimpleNamespace(core=range(6, 18), num_passes=3)
    # Prelude: 0..5 -> [0]..[5]
    assert titan_rr._router_stream_indices(inkling_shell, 0) == [0]
    assert titan_rr._router_stream_indices(inkling_shell, 5) == [5]
    # Core: 6..17 -> 3 passes each in execution order
    assert titan_rr._router_stream_indices(inkling_shell, 6) == [6, 18, 30]
    assert titan_rr._router_stream_indices(inkling_shell, 17) == [17, 29, 41]
    # Postlude: 18..23 -> [42]..[47]
    assert titan_rr._router_stream_indices(inkling_shell, 18) == [42]
    assert titan_rr._router_stream_indices(inkling_shell, 23) == [47]

    # Non-looped model stays 1:1
    plain_shell = types.SimpleNamespace()
    assert titan_rr._router_stream_indices(plain_shell, 7) == [7]


@pytest.mark.parametrize("activation_checkpoint", [False, True])
def test_looped_core_r3_replays_distinct_per_pass_experts_in_forward_and_ac_backward(activation_checkpoint: bool):
    model = _LoopedToyModel(
        num_layers=6,
        core_start=1,
        core_end=4,
        num_passes=3,
        dim=8,
        num_experts=8,
        top_k=2,
        activation_checkpoint=activation_checkpoint,
    )
    # 6 physical layers with core 1..4 repeated 3x = 1 + 3*3 + 2 = 12 streams (0..11)
    assert titan_rr.router_num_streams([model]) == 12
    assert titan_rr.install([model]) == 12
    assert len(routing_replay_manager.replays) == 12

    # Verify prune_to_model retains all 12 streams (including tuple-stored core replays)
    kept, pruned = routing_replay_manager.prune_to_model([model])
    assert (kept, pruned) == (12, 0)

    # Prepare 2 microbatches with unique, verifiable expert pairs for EVERY (mb, stream_idx)
    n_tokens = 5
    num_mbs = 2
    expected_ids: list[torch.Tensor] = []
    for mb in range(num_mbs):
        mb_tensor = torch.empty((n_tokens, 12, 2), dtype=torch.long)
        for stream_idx in range(12):
            e0 = (mb * 3 + stream_idx) % 8
            e1 = (e0 + 1) % 8
            mb_tensor[:, stream_idx, 0] = e0
            mb_tensor[:, stream_idx, 1] = e1
        expected_ids.append(mb_tensor)
        register_replay_list_sequential(routing_replay_manager.replays, [mb_tensor], blocks=[(0, 12)])

    with titan_rr.consumption_guard([model], expected=num_mbs), rr.stage(rr.REPLAY_BACKWARD):
        for _ in range(num_mbs):
            x = torch.randn(n_tokens, 8, requires_grad=True)
            out = model(x)
            out.sum().backward()

    # Verify every physical layer replayed the EXACT expected stream for every pass & microbatch,
    # both during forward and (when AC is on) reverse-order backward recompute!
    for layer_idx in range(6):
        router = model.layers[str(layer_idx)]
        streams = titan_rr._router_stream_indices(model, layer_idx)
        fwd_obs = [(p, t) for st, p, t in router.observed if st == rr.REPLAY_FORWARD]
        bwd_obs = [(p, t) for st, p, t in router.observed if st == rr.REPLAY_BACKWARD]

        assert len(fwd_obs) == num_mbs * len(streams)
        for mb in range(num_mbs):
            for p_idx, stream_idx in enumerate(streams):
                seen_pass, seen_ids = fwd_obs[mb * len(streams) + p_idx]
                assert seen_pass == p_idx
                assert torch.equal(seen_ids, expected_ids[mb][:, stream_idx])

        if activation_checkpoint:
            # Under AC, backward recomputes core passes in REVERSE order (2 -> 1 -> 0) per microbatch!
            assert len(bwd_obs) == num_mbs * len(streams)
            for mb in range(num_mbs):
                mb_bwd = bwd_obs[mb * len(streams) : (mb + 1) * len(streams)]
                if len(streams) > 1:
                    assert [p for p, _ in mb_bwd] == list(reversed(range(len(streams))))
                for seen_pass, seen_ids in mb_bwd:
                    stream_idx = streams[seen_pass]
                    assert torch.equal(seen_ids, expected_ids[mb][:, stream_idx])
        else:
            assert bwd_obs == []


def test_serve_tinker_extract_routing_shape_handles_nested_looped_inkling2():
    from miles.tinker.routing_cache import extract_routing_shape

    args = Namespace(raw_megatron=None)
    # Real Inkling-2-Mini config shape (nested text_config dict + loop_config)
    inkling_cfg = Namespace(
        text_config={
            "num_hidden_layers": 24,
            "num_experts_per_tok": 8,
            "n_routed_experts": 128,
            "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3},
        }
    )
    assert extract_routing_shape(args, inkling_cfg) == (48, 8, 128)

    # Non-looped flat MoE config remains unchanged
    flat_cfg = Namespace(num_hidden_layers=48, num_experts_per_tok=8, num_experts=128)
    assert extract_routing_shape(args, flat_cfg) == (48, 8, 128)
