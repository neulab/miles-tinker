import re

import pytest
import torch
from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="stage-a-cpu", labels=[])

pytest.importorskip("torchtitan")

from tests.fast.backends.inkling2_tiny import TEXT_CONFIG, model_config, random_model  # noqa: E402

_PROJECTIONS = [
    f"attn.{p}.weight" for p in ("wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "attn_sink_proj", "wo_ud")
]
_EVERY_LAYER = _PROJECTIONS + [
    "attn.q_l2_clip.scale",
    "attn.rel_l2_clip.scale",
    "attn.rel_logits_proj.proj",
    "attn_sconv.weight",
    "mlp_norm.weight",
    "mlp_sconv.weight",
    "mlp.gate.weight",
    "mlp.gate.bias",
    "mlp.experts.w13_weight",
    "mlp.experts.w2_weight",
]
_LOCAL_LAYER = ["attn_norm.weight", "attn.k_sconv.weight", "attn.v_sconv.weight"]
_GLOBAL_LAYER = [
    "q_input_norm.weight",
    "k_input_norm.weight",
    "v_input_norm.weight",
    *(f"attn.{kv}_sconv.{p}" for kv in "kv" for p in ("static_w", "weight_proj")),
]
_CORE_LAYER = [f"controllers.{m}.{w}_weight" for m in ("attn", "k", "v", "mlp") for w in ("down", "gain", "forget")]
_ROOT = [
    "embed.weight",
    "embed_norm.weight",
    "norm.weight",
    "unembed.weight",
    "attn_res.output_query",
    "middle_cycle_cross_pass_queries",
    "middle_cycle_cross_pass_kv_queries",
]


def _checkpoint_text_keys() -> set[str]:
    """The released BF16 checkpoint's ``model.llm.*`` keys, laid out by layer kind."""
    hf = TEXT_CONFIG
    loop = hf["loop_config"]
    keys = set(_ROOT)
    keys |= {f"attn_res.attn_queries.{i}" for i in range(hf["num_hidden_layers"] - 1)}
    keys |= {f"attn_res.mlp_queries.{i}" for i in range(hf["num_hidden_layers"])}
    for i in range(hf["num_hidden_layers"]):
        suffixes = _EVERY_LAYER + (_LOCAL_LAYER if i in hf["local_layer_ids"] else _GLOBAL_LAYER)
        if loop["core_start"] <= i < loop["core_end"]:
            suffixes = suffixes + _CORE_LAYER
        keys |= {f"layers.{i}.{s}" for s in suffixes}
    return {f"model.llm.{key}" for key in keys}


def _trained_state(model) -> dict[str, torch.Tensor]:
    return {k: v for k, v in model.state_dict().items() if "tokens_per_expert" not in k}


def test_the_model_is_sized_from_the_checkpoint_config(tmp_path):
    hf = TEXT_CONFIG
    loop = hf["loop_config"]
    config = model_config(tmp_path)
    assert (config.dim, config.vocab_size, config.unpadded_vocab_size, len(config.layers)) == (
        hf["hidden_size"],
        hf["vocab_size"],
        hf["unpadded_vocab_size"],
        hf["num_hidden_layers"],
    )
    assert (config.core_start, config.core_end, config.num_passes) == (
        loop["core_start"],
        loop["core_end"],
        loop["num_passes"],
    )
    assert [layer.is_local for layer in config.layers] == [
        i in hf["local_layer_ids"] for i in range(hf["num_hidden_layers"])
    ]
    assert [layer.controller is not None for layer in config.layers] == [
        loop["core_start"] <= i < loop["core_end"] for i in range(hf["num_hidden_layers"])
    ]
    assert config.layers[0].attn_query is None and all(layer.attn_query for layer in config.layers[1:])
    moe = config.layers[0].feed_forward
    assert (moe.num_experts, moe.router.top_k, moe.routed_experts.w2.in_features, moe.shared_experts) == (
        hf["n_routed_experts"],
        hf["num_experts_per_tok"],
        hf["intermediate_size"],
        None,
    )


def test_both_released_model_types_build_the_same_model(tmp_path):
    shapes = {}
    for model_type in ("inkling2_loop", "inkling2"):
        with torch.device("meta"):
            model = model_config(tmp_path / model_type, model_type=model_type).build()
        shapes[model_type] = {name: tuple(t.shape) for name, t in model.state_dict().items()}
    assert shapes["inkling2_loop"] == shapes["inkling2"]


def test_every_trained_tensor_maps_onto_exactly_the_checkpoint_text_keys(tmp_path):
    config = model_config(tmp_path)
    with torch.device("meta"):
        model = config.build()
    adapter = config._owner.state_dict_adapter_cls(config, str(tmp_path))
    assert set(adapter.to_hf(_trained_state(model))) == _checkpoint_text_keys()


def test_the_adapter_round_trips_every_tensor_and_interleaves_gate_and_up_rows(tmp_path):
    config, model = random_model(tmp_path)
    adapter = config._owner.state_dict_adapter_cls(config, str(tmp_path))
    state = _trained_state(model)
    hf = adapter.to_hf(state)
    back = adapter.from_hf(hf)
    assert back.keys() == state.keys()
    assert all(torch.equal(back[key], value) for key, value in state.items())
    w13_titan = state["layers.0.feed_forward.routed_experts.w13.weight"]
    w13_hf = hf["model.llm.layers.0.mlp.experts.w13_weight"]
    assert torch.equal(w13_hf[:, 0::2], w13_titan[:, 0]) and torch.equal(w13_hf[:, 1::2], w13_titan[:, 1])


@pytest.mark.parametrize(
    "text_overrides, match",
    [
        (dict(loop_config={**TEXT_CONFIG["loop_config"], "is_varloop": True}), "is_varloop"),
        (dict(n_shared_experts=1), "n_shared_experts"),
        (dict(model_max_length=128), "exceeds model_max_length"),
    ],
)
def test_a_checkpoint_the_package_cannot_train_as_released_is_refused(tmp_path, text_overrides, match):
    with pytest.raises(ValueError, match=match):
        model_config(tmp_path, **text_overrides)


def test_muon_orthogonalizes_exactly_the_parameters_it_lays_out(tmp_path):
    from torchtitan.config.parallelism import ParallelismConfig

    from miles.backends.torchtitan_utils.models.inkling2 import dist_muon_layouts

    config = model_config(tmp_path)
    pattern, layouts, buckets = dist_muon_layouts(config, ParallelismConfig())
    with torch.device("meta"):
        model = config.build()
    matched = {name for name, _ in model.named_parameters() if re.search(pattern, name)}
    assert matched == set(layouts)
    assert {name for bucket in buckets for name in bucket.patterns} == set(layouts)
    assert "layers.1.controllers.k.down_weight" in matched and "layers.0.controllers.k.down_weight" not in layouts


def test_row_norm_projection_restores_the_norms_recorded_at_the_first_call(tmp_path):
    _, model = random_model(tmp_path)
    model.project_row_norms()
    params = dict(model.named_parameters())
    projected = params["layers.2.attn.wq_du.weight"]
    experts = params["layers.2.feed_forward.routed_experts.w13.weight"]
    untouched = params["layers.2.mlp_norm.weight"]
    before = {"wq": projected.norm(dim=-1), "experts": experts.norm(dim=-1)}
    with torch.no_grad():
        for param in (projected, experts, untouched):
            param.mul_(torch.rand_like(param) + 0.5)
    untouched_after_step = untouched.detach().clone()
    model.project_row_norms()
    torch.testing.assert_close(projected.norm(dim=-1), before["wq"])
    torch.testing.assert_close(experts.norm(dim=-1), before["experts"])
    assert torch.equal(untouched, untouched_after_step)


def test_activation_checkpoint_retains_routing_decisions_across_backward(tmp_path, monkeypatch):
    """Inkling2 AC uses torch_remat so MoE routing_decision (recompute=False) is saved, not recomputed."""
    from miles.backends.torchtitan_utils.models.inkling2 import layers as inkling2_layers
    from tests.fast.backends.inkling2_tiny import as_trained

    def _cpu_relative_attention(q, k, v, rel, docs, *, window, scale):
        # Simple differentiable CPU stand-in for flex_attention with identical output shapes/dtypes.
        t, h, d = q.shape
        out = (q.float() * scale).to(torch.float32) + 0.0 * k.float().sum() + 0.0 * v.float().sum() + 0.0 * rel.float().sum()
        lse = q.float().sum(dim=-1)
        return out, lse

    monkeypatch.setattr(inkling2_layers, "relative_attention", _cpu_relative_attention)

    _, model_no_ac = random_model(tmp_path / "no_ac")
    model_no_ac = as_trained(model_no_ac).train()
    model_no_ac.activation_checkpoint = False
    model_no_ac._skip_lm_head = True

    _, model_ac = random_model(tmp_path / "ac")
    model_ac = as_trained(model_ac).train()
    model_ac.load_state_dict(model_no_ac.state_dict())
    model_ac.activation_checkpoint = True
    model_ac._skip_lm_head = True

    select_calls = 0
    for layer in model_ac.layers.values():
        orig_select = layer.feed_forward.router._select_experts

        def _counting_select(*args, _orig=orig_select, **kwargs):
            nonlocal select_calls
            select_calls += 1
            return _orig(*args, **kwargs)

        layer.feed_forward.router._select_experts = _counting_select

    tokens = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], dtype=torch.long)
    positions = torch.arange(tokens.numel(), dtype=torch.long)

    out_no_ac = model_no_ac(tokens, positions)
    out_no_ac.float().pow(2).mean().backward()

    out_ac = model_ac(tokens, positions)
    out_ac.float().pow(2).mean().backward()

    # 6 physical layers with core 1..3 looped 3x = 12 visits; routing_decision must not recompute on backward.
    expected_visits = len(model_ac.layers) + (model_ac.num_passes - 1) * len(model_ac.core)
    assert select_calls == expected_visits
    torch.testing.assert_close(out_ac, out_no_ac)
    for (name, p_ac), (_, p_no_ac) in zip(model_ac.named_parameters(), model_no_ac.named_parameters(), strict=True):
        if p_no_ac.grad is None:
            assert p_ac.grad is None, f"unexpected grad for {name}"
        else:
            assert p_ac.grad is not None, f"missing grad for {name}"
            torch.testing.assert_close(p_ac.grad, p_no_ac.grad, rtol=1e-2, atol=1e-2)


def test_memory_efficient_inkling2_ops_match_reference_forward_and_backward(monkeypatch):
    from miles.backends.torchtitan_utils.models.inkling2 import layers as inkling2_layers

    torch.manual_seed(0)

    # 1. SoftcappedSwiGLU chunked autograd function vs direct fp32 reference (across multiple chunks + empty input)
    monkeypatch.setattr(inkling2_layers, "_SWIGLU_CHUNK_ROWS", 7)
    act = inkling2_layers.SoftcappedSwiGLU.Config(gate_cap=4.0, up_cap=25.0).build()
    for rows in (0, 23):
        g_ref = torch.randn(rows, 16, dtype=torch.bfloat16, requires_grad=True)
        u_ref = torch.randn(rows, 16, dtype=torch.bfloat16, requires_grad=True)
        g_opt = g_ref.detach().clone().requires_grad_(True)
        u_opt = u_ref.detach().clone().requires_grad_(True)
        grad_out = torch.randn(rows, 16, dtype=torch.bfloat16)

        gf, uf = g_ref.float(), u_ref.float()
        out_ref = (4.0 * torch.tanh(gf / 4.0) * torch.sigmoid(gf) * 25.0 * torch.tanh(uf / 25.0)).to(torch.bfloat16)
        out_ref.backward(grad_out)

        out_opt = act._activation_fn(g_opt, u_opt)
        out_opt.backward(grad_out)

        torch.testing.assert_close(out_opt, out_ref)
        torch.testing.assert_close(g_opt.grad, g_ref.grad)
        torch.testing.assert_close(u_opt.grad, u_ref.grad)

    # 2. Static ShortConv autograd function vs direct fp32 reference (including packed multi-doc positions)
    sconv = inkling2_layers.ShortConv.Config(channels=12, kernel_size=4, dynamic=False).build()
    with torch.no_grad():
        sconv.weight.copy_(torch.randn_like(sconv.weight) * 0.2)
    positions = torch.tensor([0, 1, 2, 3, 4, 0, 1, 2, 0, 1], dtype=torch.long)
    x_opt = torch.randn(10, 12, dtype=torch.bfloat16, requires_grad=True)
    x_ref = x_opt.detach().clone().requires_grad_(True)
    w_ref = sconv.weight.detach().clone().requires_grad_(True)
    grad_out = torch.randn(10, 12, dtype=torch.bfloat16)

    out_opt = sconv(x_opt, positions)
    out_opt.backward(grad_out)

    x_f = x_ref.float()
    static_ref = w_ref.squeeze(1).to(x_ref.dtype).float()
    acc = x_f
    for lag in range(4):
        shifted = x_f if lag == 0 else torch.nn.functional.pad(x_f[:-lag], (0, 0, lag, 0))
        shifted = shifted * (positions >= lag).unsqueeze(-1)
        acc = acc + shifted * static_ref[:, 3 - lag]
    out_ref = (acc * sconv.scale).to(x_ref.dtype)
    out_ref.backward(grad_out)

    torch.testing.assert_close(out_opt, out_ref)
    torch.testing.assert_close(x_opt.grad, x_ref.grad, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(sconv.weight.grad, w_ref.grad, rtol=1e-3, atol=1e-3)

    # 3. block_attn_res vs einsum reference
    blocks = [torch.randn(11, 16, dtype=torch.bfloat16, requires_grad=True) for _ in range(4)]
    partial = torch.randn(11, 16, dtype=torch.bfloat16, requires_grad=True)
    query = torch.randn(16, dtype=torch.float32, requires_grad=True)
    blocks_ref = [b.detach().clone().requires_grad_(True) for b in blocks]
    partial_ref = partial.detach().clone().requires_grad_(True)
    query_ref = query.detach().clone().requires_grad_(True)
    grad_out = torch.randn(11, 16, dtype=torch.float32)

    out_opt = inkling2_layers.block_attn_res(blocks, partial, query)
    out_opt.backward(grad_out)

    values = torch.stack([s.float() for s in (*blocks_ref, partial_ref)])
    inv_rms = torch.rsqrt(values.square().mean(dim=-1) + inkling2_layers._RMS_EPS)
    eff_q = query_ref.float() * (values.shape[-1] ** -0.5)
    probs = torch.softmax(torch.einsum("ntd,d,nt->tn", values, eff_q, inv_rms), dim=-1)
    out_ref = torch.einsum("tn,ntd->td", probs, values * inv_rms.unsqueeze(-1))
    out_ref.backward(grad_out)

    torch.testing.assert_close(out_opt, out_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(query.grad, query_ref.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(partial.grad, partial_ref.grad, rtol=1e-2, atol=1e-2)
    for b, b_ref in zip(blocks, blocks_ref, strict=True):
        torch.testing.assert_close(b.grad, b_ref.grad, rtol=1e-2, atol=1e-2)


def test_compute_doc_bounds_matches_packed_doc_ids():
    from miles.backends.torchtitan_utils.models.inkling2.layers import PackedDocs

    for doc_lens in ([1], [1, 1, 1], [5, 1, 13, 64, 3]):
        positions = torch.cat([torch.arange(n, dtype=torch.long) for n in doc_lens])
        docs = PackedDocs.build(positions, n_floor=16, alpha=0.1)
        doc_starts, doc_ends = docs.doc_bounds()
        for q in range(positions.numel()):
            same = (docs.doc_ids == docs.doc_ids[q]).nonzero(as_tuple=False).squeeze(-1)
            assert doc_starts[q].item() == same[0].item()
            assert doc_ends[q].item() == same[-1].item() + 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm GPU")
def test_triton_kernels_match_reference_on_gpu(tmp_path, monkeypatch):
    from tests.fast.backends.inkling2_tiny import as_trained

    device = torch.device("cuda")
    torch.manual_seed(0)
    _, model_ref = random_model(tmp_path / "ref")
    model_ref = as_trained(model_ref).to(device).train()
    model_ref.activation_checkpoint = True
    model_ref._skip_lm_head = True

    _, model_tri = random_model(tmp_path / "tri")
    model_tri = as_trained(model_tri).to(device).train()
    model_tri.load_state_dict(model_ref.state_dict())
    model_tri.activation_checkpoint = True
    model_tri._skip_lm_head = True

    positions = torch.cat([torch.arange(n, device=device, dtype=torch.long) for n in (1, 19, 35, 1, 77)])
    tokens = torch.randint(0, TEXT_CONFIG["vocab_size"], (positions.numel(),), device=device, dtype=torch.long)
    grad_out = torch.randn(positions.numel(), TEXT_CONFIG["hidden_size"], device=device, dtype=torch.bfloat16)

    # Replay exact MoE router top-k indices from the reference pass into the Triton pass
    # so discrete bf16 tie-break flips in random-init routers do not mask kernel parity.
    orig_topk = torch.topk
    recorded_topk: list[torch.Tensor] = []

    def _record_topk(inp, k, dim=-1, largest=True, sorted=True, *, out=None):
        res = orig_topk(inp, k, dim=dim, largest=largest, sorted=sorted)
        recorded_topk.append(res.indices.detach().clone())
        return res

    monkeypatch.setattr(torch, "topk", _record_topk)
    monkeypatch.setenv("MILES_INKLING2_TRITON", "0")
    out_ref = model_ref(tokens, positions)
    out_ref.backward(grad_out)

    topk_iter = iter(recorded_topk)

    def _replay_topk(inp, k, dim=-1, largest=True, sorted=True, *, out=None):
        idx = next(topk_iter)
        return torch.return_types.topk((inp.gather(dim, idx), idx))

    monkeypatch.setattr(torch, "topk", _replay_topk)
    monkeypatch.setenv("MILES_INKLING2_TRITON", "1")
    out_tri = model_tri(tokens, positions)
    out_tri.backward(grad_out)
    monkeypatch.setattr(torch, "topk", orig_topk)

    torch.testing.assert_close(out_tri, out_ref, rtol=3e-2, atol=3e-2)
    for (name, p_tri), (_, p_ref) in zip(model_tri.named_parameters(), model_ref.named_parameters(), strict=True):
        if p_ref.grad is None:
            assert p_tri.grad is None, f"unexpected grad for {name}"
        else:
            assert p_tri.grad is not None, f"missing grad for {name}"
            rel_err = (p_tri.grad.float() - p_ref.grad.float()).norm() / p_ref.grad.float().norm().clamp(min=1e-5)
            assert rel_err.item() < 5e-2, f"grad mismatch for {name}: rel_l2={rel_err.item():.4e}"


def test_titan_fsdp_gather_once_rejected_for_looped_inkling2():
    from miles.backends.torchtitan_utils.arguments import validate_torchtitan_args
    from tests.fast.backends.test_torchtitan import _args

    with pytest.raises(ValueError, match="looped Inkling2"):
        validate_torchtitan_args(
            _args(titan_model_name="inkling2", titan_model_flavor="looped", titan_fsdp_gather_once=True)
        )

    validate_torchtitan_args(
        _args(titan_model_name="inkling2", titan_model_flavor="looped", titan_fsdp_gather_once=False)
    )


