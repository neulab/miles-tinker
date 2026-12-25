"""Bridge mode honours ``--mtp-num-layers``: megatron.bridge derives ``mtp_num_layers``
from the HF config (``mtp_num_hidden_layers`` -> 1 for Qwen3.5/3.6), so the runtime-config
copy must override it before ``finalize()`` and the built model must not carry an MTP block
when the flag is 0 (the fused lm head rejects ``mtp_process`` at install; without the fused
head the MTP objective would train on a second [T, V] logits tensor)."""

import importlib
import sys
import types
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch


def _stub(name: str, attrs: dict | None = None, is_package: bool = False) -> types.ModuleType:
    module = types.ModuleType(name)
    if is_package:
        module.__path__ = []
    for attr, value in (attrs or {}).items():
        setattr(module, attr, value)
    sys.modules[name] = module
    return module


@pytest.fixture(scope="module")
def provider_module():
    saved = dict(sys.modules)
    try:
        _stub("megatron", is_package=True)
        core = _stub("megatron.core", is_package=True)
        core.tensor_parallel = SimpleNamespace(gather_from_sequence_parallel_region=MagicMock())
        _stub("megatron.core.models", is_package=True)
        _stub("megatron.core.models.gpt", {"GPTModel": type("GPTModel", (), {})}, is_package=True)
        _stub(
            "megatron.core.models.gpt.gpt_layer_specs",
            {
                "get_gpt_decoder_block_spec": MagicMock(),
                "get_gpt_layer_local_spec": MagicMock(),
                "get_gpt_layer_with_transformer_engine_spec": MagicMock(),
                "get_gpt_mtp_block_spec": MagicMock(),
            },
        )
        _stub("megatron.core.optimizer", is_package=True)
        _stub("megatron.core.optimizer.distrib_optimizer", {"DistributedOptimizer": type("DO", (), {})})
        _stub("megatron.core.optimizer.optimizer", {"ChainedOptimizer": type("CO", (), {})})
        _stub("megatron.core.transformer", is_package=True)
        _stub("megatron.core.transformer.spec_utils", {"import_module": MagicMock()})
        _stub("megatron.core.transformer.transformer_config", {"TransformerConfig": type("TransformerConfig", (), {})})
        _stub("megatron.core.transformer.utils", {"sharded_state_dict_default": MagicMock()})
        _stub("megatron.training", is_package=True)
        _stub("megatron.training.arguments", {"core_transformer_config_from_args": MagicMock()})
        _stub("megatron.bridge", {"AutoBridge": None})
        for name in [m for m in sys.modules if m.startswith("miles.backends.megatron_utils.model_provider")]:
            del sys.modules[name]
        mod = importlib.import_module("miles.backends.megatron_utils.model_provider")
        orig_install = mod.ModelCompanionInstallationUtils.install
        mod.ModelCompanionInstallationUtils.install = staticmethod(lambda *a, **kw: None)
        try:
            yield mod
        finally:
            mod.ModelCompanionInstallationUtils.install = orig_install
    finally:
        sys.modules.clear()
        sys.modules.update(saved)


class _Args(Namespace):
    """Megatron-style args: every runtime-config field the copy reads, defaulting to None."""

    def __getattr__(self, name):  # only reached for attributes not set explicitly
        if name.startswith("__"):
            raise AttributeError(name)
        if name == "backend":
            return self
        return None


def _args(**overrides) -> _Args:
    base = dict(
        tinker_critic_head="value",
        tinker_critic_num_bins=1,
        megatron_to_hf_mode="bridge",
        hf_checkpoint="/snap/qwen3.6",
        mtp_detach_heads=False,
        custom_model_provider_path=None,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        expert_model_parallel_size=8,
        expert_tensor_parallel_size=1,
        sequence_parallel=True,
        context_parallel_size=1,
        calculate_per_token_loss=False,
        variable_seq_lengths=False,
        attention_softmax_in_fp32=True,
        gradient_accumulation_fusion=False,
        fp32_residual_connection=False,
        deterministic_mode=False,
        recompute_granularity="full",
        recompute_method="uniform",
        recompute_num_layers=1,
        recompute_modules=None,
        cpu_offloading_num_layers=0,
        distribute_saved_activations=False,
        tp_comm_overlap=False,
        fp8=None,
        fp8_recipe=None,
        attention_backend="flash",
        moe_token_dispatcher_type="alltoall",
        mtp_num_layers=0,
        enable_mtp_training=False,
        enable_witness=False,
    )
    return _Args(**{**base, **overrides})


class _Provider(SimpleNamespace):
    """What ``AutoBridge.to_megatron_provider`` returns for the Qwen3.6 snapshot: the HF
    config's mtp_num_hidden_layers=1 already applied by the bridge's CONFIG_MAPPING."""

    def __init__(self, **kw):
        super().__init__(mtp_num_layers=1, mtp_loss_scaling_factor=0.1, mtp_detach_heads=False, finalized=False, **kw)

    def finalize(self):
        self.finalized = True

    def provide(self, pre_process=True, post_process=True, vp_stage=None):
        # mirrors GPTModel: mtp_process <=> an MTP block spec was built (PP=1)
        inner = SimpleNamespace(mtp_process=bool(self.mtp_num_layers), config=self, forward=lambda *a, **k: "logits")
        return SimpleNamespace(language_model=inner, config=self, forward=inner.forward)


def _install_bridge(provider_module, provider):
    sys.modules["megatron.bridge"].AutoBridge = SimpleNamespace(
        from_hf_pretrained=lambda path, trust_remote_code: SimpleNamespace(
            to_megatron_provider=lambda load_weights: provider
        )
    )


def test_bridge_runtime_config_overrides_the_hf_derived_mtp_depth(provider_module):
    provider = _Provider()
    provider_module._apply_bridge_runtime_config(provider, _args(mtp_num_layers=0))
    assert provider.mtp_num_layers is None, "build_mtp_spec checks truthiness; None builds no MTP block"
    assert provider.mtp_loss_scaling_factor == 0.1 and provider.mtp_detach_heads is False

    kept = _Provider()
    provider_module._apply_bridge_runtime_config(
        kept, _args(mtp_num_layers=1, enable_mtp_training=True, mtp_loss_scaling_factor=0.35)
    )
    assert kept.mtp_num_layers == 1 and kept.mtp_detach_heads is True, "raw-path detach rule mirrored"
    assert kept.mtp_loss_scaling_factor == 0.35, "the CLI overrides the provider's MTP loss scale"

    absent = _Provider()
    provider_module._apply_bridge_runtime_config(absent, _args(mtp_num_layers=None))
    assert absent.mtp_num_layers is None


def test_bridge_provider_builds_no_mtp_block_with_mtp_num_layers_0(provider_module):
    provider = _Provider()
    _install_bridge(provider_module, provider)
    provide = provider_module.get_model_provider_func(_args(mtp_num_layers=0))
    assert provider.finalized and provider.mtp_num_layers is None
    model = provide(pre_process=True, post_process=True)
    assert model.language_model.mtp_process is False
    assert model.forward() == "logits"


def test_bridge_provider_keeps_the_mtp_block_when_asked_for(provider_module):
    provider = _Provider()
    _install_bridge(provider_module, provider)
    provide = provider_module.get_model_provider_func(_args(mtp_num_layers=1))
    assert provider.mtp_num_layers == 1
    assert provide().language_model.mtp_process is True


def test_a_provider_that_ignores_the_override_fails_before_any_weight_load(provider_module):
    class _Stubborn(_Provider):
        def finalize(self):  # a future bridge re-deriving the depth from the HF config
            self.mtp_num_layers = 1
            self.finalized = True

    _install_bridge(provider_module, _Stubborn())
    with pytest.raises(ValueError, match="mtp_num_layers=1 disagrees with --mtp-num-layers None"):
        provider_module.get_model_provider_func(_args(mtp_num_layers=0))


def test_a_model_with_an_unwanted_mtp_block_is_rejected_at_provide(provider_module):
    class _LeakyProvider(_Provider):
        def provide(self, pre_process=True, post_process=True, vp_stage=None):
            inner = SimpleNamespace(mtp_process=True, config=self, forward=lambda *a, **k: None)
            return SimpleNamespace(language_model=inner, config=self, forward=inner.forward)

    _install_bridge(provider_module, _LeakyProvider())
    provide = provider_module.get_model_provider_func(_args(mtp_num_layers=0))
    with pytest.raises(ValueError, match="mtp_process is True but --mtp-num-layers is 0"):
        provide()


def test_bridge_freezes_the_vision_stack_only_when_asked(provider_module):
    """--freeze-vision-model keeps a VL checkpoint's tower out of the grad buffers and the optimizer."""
    frozen = _Provider()
    frozen.freeze_vision_model = frozen.freeze_vision_projection = False
    provider_module._apply_bridge_runtime_config(frozen, _args(mtp_num_layers=0, freeze_vision_model=True))
    assert (frozen.freeze_vision_model, frozen.freeze_vision_projection) == (True, True)

    trained = _Provider()
    trained.freeze_vision_model = trained.freeze_vision_projection = False
    provider_module._apply_bridge_runtime_config(trained, _args(mtp_num_layers=0, freeze_vision_model=False))
    assert (trained.freeze_vision_model, trained.freeze_vision_projection) == (False, False)

    text_only = _Provider()  # no vision fields: the flag must not invent them or raise
    provider_module._apply_bridge_runtime_config(text_only, _args(mtp_num_layers=0, freeze_vision_model=True))
    assert not hasattr(text_only, "freeze_vision_model")


@pytest.mark.parametrize("seed", [None, 1234])
def test_value_head_scale_is_independent_of_seed(provider_module, seed):
    config = SimpleNamespace(sequence_parallel=False)
    default = provider_module.LinearForLastLayer(4096, 1, config=config, seed=seed)
    custom = provider_module.LinearForLastLayer(4096, 1, config=config, init_std=0.001, seed=seed)
    assert default.weight.std().item() == pytest.approx(0.02, rel=0.1)
    assert custom.weight.std().item() == pytest.approx(0.001, rel=0.1)
    assert default.bias.item() == custom.bias.item() == 0


@pytest.mark.parametrize("bins", [1, 101])
@pytest.mark.parametrize("std", [None, 0.0, 0.02])
def test_standalone_critic_replaces_the_text_projection_and_resets_both_parameters(provider_module, bins, std):
    provider = _Provider(hidden_size=1024, freeze_vision_model=False, freeze_vision_projection=False)
    _install_bridge(provider_module, provider)
    args = _args(tinker_model_role="critic", seed=43, tinker_critic_num_bins=bins, tinker_critic_head_init_std=std)
    provide = provider_module.get_model_provider_func(args, role="critic")
    model = provide()
    head = model.language_model.output_layer
    assert not provider.freeze_vision_model and not provider.freeze_vision_projection
    assert not provider.share_embeddings_and_output_weights
    assert head.weight.sequence_parallel and head.bias.sequence_parallel
    assert head.weight.shape == (bins, 1024)
    assert head.weight.std().item() == pytest.approx(1 / 1025 if std is None else std, rel=0.1)
    replica = provide().language_model.output_layer
    assert replica.weight.equal(head.weight)
    head.weight.detach().fill_(10)
    head.bias.detach().fill_(1)
    head.initialize_value_head()
    assert replica.weight.equal(head.weight) and not head.bias.count_nonzero()


@pytest.mark.parametrize("tied", [True, False])
def test_lm_critic_matches_two_label_softmax_and_gradients(provider_module, tied):
    provider = _Provider(hidden_size=8, share_embeddings_and_output_weights=tied)
    original = provider.provide
    head = torch.nn.Linear(8, 24, bias=False)
    embedding = torch.nn.Embedding(24, 8)
    if tied:
        head.weight = None  # Megatron passes the input embedding weight at forward time.

    def provide(**kwargs):
        model = original(**kwargs)
        model.language_model.output_layer = head
        return model

    provider.provide = provide
    _install_bridge(provider_module, provider)
    args = _args(tinker_model_role="critic", tinker_critic_head="lm")
    model = provider_module.get_model_provider_func(args, role="critic")()
    assert provider.share_embeddings_and_output_weights is tied
    assert model.language_model.output_layer is head

    tokens = torch.tensor([15, 3, 16, 4])
    hidden = embedding(tokens).tanh()
    table = embedding.weight if tied else head.weight
    options = {"negative_token_id": 15.0, "positive_token_id": 16.0}
    unit = {"tokens": [tokens], "loss_fn_config": options}
    with provider_module.critic_lm_head.prediction_labels(unit):
        logits, bias = head(hidden, weight=table if tied else None)
    assert bias is None and logits.shape == (4, 1)
    with pytest.raises(LookupError):
        head(hidden, weight=table if tied else None)

    labels = (hidden @ table.T)[:, [15, 16]]
    torch.testing.assert_close(logits[:, 0].sigmoid(), labels.softmax(-1)[:, 1])
    y = torch.tensor([1.0, 0.0, 0.25, 0.6])
    actual = torch.nn.functional.binary_cross_entropy_with_logits(logits[:, 0], y)
    expected = torch.nn.functional.cross_entropy(labels, torch.stack([1 - y, y], dim=1))
    torch.testing.assert_close(actual, expected)
    params = [hidden, embedding.weight] + ([] if tied else [head.weight])
    actual_grad = torch.autograd.grad(actual, params, retain_graph=True)
    if tied:
        assert not actual_grad[1].is_sparse  # The input embedding contributes a dense gradient.
    else:
        output_grad = actual_grad[-1]
        assert output_grad.is_sparse and output_grad.coalesce().indices().tolist() == [[15, 16]]
        actual_grad = (*actual_grad[:-1], output_grad.to_dense())
    torch.testing.assert_close(actual_grad, torch.autograd.grad(expected, params))


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("head_only", [False, True])
@pytest.mark.parametrize("bins", [1, 101])
def test_critic_gradients_match_linear_regression(provider_module, nested, head_only, bins):
    class TextModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = _Provider(hidden_size=8, sequence_parallel=False)
            self.embedding = torch.nn.Embedding(16, 8)
            self.decoder = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.LayerNorm(8))
            self.output_layer = torch.nn.Linear(8, 16)

        def forward(self, ids):
            return self.output_layer(self.decoder(self.embedding(ids)))[0]

    text = TextModel()
    model = text
    if nested:
        model = torch.nn.Module()
        model.language_model = text
        model.vision_model = torch.nn.Linear(4, 8)
        model.forward = text.forward
    args = _args(tinker_model_role="critic", tinker_critic_head_only=head_only, seed=43, tinker_critic_num_bins=bins)
    model = provider_module._finish_bridge_model(model, args, role="critic", post_process=True)
    head = text.output_layer
    trainable = [p for p in model.parameters() if p.requires_grad]
    if head_only:
        assert set(trainable) == {head.weight, head.bias}
    else:
        assert text.embedding.weight.requires_grad and text.decoder[1].weight.requires_grad

    ids = torch.tensor([1, 2, 3, 4])
    targets = torch.tensor([[0.0], [1.0], [0.0], [1.0]]).expand(-1, bins)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    with torch.no_grad():
        features = text.decoder(text.embedding(ids))
        scores = model(ids)
        assert not scores.requires_grad

    reference = torch.nn.Linear(8, bins)
    reference.load_state_dict(head.state_dict())
    torch.nn.functional.mse_loss(reference(features), targets).backward()
    optimizer = torch.optim.AdamW(trainable, lr=0.01)
    inputs = []
    head.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
    predictions = model(ids)
    assert inputs[0].requires_grad is not head_only
    torch.testing.assert_close(predictions, scores)
    torch.nn.functional.mse_loss(predictions, targets).backward()
    torch.testing.assert_close(head.weight.grad, reference.weight.grad)
    torch.testing.assert_close(head.bias.grad, reference.bias.grad)
    optimizer.step()
    if head_only:
        for name, p in model.named_parameters():
            if p is head.weight or p is head.bias:
                assert not torch.equal(before[name], p)
            else:
                assert p.grad is None and torch.equal(before[name], p)
