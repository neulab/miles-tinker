"""Tinker losses are exact sums over datums; the runtime's DP padding rows
(all-zero loss mask) contribute nothing, even under losses whose terms do not
go through weights/advantages. The logprob scorer is stubbed."""

import importlib
import sys
import types
from argparse import Namespace

import pytest
import torch

LOSSES = "miles.backends.training_utils.loss_hub.tinker_losses"


@pytest.fixture
def losses(monkeypatch):
    """Import the losses against a scorer that returns per-token logprobs from the batch itself."""

    def get_log_probs_and_entropy(logits, *, args, unconcat_tokens, total_lengths, response_lengths, **kwargs):
        return {"log_probs": list(logits.split(response_lengths))}

    stub = types.ModuleType("miles.backends.training_utils.loss_hub.logit_processors")
    stub.get_log_probs_and_entropy = get_log_probs_and_entropy
    monkeypatch.setitem(sys.modules, stub.__name__, stub)
    monkeypatch.delitem(sys.modules, LOSSES, raising=False)
    module = importlib.import_module(LOSSES)
    yield module
    sys.modules.pop(LOSSES, None)


def _batch(logprobs: list[list[float]], masks: list[list[int]], **inputs) -> tuple[dict, torch.Tensor]:
    """``logits`` doubles as the per-token logprobs the stubbed scorer returns."""
    logits = torch.tensor([lp for row in logprobs for lp in row], requires_grad=True)
    batch = {
        "unconcat_tokens": None,
        "total_lengths": [len(row) + 1 for row in logprobs],
        "response_lengths": [len(row) for row in logprobs],
        "loss_masks": [torch.tensor(mask) for mask in masks],
        "sample_indices": list(range(len(logprobs))),
        **inputs,
    }
    return batch, logits


def test_cross_entropy_is_the_weighted_sum_of_datums(losses):
    batch, logits = _batch([[-1.0, -2.0], [-3.0]], [[1, 1], [1]], loss_weights=[[1.0, 0.5], [2.0]])
    loss, _ = losses.cross_entropy_loss_function(Namespace(), batch, logits, None)
    assert loss.item() == pytest.approx(1.0 + 1.0 + 6.0)


def test_masked_out_datums_contribute_nothing_under_dro(losses):
    """DRO's divergence penalty does not vanish with advantage 0; the mask must remove the pad row."""
    real = _batch([[-1.0]], [[1]], rollout_log_probs=[[-1.5]], advantages=[[0.7]])
    padded = _batch(
        [[-1.0], [-9.0]], [[1], [0]], rollout_log_probs=[[-1.5], [0.0]], advantages=[[0.7], [0.0]]
    )
    losses.start_per_datum_outputs()
    loss_real, _ = losses.dro_loss_function(Namespace(), *real, None)
    loss_padded, _ = losses.dro_loss_function(Namespace(), *padded, None)
    outputs = losses.drain_per_datum_outputs()

    assert loss_padded.item() == pytest.approx(loss_real.item())
    loss_padded.backward()
    assert padded[1].grad[1].item() == 0.0, "no gradient flows into the pad row"
    assert [o["sample_index"] for o in outputs] == [0, 0, 1] and outputs[2]["loss"].item() == 0.0


def test_pad_rows_are_inert_under_every_loss(losses):
    for name, fn in losses.TINKER_LOSS_FUNCTIONS.items():
        batch, logits = _batch(
            [[-1.0, -2.0], [-9.0]],
            [[1, 1], [0]],
            loss_weights=[[1.0, 1.0], [0.0]],
            rollout_log_probs=[[-1.2, -2.2], [0.0]],
            advantages=[[0.5, 0.5], [0.0]],
        )
        loss, _ = fn(Namespace(), batch, logits, None)
        loss.backward()
        assert logits.grad[2].item() == 0.0, f"{name}: the pad row must not reach the weights"


# --tinker-kl-coef: KL to the frozen starting weights, weighted by loss_fn_inputs["weights"].

KL_ARGS = Namespace(tinker_kl_coef=0.1, tinker_kl_type="low_var_kl")
ADVANTAGE_LOSSES = ("importance_sampling", "ppo", "cispo", "dro")


def _k3(lp: float, ref: float) -> float:
    return torch.exp(torch.tensor(ref - lp)).item() - 1 - (ref - lp)


@pytest.mark.parametrize("name", ADVANTAGE_LOSSES)
def test_kl_term_is_zero_at_the_reference(losses, name):
    fn = losses.TINKER_LOSS_FUNCTIONS[name]
    lp = [[-1.0, -2.0], [-0.3]]
    inputs = dict(rollout_log_probs=[[-1.1, -2.1], [-0.2]], advantages=[[0.5, 0.5], [-0.4]], loss_weights=[[0.25, 0.25], [0.5]])
    without, logits = _batch(lp, [[1, 1], [1]], **inputs)
    with_ref, logits_ref = _batch(lp, [[1, 1], [1]], ref_log_probs=[torch.tensor(r) for r in lp], **inputs)
    loss_without, _ = fn(KL_ARGS, without, logits, None)
    losses.start_per_datum_outputs()
    loss_with, _ = fn(KL_ARGS, with_ref, logits_ref, None)
    outputs = losses.drain_per_datum_outputs()
    assert loss_with.item() == pytest.approx(loss_without.item())
    loss_with.backward()
    loss_without.backward()
    assert torch.allclose(logits_ref.grad, logits.grad), "the KL gradient vanishes at the reference"
    assert [o["metrics"]["kl"] for o in outputs] == [0.0, 0.0]
    assert [o["metrics"]["kl_tokens"] for o in outputs] == [2.0, 1.0]


@pytest.mark.parametrize("name", ADVANTAGE_LOSSES)
def test_kl_term_is_the_weighted_sum_of_per_token_kl(losses, name):
    """Weights carry the client's normalization; zero-weight (prompt/tool) tokens add no KL."""
    fn = losses.TINKER_LOSS_FUNCTIONS[name]
    lp, ref, w = [-1.0, -2.0, -0.5], [-1.5, -1.0, -3.0], [0.2, 0.3, 0.0]
    base = dict(rollout_log_probs=[lp], advantages=[[0.0, 0.0, 0.0]], loss_weights=[w])
    batch, logits = _batch([lp], [[1, 1, 1]], ref_log_probs=[torch.tensor(ref)], **base)
    plain, plain_logits = _batch([lp], [[1, 1, 1]], **base)
    losses.start_per_datum_outputs()
    loss, _ = fn(KL_ARGS, batch, logits, None)
    (output,) = losses.drain_per_datum_outputs()
    expected_kl = sum(wi * _k3(a, b) for a, b, wi in zip(lp, ref, w))
    assert loss.item() - fn(KL_ARGS, plain, plain_logits, None)[0].item() == pytest.approx(0.1 * expected_kl, rel=1e-5)
    assert output["metrics"]["kl"] == pytest.approx(expected_kl, rel=1e-5)
    assert output["metrics"]["kl_token_sum"] == pytest.approx(_k3(lp[0], ref[0]) + _k3(lp[1], ref[1]), rel=1e-5)
    assert output["metrics"]["kl_tokens"] == 2.0
    loss.backward()
    assert logits.grad[2].item() == 0.0, "a zero-weight token gets no KL gradient"
    if name != "dro":  # dro's divergence term has its own gradient at advantage 0
        # d/dlp of k3 = 1 - exp(ref - lp): pushes lp toward ref
        assert logits.grad[0].item() == pytest.approx(0.1 * 0.2 * (1 - torch.exp(torch.tensor(-0.5)).item()), rel=1e-5)


def test_kl_term_off_without_coef_and_refused_without_weights(losses):
    lp, ref = [-1.0], [-3.0]
    with_w = dict(rollout_log_probs=[lp], advantages=[[0.0]], loss_weights=[[1.0]], ref_log_probs=[torch.tensor(ref)])
    no_w = dict(rollout_log_probs=[lp], advantages=[[0.0]], ref_log_probs=[torch.tensor(ref)])
    no_ref = dict(rollout_log_probs=[lp], advantages=[[0.0]], loss_weights=[[1.0]])
    ppo = losses.ppo_loss_function
    assert ppo(Namespace(tinker_kl_coef=0.0), *_batch([lp], [[1]], **with_w), None)[0].item() == 0.0
    assert ppo(Namespace(), *_batch([lp], [[1]], **with_w), None)[0].item() == 0.0
    assert ppo(KL_ARGS, *_batch([lp], [[1]], **no_ref), None)[0].item() == 0.0, "no reference pass: no term"
    assert ppo(KL_ARGS, *_batch([lp], [[1]], **with_w), None)[0].item() > 0.0
    with pytest.raises(ValueError, match="weights"):
        ppo(KL_ARGS, *_batch([lp], [[1]], **no_w), None)


def test_cross_entropy_takes_no_kl_term(losses):
    batch, logits = _batch([[-1.0]], [[1]], loss_weights=[[1.0]], ref_log_probs=[torch.tensor([-3.0])])
    assert losses.cross_entropy_loss_function(KL_ARGS, batch, logits, None)[0].item() == pytest.approx(1.0)


def test_pad_rows_are_inert_with_the_kl_term(losses):
    for name in ADVANTAGE_LOSSES:
        batch, logits = _batch(
            [[-1.0, -2.0], [-9.0]],
            [[1, 1], [0]],
            loss_weights=[[0.5, 0.5], [0.0]],
            rollout_log_probs=[[-1.2, -2.2], [0.0]],
            advantages=[[0.5, 0.5], [0.0]],
            ref_log_probs=[torch.tensor([-1.5, -1.0]), torch.tensor([-1.0])],
        )
        losses.start_per_datum_outputs()
        loss, _ = losses.TINKER_LOSS_FUNCTIONS[name](KL_ARGS, batch, logits, None)
        outputs = losses.drain_per_datum_outputs()
        loss.backward()
        assert logits.grad[2].item() == 0.0, name
        assert outputs[1]["metrics"] == {"kl": 0.0, "kl_token_sum": 0.0, "kl_tokens": 0.0}, name


def test_kl_term_extreme_ratios_follow_miles_clamps(losses):
    """low_var_kl clamps the log-ratio and the per-token KL (at 10) like miles; non-finite refs add nothing."""
    batch, logits = _batch(
        [[-0.1, -0.1]], [[1, 1]], loss_weights=[[1.0, 1.0]], rollout_log_probs=[[-0.1, -0.1]], advantages=[[0.0, 0.0]],
        ref_log_probs=[torch.tensor([-60.0, float("nan")])],
    )
    losses.start_per_datum_outputs()
    loss, _ = losses.ppo_loss_function(KL_ARGS, batch, logits, None)
    (output,) = losses.drain_per_datum_outputs()
    assert torch.isfinite(loss)
    # token 0: log-ratio -59.9 clamps to -20 -> exp(-20) + 19 > 10 -> 10; token 1: nan -> 0
    assert output["metrics"]["kl"] == pytest.approx(10.0)
    assert loss.item() == pytest.approx(1.0)


def test_kl_term_reaches_custom_losses(losses, monkeypatch):
    module = types.ModuleType("kl_custom_loss_probe")

    def zero_loss(*, logprobs, sampling_logprobs, advantages, loss_mask, config):
        return logprobs * 0, {"probe": 1.0}

    module.zero_loss = zero_loss
    monkeypatch.setitem(sys.modules, module.__name__, module)
    args = Namespace(tinker_kl_coef=0.5, tinker_kl_type="low_var_kl", tinker_custom_loss=["zero=kl_custom_loss_probe:zero_loss"])
    fn = losses.get_tinker_loss_function(args, "zero")
    lp, ref = [-1.0, -2.0], [-1.5, -1.0]
    batch, logits = _batch([lp], [[1, 1]], loss_weights=[[0.5, 0.5]], rollout_log_probs=[lp], advantages=[[1.0, 1.0]],
                           ref_log_probs=[torch.tensor(ref)])
    losses.start_per_datum_outputs()
    loss, _ = fn(args, batch, logits, None)
    (output,) = losses.drain_per_datum_outputs()
    expected = 0.5 * sum(_k3(a, b) for a, b in zip(lp, ref))
    assert loss.item() == pytest.approx(0.5 * expected, rel=1e-5)
    assert output["metrics"]["probe"] == 1.0 and output["metrics"]["kl"] == pytest.approx(expected, rel=1e-5)


def test_kl_and_ppo_match_miles_policy_loss_on_synthetic_tensors(losses, monkeypatch):
    """MSL's miles trainer: --advantage-estimator grpo --disable-rewards-normalization --use-rollout-logprobs
    --eps-clip 0.2 --eps-clip-high 0.28 --use-kl-loss --kl-loss-coef 0.01 --kl-loss-type low_var_kl, i.e.
    loss = sum_of_sample_mean(ppo_clip) + 0.01 * sum_of_sample_mean(low_var_kl). A Tinker client that sends
    advantages A_i / n_i and weights 1 / n_i on each datum's n_i response tokens gets the same loss and gradient."""
    from types import SimpleNamespace

    import miles.backends.training_utils.cp_utils as cp_utils
    from miles.backends.training_utils.loss_hub.math_utils import compute_approx_kl, compute_policy_loss

    monkeypatch.setattr(cp_utils, "get_parallel_state", lambda: SimpleNamespace(cp=SimpleNamespace(size=1)))
    gen = torch.Generator().manual_seed(0)
    lengths, adv = [5, 3, 7], [0.8, -0.5, 0.3]
    masks = [torch.tensor([0, 1, 1, 1, 1]), torch.tensor([1, 1, 1]), torch.tensor([1, 1, 0, 1, 1, 1, 1])]
    current = [-torch.rand(n, generator=gen) * 3 for n in lengths]
    rollout = [lp + 0.2 * torch.randn(n, generator=gen) for lp, n in zip(current, lengths)]
    ref = [lp + 0.5 * torch.randn(n, generator=gen) for lp, n in zip(current, lengths)]

    # miles (policy_loss_function's arithmetic): per-datum token means over the loss mask, summed
    miles_lp = torch.cat(current).clone().requires_grad_(True)
    sum_of_sample_mean = cp_utils.get_sum_of_sample_mean(lengths, lengths, masks, qkv_format="thd")
    ppo_kl = torch.cat(rollout) - miles_lp
    advantages = torch.cat([torch.full((n,), a) for n, a in zip(lengths, adv)])
    pg, _ = compute_policy_loss(ppo_kl, advantages, 0.2, 0.28)
    kl = compute_approx_kl(miles_lp, torch.cat(ref), kl_loss_type="low_var_kl")
    miles_loss = sum_of_sample_mean(pg) + 0.01 * sum_of_sample_mean(kl)
    miles_loss.backward()

    # Tinker: the normalization rides on the advantages and the weights
    norm = [m.float() / m.sum() for m in masks]
    batch, logits = _batch(
        [lp.tolist() for lp in current],
        [[1] * n for n in lengths],
        rollout_log_probs=[r.tolist() for r in rollout],
        advantages=[(a * w).tolist() for a, w in zip(adv, norm)],
        loss_weights=[w.tolist() for w in norm],
        ref_log_probs=ref,
        loss_fn_config={"clip_low_threshold": 0.8, "clip_high_threshold": 1.28},
    )
    args = Namespace(tinker_kl_coef=0.01, tinker_kl_type="low_var_kl")
    loss, _ = losses.ppo_loss_function(args, batch, logits, None)
    loss.backward()
    assert loss.item() == pytest.approx(miles_loss.item(), rel=1e-5)
    assert torch.allclose(logits.grad, miles_lp.grad, atol=1e-6)


def test_per_experiment_normalization_matches_miles_rollout_means(losses, monkeypatch):
    """MSL's trainer: each segment is a sample whose rollout_id is its experiment; miles divides each sample's
    token sum by its experiment's loss-mask total over the batch (rollout_mask_sums) and the batch by the global
    batch size G (loss.py), for the PPO term and the KL term alike. A Tinker client that sends, on each datum,
    weights w_t = mask_t / (G * N_experiment) and advantages A * w_t gets the same loss and gradient: the
    frontend's per-experiment normalization (MSL src/platoon_spool, SPOOL_LOSS_NORM=experiment)."""
    from types import SimpleNamespace

    import miles.backends.training_utils.cp_utils as cp_utils
    from miles.backends.training_utils.loss_hub.math_utils import compute_approx_kl, compute_policy_loss

    monkeypatch.setattr(cp_utils, "get_parallel_state", lambda: SimpleNamespace(cp=SimpleNamespace(size=1)))
    gen = torch.Generator().manual_seed(1)
    # five segments of three experiments (experiment 0 split into three segments by the condenser)
    experiment = [0, 0, 1, 0, 2]
    lengths = [6, 4, 9, 3, 5]
    adv_of = {0: 0.7, 1: -0.4, 2: 0.2}
    masks = [(torch.rand(n, generator=gen) > 0.3).long() for n in lengths]
    masks[3] = torch.zeros(3, dtype=torch.long)
    masks[3][1] = 1
    G = 8  # the global batch size: a constant divisor of the whole batch
    n_exp = {e: sum(int(m.sum()) for m, x in zip(masks, experiment) if x == e) for e in set(experiment)}
    denominators = [torch.tensor(float(n_exp[e])) for e in experiment]
    current = [-torch.rand(n, generator=gen) * 3 for n in lengths]
    rollout = [lp + 0.2 * torch.randn(n, generator=gen) for lp, n in zip(current, lengths)]
    ref = [lp + 0.5 * torch.randn(n, generator=gen) for lp, n in zip(current, lengths)]

    miles_lp = torch.cat(current).clone().requires_grad_(True)
    reducer = cp_utils.get_sum_of_sample_mean(lengths, lengths, masks, qkv_format="thd", denominators=denominators)
    advantages = torch.cat([torch.full((n,), adv_of[e]) for n, e in zip(lengths, experiment)])
    pg, _ = compute_policy_loss(torch.cat(rollout) - miles_lp, advantages, 0.2, 0.28)
    kl = compute_approx_kl(miles_lp, torch.cat(ref), kl_loss_type="low_var_kl")
    miles_loss = (reducer(pg) + 0.01 * reducer(kl)) / G
    miles_loss.backward()

    weights = [m.float() / (G * n_exp[e]) for m, e in zip(masks, experiment)]
    batch, logits = _batch(
        [lp.tolist() for lp in current],
        [[1] * n for n in lengths],
        rollout_log_probs=[r.tolist() for r in rollout],
        advantages=[(adv_of[e] * w).tolist() for e, w in zip(experiment, weights)],
        loss_weights=[w.tolist() for w in weights],
        ref_log_probs=ref,
        loss_fn_config={"clip_low_threshold": 0.8, "clip_high_threshold": 1.28},
    )
    loss, _ = losses.ppo_loss_function(Namespace(tinker_kl_coef=0.01, tinker_kl_type="low_var_kl"), batch, logits, None)
    loss.backward()
    assert loss.item() == pytest.approx(miles_loss.item(), rel=1e-5)
    assert torch.allclose(logits.grad, miles_lp.grad, atol=1e-7)
