"""--tinker-kl-coef on mainline's CP-aware Tinker losses (port of msl-kl 9c9bd0d39): the KL term to the starting
weights, reduced by the datum's loss_fn_inputs weights like the policy-gradient term."""

from types import SimpleNamespace

import pytest
import torch

from miles.backends.training_utils.loss.hub import tinker_losses as tl
from miles.backends.training_utils.loss.hub.math_utils import compute_approx_kl
from miles.backends.training_utils.parallel import GroupInfo, ParallelState, set_parallel_state


@pytest.fixture(autouse=True)
def _trivial_parallel_state() -> None:
    trivial = GroupInfo(rank=0, size=1, group=None)
    set_parallel_state(ParallelState(intra_dp=trivial, intra_dp_cp=trivial, cp=trivial, tp=trivial, pp=trivial,
                                     ep=trivial, etp=trivial, indep_dp=trivial))


def _args(coef=0.01, kl_type="low_var_kl"):
    return SimpleNamespace(tinker_kl_coef=coef, tinker_kl_type=kl_type, qkv_format="thd")


def _batch(resp=(4, 3), prompt=(2, 5), weights=None, ref=None, masks=None):
    torch.manual_seed(0)
    total = [p + r for p, r in zip(prompt, resp)]
    return {
        "total_lengths": total,
        "response_lengths": list(resp),
        "loss_masks": masks if masks is not None else [[1] * r for r in resp],
        "loss_weights": weights if weights is not None else [[1.0 / r] * r for r in resp],
        "ref_log_probs": ref if ref is not None else [-torch.rand(r) for r in resp],
        "rollout_log_probs": [-torch.rand(r) for r in resp],
        "advantages": [[0.5] * resp[0], [-1.0] * resp[1]],
        "sample_indices": list(range(len(resp))),
    }


def test_zero_at_the_reference_value_and_gradient():
    b = _batch()
    lps = [ref.clone().requires_grad_(True) for ref in b["ref_log_probs"]]
    zero = [lp.sum() * 0 for lp in lps]
    out, metrics = tl._kl_to_reference(_args(), b, lps, zero)
    total = torch.stack(out).sum()
    total.backward()
    assert total.item() == pytest.approx(0.0, abs=1e-7)
    assert all(lp.grad.abs().max().item() < 1e-6 for lp in lps)
    assert all(m["kl"].item() == pytest.approx(0.0, abs=1e-7) for m in metrics)


@pytest.mark.parametrize("kl_type", ["k1", "k2", "k3", "low_var_kl"])
def test_equals_weighted_per_token_kl(kl_type):
    b = _batch(weights=[[0.0, 0.25, 0.25, 0.5], [0.0, 0.0, 1.0]])
    lps = [-torch.rand(4), -torch.rand(3)]
    base = [torch.tensor(1.0), torch.tensor(2.0)]
    out, metrics = tl._kl_to_reference(_args(0.1, kl_type), b, lps, base)
    for i, (lp, ref, w) in enumerate(zip(lps, b["ref_log_probs"], b["loss_weights"])):
        kl = compute_approx_kl(lp, ref, kl_loss_type=kl_type)
        want = (torch.tensor(w) * kl).sum()
        assert out[i].item() == pytest.approx(base[i].item() + 0.1 * want.item(), rel=1e-5)
        assert metrics[i]["kl"].item() == pytest.approx(want.item(), rel=1e-5)
        trained = torch.tensor(w) != 0
        assert metrics[i]["kl_tokens"].item() == trained.sum().item()
        assert metrics[i]["kl_token_sum"].item() == pytest.approx(kl[trained].sum().item(), rel=1e-5)


def test_padding_datum_and_disabled_and_missing_weights():
    b = _batch(masks=[[1, 1, 1, 1], [0, 0, 0]])           # datum 1 is DP padding
    lps = [-torch.rand(4), -torch.rand(3)]
    out, metrics = tl._kl_to_reference(_args(), b, lps, [torch.tensor(0.0), torch.tensor(0.0)])
    assert out[1].item() == 0.0 and metrics[1]["kl_tokens"].item() == 0
    same, none = tl._kl_to_reference(_args(coef=0.0), b, lps, [torch.tensor(3.0), torch.tensor(4.0)])
    assert [x.item() for x in same] == [3.0, 4.0] and none is None
    no_ref = dict(b, ref_log_probs=None)
    assert tl._kl_to_reference(_args(), no_ref, lps, [torch.tensor(1.0)] * 2)[1] is None
    with pytest.raises(ValueError, match="weights"):
        tl._kl_to_reference(_args(), dict(b, loss_weights=None), lps, [torch.tensor(1.0)] * 2)


def test_merges_existing_metrics():
    b = _batch()
    lps = [-torch.rand(4), -torch.rand(3)]
    _, metrics = tl._kl_to_reference(_args(), b, lps, [torch.tensor(0.0)] * 2,
                                     [{"x": torch.tensor(1.0)}, {"x": torch.tensor(2.0)}])
    assert sorted(metrics[0]) == ["kl", "kl_token_sum", "kl_tokens", "x"] and metrics[1]["x"].item() == 2.0


def test_ppo_plus_kl_equals_ppo_plus_coef_times_weighted_kl(monkeypatch):
    """ppo_loss_function with the KL term = ppo without it + coef * sum_t w_t KL_t (miles' loss rule)."""
    b = _batch()
    lps = [(-torch.rand(4)).requires_grad_(True), (-torch.rand(3)).requires_grad_(True)]
    monkeypatch.setattr(tl, "_target_logprobs", lambda args, batch, logits: lps)
    logits = torch.zeros(1, 14, 8, requires_grad=True)
    plain, _ = tl.ppo_loss_function(_args(coef=0.0), dict(b), logits, lambda x: x)
    with_kl, out = tl.ppo_loss_function(_args(coef=0.05), dict(b), logits, lambda x: x)
    weighted = sum((torch.tensor(w) * compute_approx_kl(lp, ref, kl_loss_type="low_var_kl")).sum()
                   for lp, ref, w in zip(lps, b["ref_log_probs"], b["loss_weights"]))
    assert with_kl.item() == pytest.approx(plain.item() + 0.05 * weighted.item(), rel=1e-5)
    assert all("kl" in d["metrics"] for d in out["per_datum"])


def test_cross_entropy_has_no_kl(monkeypatch):
    b = _batch()
    lps = [-torch.rand(4), -torch.rand(3)]
    monkeypatch.setattr(tl, "_target_logprobs", lambda args, batch, logits: lps)
    loss, out = tl.cross_entropy_loss_function(_args(coef=1.0), dict(b), torch.zeros(1, 14, 8), lambda x: x)
    assert all("metrics" not in d for d in out["per_datum"])


def test_kl_flags_validated():
    from miles.tinker.arguments import validate_tinker_args
    args = SimpleNamespace(tinker_kl_coef=0.01, tinker_kl_type="low_var_kl", tinker_train_mode="lora",
                           train_backend="megatron", save=None, save_hf=None, tinker_checkpoint_root="/x")
    with pytest.raises(AssertionError, match="full"):
        validate_tinker_args(args)


def test_gateway_accepts_and_requires_weights_with_kl(tmp_path):
    from miles.tinker.core.input_validation import validate_batch_payload
    from miles.tinker.core.types import CommandOp, UserInputError
    from tests.fast.tinker.harness import make_config

    def payload(loss_fn, with_weights):
        d = {"tokens": [1, 2, 3, 4], "target_tokens": [2, 3, 4], "target_len": 3,
             "sampling_logprobs": [-0.1] * 3, "advantages": [1.0] * 3}
        if with_weights:
            d["weights"] = [1.0 / 3] * 3
        return {"loss_fn": loss_fn, "datums": [d]}

    op = CommandOp.FORWARD_BACKWARD
    with_kl, no_kl = make_config(tmp_path, kl_coef=0.01), make_config(tmp_path)
    validate_batch_payload(op, payload("ppo", True), with_kl)               # read
    with pytest.raises(UserInputError, match="needs loss_fn_inputs"):      # required: the KL reduces by them
        validate_batch_payload(op, payload("ppo", False), with_kl)
    validate_batch_payload(op, payload("ppo", False), no_kl)
    with pytest.raises(UserInputError, match="does not read"):             # mainline's rule without the KL
        validate_batch_payload(op, payload("ppo", True), no_kl)


def test_kl_metrics_reach_the_client_as_sums():
    """tinker 0.40's SDK splits every metric key as name:reduction when it combines chunked forward_backward results."""
    from miles.tinker.server.encoding import forward_backward_metrics
    outputs = [{"loss": 1.0, "logprobs": [0.0] * 3, "metrics": {"kl": 0.2, "kl_token_sum": 0.6, "kl_tokens": 3.0}},
               {"loss": 2.0, "logprobs": [0.0] * 2, "metrics": {"kl": 0.1, "kl_token_sum": 0.2, "kl_tokens": 2.0}}]
    m = forward_backward_metrics(outputs)
    assert all(":" in k for k in m)
    assert m["kl:sum"] == pytest.approx(0.3) and m["kl_tokens:sum"] == 5.0 and m["kl_token_sum:sum"] == pytest.approx(0.8)
