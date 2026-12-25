"""JSON decoding validates datum inputs and renders SDK result shapes."""

import numpy as np
import pyrage
import pytest
from cryptography.hazmat.primitives.asymmetric import ed25519
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from tests.fast.tinker.harness import make_config

from miles.tinker.core.input_validation import validate_batch_payload
from miles.tinker.core.model_queue import PendingRequest
from miles.tinker.core.types import Command, CommandOp, UserInputError
from miles.tinker.server.encoding import (
    assert_installed_sdk_version,
    build_datum,
    decode_command,
    decode_sample_request,
    render_result,
    tensor_data_to_list,
    validate_create_model,
)
from tinker import types as tinker_types


def test_the_installed_sdk_is_the_pinned_one():
    assert_installed_sdk_version()


def _datum(tokens: list[int], **extra_inputs) -> dict:
    return {
        "model_input": {"chunks": [{"type": "encoded_text", "tokens": tokens[:-1]}]},
        "loss_fn_inputs": {"target_tokens": tokens[1:], **extra_inputs},
    }


class TestDecodeForwardBackward:
    def _decode(self, datum, forward_only=False):
        payload = {
            "model_id": "model",
            "seq_id": 1,
            "forward_only": forward_only,
            "forward_backward_input": {"data": [datum], "loss_fn": "cross_entropy"},
        }
        return decode_command("forward_backward", payload)

    def test_a_shifted_datum_becomes_one_datum(self):
        op, decoded = self._decode(_datum([1, 2, 3, 4], weights=[1.0, 1.0, 1.0]))
        assert op == "forward_backward"
        assert decoded["datums"] == [
            {"tokens": [1, 2, 3, 4], "target_len": 3, "target_tokens": [2, 3, 4], "weights": [1.0, 1.0, 1.0]}
        ]

    def test_forward_only_selects_the_op(self):
        op, _ = self._decode(_datum([1, 2, 3]), forward_only=True)
        assert op == "forward_only"

    def test_a_length_mismatch_is_rejected(self):
        datum = _datum([1, 2, 3])
        datum["loss_fn_inputs"]["target_tokens"] = [2]
        _, decoded = self._decode(datum)
        assert "length" in decoded["validation_error"]

    def test_explicit_targets_pass_through(self):
        """rl_loop pads the prompt region with dummy zero targets; labels need not be the shifted sequence."""
        datum = _datum([1, 2, 3])
        datum["loss_fn_inputs"]["target_tokens"] = [0, 9]
        _, decoded = self._decode(datum)
        assert decoded["datums"][0]["tokens"] == [1, 2, 9]
        assert decoded["datums"][0]["target_tokens"] == [0, 9]


def test_build_datum_maps_the_wire_input_names():
    datum = build_datum([1, 2], {"target_tokens": [2, 3], "logprobs": [0.5, 0.5], "advantages": [1.0, -1.0]}, 0)
    assert datum["sampling_logprobs"] == [0.5, 0.5]
    assert datum["advantages"] == [1.0, -1.0]


class TestAdamParams:
    def test_defaults_fill_missing_keys(self):
        _, decoded = decode_command(
            "optim_step", {"model_id": "m", "seq_id": 1, "adam_params": {"learning_rate": 3e-4}}
        )
        assert decoded["adam_params"]["learning_rate"] == 3e-4
        assert set(decoded["adam_params"]) == set(tinker_types.AdamParams().model_dump())

    def test_unknown_keys_are_rejected(self):
        """The SDK's AdamParams model is the contract; a key it lacks must not be silently dropped."""
        _, decoded = decode_command("optim_step", {"model_id": "m", "seq_id": 1, "adam_params": {"momentum": 0.9}})
        assert "momentum" in decoded["validation_error"]

    @pytest.mark.parametrize(
        "params",
        [{"optimizer_params": {"type": "dimuon", "learning_rate": 1e-3}}, {"adam_params": {"type": "dimuon"}}],
        ids=["optimizer_params", "typed_adam_params"],
    )
    def test_a_non_adam_step_is_rejected(self, params):
        _, decoded = decode_command("optim_step", {"model_id": "m", "seq_id": 1, **params})
        assert "this gateway serves only plain Adam (AdamParams)" in decoded["validation_error"]

    def test_the_optim_params_alias_is_read(self):
        payload = {"model_id": "m", "seq_id": 1, "optim_params": {"learning_rate": 3e-4}}
        _, decoded = decode_command("optim_step", payload)
        assert decoded["adam_params"]["learning_rate"] == 3e-4


@pytest.mark.parametrize(
    "optimizer_config", [{"type": "dimuon"}, {"type": "adamw", "extra": 1}], ids=["dimuon", "adamw_with_extras"]
)
def test_a_non_adam_model_is_rejected(optimizer_config):
    payload = {"base_model": "base", "session_id": "s", "model_seq_id": 0, "optimizer_config": optimizer_config}
    with pytest.raises(UserInputError, match=r"serves only plain Adam \(AdamOptimizerConfig\)"):
        validate_create_model(payload)


def test_load_state_rejects_an_optimizer_config():
    """optimizer_config on load_weights only configures create-via-load, which this gateway does not serve."""
    payload = {"model_id": "m", "seq_id": 1, "path": "tinker://x/weights/y", "optimizer": False}
    _, decoded = decode_command("load_state", payload | {"optimizer_config": {"type": "adamw"}})
    assert "does not create models via load_weights" in decoded["validation_error"]


def test_lax_wire_values_are_read_as_the_sdk_parses_them():
    """The SDK models accept "false" for a bool; reading the raw payload would treat it as true."""
    _, saved = decode_command("save_state", {"model_id": "m", "seq_id": 1, "path": "ck", "overwrite": "false"})
    assert saved["overwrite"] is False
    payload = {"model_id": "m", "seq_id": 1, "path": "tinker://x/weights/y", "optimizer": "false"}
    _, loaded = decode_command("load_state", payload)
    assert loaded["optimizer"] is False
    sample = {"prompt": {"chunks": [{"type": "encoded_text", "tokens": [1, 2]}]}, "sampling_params": {"max_tokens": 1}}
    assert decode_sample_request(sample | {"prompt_logprobs": "false"})["prompt_logprobs"] is False
    lax_params = {"max_tokens": 1, "temperature": "0.5", "top_k": "5", "bogus": 1}
    params = decode_sample_request(sample | {"sampling_params": lax_params})["sampling_params"]
    assert (params["temperature"], params["top_k"], "bogus" in params) == (0.5, 5, False)


def test_an_off_model_key_is_rejected():
    _, decoded = decode_command("save_state", {"model_id": "m", "seq_id": 1, "bogus": 1})
    assert "bogus" in decoded["validation_error"]


class TestTensorData:
    def test_dense_tensor_data(self):
        assert tensor_data_to_list({"data": [1.0, 2.0], "shape": [2]}) == [1.0, 2.0]

    def test_csr_expands_to_dense(self):
        sparse = {"shape": [4], "sparse_crow_indices": [0, 2], "sparse_col_indices": [1, 3], "data": [5.0, 7.0]}
        assert tensor_data_to_list(sparse) == [0, 5.0, 0, 7.0]


def test_the_sdk_sample_body_decodes():
    """The SDK sends every sampling option explicitly at its default."""
    request = tinker_types.SampleRequest(
        prompt=tinker_types.ModelInput.from_ints([1, 2]),
        sampling_params=tinker_types.SamplingParams(max_tokens=1),
        record_stability_info=False,
    )
    payload = request.model_dump(exclude_none=True, mode="json")
    assert {"topk_sample_logprobs", "prompt_alt_tokens_k", "record_stability_info"} <= set(payload)
    assert decode_sample_request(payload)["prompt_tokens"] == [1, 2]


def test_decode_sample_request_defaults():
    decoded = decode_sample_request(
        {"prompt": {"chunks": [{"type": "encoded_text", "tokens": [1, 2]}]}, "sampling_params": {"max_tokens": 1}}
    )
    assert decoded["num_samples"] == 1
    assert decoded["prompt_tokens"] == [1, 2]
    assert decoded["topk_prompt_logprobs"] == 0


@pytest.mark.parametrize(
    "option",
    [
        {"topk_sample_logprobs": 2},
        {"target_prompt_logprobs": {"data": [3], "dtype": "int64", "shape": [1, 1]}},
        {"prompt_alt_tokens_k": 2},
        {"prompt_logprobs_last_n": 1, "prompt_logprobs": True},
        {"record_stability_info": True},
    ],
    ids=lambda option: next(iter(option)),
)
def test_unsupported_sample_options_are_rejected(option):
    payload = {
        "prompt": {"chunks": [{"type": "encoded_text", "tokens": [1, 2]}]},
        "sampling_params": {"max_tokens": 1},
    }
    with pytest.raises(UserInputError, match=f"{next(iter(option))} is not supported"):
        decode_sample_request(payload | option)


class TestRenderResult:
    def test_forward_backward_renders_per_datum_records(self):
        rendered = render_result({"op": "forward_backward", "outputs": [{"loss": 2.0, "logprobs": [0.1, 0.2]}]})
        assert rendered["loss_fn_output_type"] == "ArrayRecord"
        assert rendered["metrics"] == {"loss:sum": 2.0, "num_tokens:sum": 2.0, "num_datums:sum": 1.0}
        assert rendered["loss_fn_outputs"][0]["logprobs"] == {"dtype": "float32", "shape": [2], "data": [0.1, 0.2]}


_RECIPIENT = str(pyrage.x25519.Identity.generate().to_public())
_SSH_RECIPIENT = (
    ed25519.Ed25519PrivateKey.generate().public_key().public_bytes(Encoding.OpenSSH, PublicFormat.OpenSSH).decode()
)


@pytest.mark.parametrize(
    "recipients,error",
    [
        (["ssh-ed25519 AAA"], "not an age recipient"),
        (["age1notbech32"], "not an age recipient"),
        ([_RECIPIENT] * 11, "at most 10"),
    ],
)
def test_bad_age_recipients_are_refused_at_decode(recipients, error):
    payload = {"model_id": "m", "seq_id": 1, "path": "export", "age_encryption_recipients": recipients}
    _, decoded = decode_command("save_weights_external", payload)
    assert error in decoded["validation_error"]
    accepted = [_RECIPIENT] * 9 + [_SSH_RECIPIENT]
    _, decoded = decode_command("save_weights_external", payload | {"age_encryption_recipients": accepted})
    assert "validation_error" not in decoded and decoded["age_encryption_recipients"] == accepted


def test_hl_gauss_uses_targets_only_for_training(tmp_path):
    cfg = make_config(tmp_path, model_role="critic", critic_num_bins=101, train_mode="full", n_slots=1)
    options = {"critic_loss": "hl_gauss", "vmin": -0.1, "vmax": 1.1}
    row = build_datum([1, 2], {"target_tokens": [2, 3]}, 0)
    labeled = dict(row, weights=[0.0, 1.0], returns=[-2.0, 0.25])

    def validate(op, datum, **changes):
        payload = dict(datums=[datum], loss_fn="ppo", loss_fn_config=options | changes)
        validate_batch_payload(op, payload, cfg)

    validate(CommandOp.FORWARD_ONLY, row)
    with pytest.raises(UserInputError, match="does not read"):
        validate(CommandOp.FORWARD_ONLY, labeled)

    op = CommandOp.FORWARD_BACKWARD
    validate(op, labeled, sigma=0.01)
    invalid = [dict(sigma=0), dict(sigma=float("nan")), dict(vmin=2), dict(value_clip=0.2), dict(critic_loss="bce")]
    for change in invalid:
        with pytest.raises(UserInputError):
            validate(op, labeled, **change)
    for datum in (row, dict(labeled, returns=[0, 2])):
        with pytest.raises(UserInputError):
            validate(op, datum)


def test_lm_critic_validates_prediction_tokens(tmp_path):
    cfg = make_config(tmp_path, model_role="critic", critic_head="lm", train_mode="full", n_slots=1)
    row = build_datum([1, 2], {"target_tokens": [2, 3]}, 0)
    options = dict(critic_loss="bce", negative_token_id=0, positive_token_id=16.0)
    payload = dict(datums=[row], loss_fn="ppo", loss_fn_config=options)
    validate_batch_payload(CommandOp.FORWARD_ONLY, payload, cfg)
    for invalid in (0, -1, True, 0.5, "16", float("nan"), cfg.vocab_size):
        with pytest.raises(UserInputError):
            bad = dict(options, positive_token_id=invalid)
            validate_batch_payload(CommandOp.FORWARD_ONLY, dict(payload, loss_fn_config=bad), cfg)
    for invalid in ({"critic_loss": "bce"}, dict(options, critic_loss="mse"), dict(options, value_clip=0.2)):
        with pytest.raises(UserInputError):
            validate_batch_payload(CommandOp.FORWARD_ONLY, dict(payload, loss_fn_config=invalid), cfg)
    with pytest.raises(UserInputError):
        validate_batch_payload(CommandOp.FORWARD_ONLY, payload, make_config(tmp_path, model_role="critic"))


def test_critic_schema_and_packing(tmp_path):
    cfg = make_config(tmp_path, train_mode="full", model_role="critic", n_slots=1)
    op = CommandOp.FORWARD_BACKWARD
    inputs = dict(target_tokens=[1, 2], weights=[0.0, 1.0], returns=[1.0, 1.0])
    plain = build_datum([0, 1], inputs, 0)
    old = build_datum([0, 1], dict(inputs, values=[0.0, 0.0]), 1)
    assert plain["returns"].dtype == np.float32 and plain["returns"].flags.c_contiguous

    def validate(rows, config=None):
        payload = dict(datums=rows, loss_fn="ppo", loss_fn_config=config)
        validate_batch_payload(op, payload, cfg)
        return PendingRequest(Command("test", 1, op, payload, "r", 1), rows).pack_key()

    assert validate([old]) != validate([plain])
    bce = {"critic_loss": "bce"}
    assert validate([plain], bce) != validate([plain])
    with pytest.raises(UserInputError, match="critic_loss"):
        validate([plain], {"critic_loss": "unknown"})
    with pytest.raises(UserInputError, match="num-bins"):
        validate([plain], {"critic_loss": "hl_gauss", "vmin": -0.1, "vmax": 1.1})
    with pytest.raises(UserInputError, match="value_clip"):
        validate([old], bce)
    with pytest.raises(UserInputError, match="value_clip"):
        validate([plain], dict(bce, value_clip=0.1))
    for target in (-0.1, 1.1):
        with pytest.raises(UserInputError, match="BCE returns"):
            validate([dict(plain, returns=[0.0, target])], bce)
    for mixed in ([old, plain], [plain, old]):
        with pytest.raises(UserInputError, match="datum 1.*values"):
            validate(mixed)
    with pytest.raises(UserInputError, match="value_clip"):
        validate([plain], {"value_clip": 0.1})
    for radius in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(UserInputError, match="value_clip"):
            validate([old], {"value_clip": radius})
    with pytest.raises(UserInputError, match="returns"):
        validate([dict(plain, returns=[0.0])])
    with pytest.raises(UserInputError, match="export"):
        validate_batch_payload(CommandOp.SAVE_WEIGHTS_FOR_SAMPLER, {}, cfg)
    rendered = render_result({"op": "forward_only", "outputs": [{"loss": 0.0, "values": old["values"]}]})
    assert rendered["loss_fn_outputs"][0]["values"]["data"] == [0.0, 0.0]


@pytest.mark.parametrize(
    "field,bad", [("weights", -1.0), ("returns", 1.0e100), ("values", float("nan")), ("returns", "bad")]
)
def test_invalid_critic_inputs_are_rejected_before_dispatch(field, bad):
    inputs = dict(target_tokens=[1], weights=[1.0], returns=[1.0])
    inputs[field] = [bad]
    with pytest.raises(UserInputError, match=f"datum 2: {field}"):
        build_datum([0], inputs, 2)
