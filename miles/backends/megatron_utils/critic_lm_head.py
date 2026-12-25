"""Two-label BCE on the original Megatron output weights, with tensor parallel size one."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch
import torch.nn.functional as F

from miles.backends.training_utils.loss.hub import fused_lm_head

_labels: ContextVar[torch.Tensor] = ContextVar("critic_prediction_token_ids")


@contextmanager
def prediction_labels(rollout_data):
    """One validated label pair for the whole work unit, including backward recomputation."""
    options = rollout_data["loss_fn_config"]
    ids = [int(options["negative_token_id"]), int(options["positive_token_id"])]
    token = _labels.set(torch.tensor(ids, dtype=torch.long, device=rollout_data["tokens"][0].device))
    try:
        yield
    finally:
        _labels.reset(token)


def install(text_model):
    """Keep the original module and parameter names for Bridge, DDP and checkpoint loading."""
    head = text_model.output_layer
    if fused_lm_head.output_transform(head, model=text_model) != fused_lm_head.IDENTITY or getattr(
        text_model.config, "use_mup", False
    ):
        raise ValueError("The LM critic requires a plain bias-free linear output head")

    def project(input_, weight=None, runtime_gather_output=None):
        # Megatron supplies the embedding table as weight when the output layer is tied.
        table = head.weight if weight is None else weight
        # Keep the output gradient sparse until it joins the embedding or DDP gradient.
        negative, positive = F.embedding(_labels.get(), table, sparse=True).unbind()
        return F.linear(input_, (positive - negative).unsqueeze(0)).float(), None

    head.forward = project
