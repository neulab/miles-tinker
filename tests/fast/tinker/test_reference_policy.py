"""The trainer-side KL reference (full/reference.py): the starting weights are
parked once, swapped in only for the scoring pass, and the live weights always
come back -- re-parked only after they change."""

import pytest
import torch

from miles.backends.megatron_utils.full.reference import ReferencePolicy


class FakeBackuper:
    """A one-tensor 'model' whose weights are copied to and from named tags."""

    def __init__(self, value: float) -> None:
        self.weight = torch.tensor([value])
        self.tags: dict[str, torch.Tensor] = {}
        self.calls: list[str] = []

    @property
    def backup_tags(self):
        return list(self.tags)

    def backup(self, tag: str) -> None:
        self.calls.append(f"backup:{tag}")
        self.tags[tag] = self.weight.clone()

    def restore(self, tag: str) -> None:
        self.calls.append(f"restore:{tag}")
        self.weight.copy_(self.tags[tag])


def test_reference_scores_with_the_starting_weights_and_restores_the_live_ones():
    model = FakeBackuper(1.0)
    active = []
    reference = ReferencePolicy(model, set_active_tag=active.append)
    model.weight.fill_(2.0)  # an optimizer step
    reference.weights_changed()

    seen = reference.score(lambda: model.weight.item())

    assert seen == 1.0, "scored with the starting weights"
    assert model.weight.item() == 2.0, "live weights restored"
    assert active == ["ref", "actor"]


def test_live_weights_are_reparked_only_after_they_change():
    model = FakeBackuper(1.0)
    reference = ReferencePolicy(model)
    reference.score(lambda: None)
    reference.score(lambda: None)
    assert model.calls.count("backup:actor") == 1, "same optim window: one park"
    model.weight.fill_(3.0)
    reference.weights_changed()
    reference.score(lambda: None)
    assert model.calls.count("backup:actor") == 2
    assert model.weight.item() == 3.0
    assert model.calls.count("backup:ref") == 1, "the reference is never re-taken"


def test_live_weights_come_back_when_scoring_fails():
    model = FakeBackuper(1.0)
    reference = ReferencePolicy(model)
    model.weight.fill_(5.0)
    reference.weights_changed()

    def boom():
        raise RuntimeError("forward failed")

    with pytest.raises(RuntimeError):
        reference.score(boom)
    assert model.weight.item() == 5.0


def test_window_metrics_count_passes_and_reset():
    reference = ReferencePolicy(FakeBackuper(1.0))
    reference.score(lambda: None)
    reference.score(lambda: None)
    metrics = reference.pop_window_metrics()
    assert metrics["kl_ref/passes"] == 2.0 and metrics["kl_ref/time_s"] >= metrics["kl_ref/swap_time_s"] >= 0.0
    assert reference.pop_window_metrics()["kl_ref/passes"] == 0.0
