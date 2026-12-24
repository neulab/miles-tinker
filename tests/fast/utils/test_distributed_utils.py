from types import SimpleNamespace

import pytest
from tests.ci.ci_register import register_cpu_ci
from torch.distributed import HashStore

from miles.utils import distributed_utils

register_cpu_ci(est_time=10, suite="stage-b-cpu", labels=["weight-update"])


def test_init_process_group_hides_and_restores_default_pg(monkeypatch):
    sentinel_default_pg = object()
    fake_world = SimpleNamespace(default_pg=sentinel_default_pg, pg_group_ranks={})
    fake_pg = object()
    observed = {}

    def fake_helper(world_size, rank, global_ranks_in_group, backend, store, group_name=None, **kwargs):
        observed["default_pg_during_helper"] = fake_world.default_pg
        observed["world_size"] = world_size
        observed["rank"] = rank
        observed["backend"] = str(backend)
        observed["group_name"] = group_name
        return fake_pg, None

    monkeypatch.setattr(distributed_utils, "_world", fake_world)
    monkeypatch.setattr(distributed_utils, "_new_process_group_helper", fake_helper)

    pg = distributed_utils.init_process_group(
        backend="gloo",
        store=HashStore(),
        world_size=2,
        rank=0,
        group_name="test-group",
    )

    assert pg is fake_pg
    assert observed["default_pg_during_helper"] is None
    assert fake_world.default_pg is sentinel_default_pg
    assert fake_world.pg_group_ranks[fake_pg] == {0: 0, 1: 1}


def test_init_process_group_restores_default_pg_on_error(monkeypatch):
    sentinel_default_pg = object()
    fake_world = SimpleNamespace(default_pg=sentinel_default_pg, pg_group_ranks={})

    def boom(*args, **kwargs):
        assert fake_world.default_pg is None
        raise RuntimeError("boom")

    monkeypatch.setattr(distributed_utils, "_world", fake_world)
    monkeypatch.setattr(distributed_utils, "_new_process_group_helper", boom)

    with pytest.raises(RuntimeError, match="boom"):
        distributed_utils.init_process_group(
            backend="gloo",
            store=HashStore(),
            world_size=2,
            rank=0,
            group_name="test-group",
        )

    assert fake_world.default_pg is sentinel_default_pg


def test_init_process_group_prefers_nccl_legacy_when_available(monkeypatch):
    fake_world = SimpleNamespace(default_pg=None, pg_group_ranks={})
    fake_pg = object()
    seen_backends = []

    class FakeBackend(str):
        backend_type_map = {"nccl": "nccl", "nccl-legacy": "nccl-legacy"}

        @classmethod
        def _ensure_backend_registered(cls, name):
            pass

    def fake_helper(world_size, rank, global_ranks_in_group, backend, store, group_name=None, **kwargs):
        seen_backends.append(str(backend))
        return fake_pg, None

    monkeypatch.setattr(distributed_utils, "_world", fake_world)
    monkeypatch.setattr(distributed_utils, "Backend", FakeBackend)
    monkeypatch.setattr(distributed_utils, "_new_process_group_helper", fake_helper)

    distributed_utils.init_process_group(
        backend="nccl",
        store=HashStore(),
        world_size=2,
        rank=0,
        group_name="test-nccl",
    )
    assert seen_backends == ["nccl-legacy"]


def test_init_process_group_falls_back_to_nccl_without_nccl_legacy(monkeypatch):
    fake_world = SimpleNamespace(default_pg=None, pg_group_ranks={})
    fake_pg = object()
    seen_backends = []

    class FakeBackend(str):
        backend_type_map = {"nccl": "nccl"}

        @classmethod
        def _ensure_backend_registered(cls, name):
            raise RuntimeError("not registered")

    def fake_helper(world_size, rank, global_ranks_in_group, backend, store, group_name=None, **kwargs):
        seen_backends.append(str(backend))
        return fake_pg, None

    monkeypatch.setattr(distributed_utils, "_world", fake_world)
    monkeypatch.setattr(distributed_utils, "Backend", FakeBackend)
    monkeypatch.setattr(distributed_utils, "_new_process_group_helper", fake_helper)

    distributed_utils.init_process_group(
        backend="nccl",
        store=HashStore(),
        world_size=2,
        rank=0,
        group_name="test-nccl",
    )
    assert seen_backends == ["nccl"]
