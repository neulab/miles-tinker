"""--weight-version-offset: a restarted trainer keeps the engines' weight versions rising (disk-delta)."""

import json
from types import SimpleNamespace

import pytest

from miles.backends.training_utils.weight_update.protocols.delta import (
    resolve_version_offset,
    read_version_state,
    write_version_state,
)
from miles.backends.training_utils.weight_update.updater import WeightUpdater


def test_explicit_offset():
    assert resolve_version_offset("0", state_version=40, engine_versions=["41"]) == 0
    assert resolve_version_offset("12", state_version=None, engine_versions=None) == 12
    with pytest.raises(ValueError):
        resolve_version_offset("-1", state_version=None, engine_versions=None)
    with pytest.raises(ValueError):
        resolve_version_offset("latest", state_version=None, engine_versions=None)


def test_auto_offset_continues_from_the_record_or_the_engines():
    # fresh run: nothing recorded, engines unsynced
    assert resolve_version_offset("auto", state_version=None, engine_versions=["default", None]) == 0
    # restart: the record and the engines agree
    assert resolve_version_offset("auto", state_version=37, engine_versions=["37", "37"]) == 37
    # an engine restarted from its checkpoint reports 0; the record still holds the floor
    assert resolve_version_offset("auto", state_version=37, engine_versions=["0", "default"]) == 37
    # the record was lost; the engines still serve version 52
    assert resolve_version_offset("auto", state_version=None, engine_versions=["52", "51"]) == 52


def test_state_file_roundtrip(tmp_path):
    path = str(tmp_path / "delta.version.json")
    assert read_version_state(path) is None
    write_version_state(path, engine_version=41, stream_version=4)
    assert read_version_state(path) == 41
    assert json.loads((tmp_path / "delta.version.json").read_text())["stream_version"] == 4
    (tmp_path / "bad.json").write_text("{")
    with pytest.raises(ValueError):
        read_version_state(str(tmp_path / "bad.json"))


def test_updater_reports_the_engine_version():
    updater = WeightUpdater.__new__(WeightUpdater)
    updater.weight_version = 3
    updater.protocol = SimpleNamespace(engine_version=lambda v: v + 37)
    assert updater.engine_weight_version == 40
    updater.protocol = SimpleNamespace()  # protocols without an offset
    assert updater.engine_weight_version == 3
