import pandas as pd
import pytest

from src.store import BarStore


@pytest.fixture()
def store(tmp_path):
    return BarStore.local(tmp_path / "arctic")


@pytest.fixture()
def bars():
    index = pd.bdate_range("2024-01-01", periods=5)
    return pd.DataFrame({"close": [100.0, 101.0, 102.0, 103.0, 104.0]}, index=index)


def test_write_read_roundtrip(store, bars):
    version = store.write_bars("AAPL", bars)
    assert version == 0
    # ArcticDB does not preserve the index freq; values must match exactly.
    pd.testing.assert_frame_equal(store.read_bars("AAPL"), bars, check_freq=False)


def test_versions_accumulate_and_old_versions_stay_readable(store, bars):
    store.write_bars("AAPL", bars)
    changed = bars.copy()
    changed.iloc[2, 0] = 999.0
    assert store.write_bars("AAPL", changed) == 1
    assert store.list_versions("AAPL") == [1, 0]
    assert store.read_bars("AAPL")["close"].iloc[2] == 999.0
    assert store.read_bars("AAPL", as_of=0)["close"].iloc[2] == 102.0


def test_snapshot_freezes_inputs(store, bars):
    store.write_bars("AAPL", bars)
    store.snapshot("run_1")
    changed = bars.copy()
    changed.iloc[0, 0] = 1.0
    store.write_bars("AAPL", changed)
    assert store.read_bars("AAPL", as_of="run_1")["close"].iloc[0] == 100.0
    assert "run_1" in store.list_snapshots()


def test_rollback_restores_and_keeps_history(store, bars):
    store.write_bars("AAPL", bars)
    changed = bars.copy()
    changed.iloc[0, 0] = 1.0
    store.write_bars("AAPL", changed)
    new_version = store.rollback("AAPL", version=0)
    assert new_version == 2
    # ArcticDB does not preserve the index freq; values must match exactly.
    pd.testing.assert_frame_equal(store.read_bars("AAPL"), bars, check_freq=False)
    # The bad version is still in history for audit.
    assert store.read_bars("AAPL", as_of=1)["close"].iloc[0] == 1.0


def test_write_requires_datetime_index(store):
    bad = pd.DataFrame({"close": [1.0, 2.0]})
    with pytest.raises(TypeError):
        store.write_bars("AAPL", bad)
