import pandas as pd
import pytest

from src.ingest import close_panel, normalize_yfinance, parse_stooq_csv, synthetic_bars

STOOQ_SAMPLE = """Date,Open,High,Low,Close,Volume
2024-01-02,100.0,101.0,99.0,100.5,1000000
2024-01-03,100.5,102.0,100.0,101.5,1200000
2024-01-04,101.5,101.8,100.2,100.9,900000
"""


def test_parse_stooq_csv():
    df = parse_stooq_csv(STOOQ_SAMPLE)
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df["close"].iloc[-1] == 100.9
    assert df.index.is_monotonic_increasing


def test_parse_stooq_csv_rejects_garbage():
    with pytest.raises(ValueError):
        parse_stooq_csv("not,a,valid\nfile,at,all\n")


def test_synthetic_is_deterministic():
    a = synthetic_bars(tickers=["AAPL", "MSFT"], days=100, seed=42)
    b = synthetic_bars(tickers=["AAPL", "MSFT"], days=100, seed=42)
    pd.testing.assert_frame_equal(a["AAPL"], b["AAPL"])


def test_synthetic_shape_and_panel():
    bars = synthetic_bars(days=120, seed=1)
    assert len(bars) == 10
    for df in bars.values():
        assert len(df) == 120
        assert (df["close"] > 0).all()
    panel = close_panel(bars)
    assert panel.shape == (120, 10)
    assert not panel.isna().any().any()


def test_normalize_yfinance_multiindex():
    index = pd.bdate_range("2024-01-01", periods=3)
    raw = pd.DataFrame(
        {
            ("Open", "AAPL"): [1.0, 2.0, 3.0],
            ("High", "AAPL"): [1.5, 2.5, 3.5],
            ("Low", "AAPL"): [0.5, 1.5, 2.5],
            ("Close", "AAPL"): [1.2, 2.2, 3.2],
            ("Volume", "AAPL"): [10.0, 20.0, 30.0],
        },
        index=index,
    )
    out = normalize_yfinance(raw)
    assert list(out.columns) == ["open", "high", "low", "close", "volume"]
    assert out["close"].tolist() == [1.2, 2.2, 3.2]
