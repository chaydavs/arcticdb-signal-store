"""Data ingest: free daily bars from Stooq, plus a deterministic synthetic mode.

Synthetic mode is the default for the demo, the benchmark, and the tests: it
needs no network, is fully reproducible from a seed, and can plant a known
signal so the evaluation harness can be checked against ground truth.

Real-data mode uses yfinance (Yahoo Finance). Honest limits: free source, no
SLA, adjustment methodology is Yahoo's, no point-in-time constituent history
so survivorship bias is on you, and Yahoo's terms restrict redistribution.
Good enough to prove the pipeline; not a production data feed. A Stooq CSV
parser is included too; as of 2026-12-10 Stooq bot-checks direct CSV
downloads from datacenter IPs, so that path needs a browser-verified session.
"""

from __future__ import annotations

import io
import urllib.request

import numpy as np
import pandas as pd

DEFAULT_UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL",
    "META", "JPM", "XOM", "UNH", "HD",
]

STOOQ_URL = "https://stooq.com/q/d/l/?s={ticker}.us&i=d"


def parse_stooq_csv(text: str) -> pd.DataFrame:
    """Parse Stooq daily-bar CSV text into a bars DataFrame."""
    df = pd.read_csv(io.StringIO(text))
    if df.empty or "Date" not in df.columns:
        raise ValueError("unexpected Stooq CSV format")
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date").sort_index()
    df.columns = [c.lower() for c in df.columns]
    return df


def fetch_stooq(ticker: str, timeout: float = 30.0) -> pd.DataFrame:
    """Download daily bars for one ticker from Stooq (needs network)."""
    url = STOOQ_URL.format(ticker=ticker.lower())
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        text = resp.read().decode("utf-8")
    return parse_stooq_csv(text)


def synthetic_bars(
    tickers: list[str] | None = None,
    days: int = 750,
    seed: int = 7,
    planted_momentum: float = 0.0,
    start: str = "2022-01-03",
) -> dict[str, pd.DataFrame]:
    """Deterministic synthetic daily bars with a factor structure.

    Returns are driven by a market factor plus idiosyncratic noise, so factor
    regressions have something real to explain. If planted_momentum > 0, each
    ticker's next-day return gets a boost proportional to its trailing 20-day
    return (standardized cross-sectionally), planting a momentum signal of
    known strength that the evaluation harness should detect. With
    planted_momentum = 0 the data is pure noise and the harness should find
    nothing. That pair is the ground-truth check for signal_eval.
    """
    tickers = tickers or DEFAULT_UNIVERSE
    rng = np.random.default_rng(seed)
    n = len(tickers)
    index = pd.bdate_range(start=start, periods=days)

    market = rng.normal(0.0004, 0.010, size=days)
    betas = rng.uniform(0.7, 1.3, size=n)
    idio_vol = rng.uniform(0.008, 0.016, size=n)
    idio = rng.normal(0.0, 1.0, size=(days, n)) * idio_vol
    returns = market[:, None] * betas[None, :] + idio

    if planted_momentum > 0:
        lookback = 20
        for t in range(lookback, days):
            trailing = returns[t - lookback:t].sum(axis=0)
            z = (trailing - trailing.mean()) / (trailing.std() + 1e-12)
            returns[t] += planted_momentum * z

    start_prices = rng.uniform(40.0, 400.0, size=n)
    closes = start_prices[None, :] * np.exp(np.cumsum(returns, axis=0))

    bars: dict[str, pd.DataFrame] = {}
    for j, ticker in enumerate(tickers):
        close = closes[:, j]
        noise = np.abs(rng.normal(0.0, 0.002, size=days))
        bars[ticker] = pd.DataFrame(
            {
                "open": close * (1 - noise / 2),
                "high": close * (1 + noise),
                "low": close * (1 - noise),
                "close": close,
                "volume": rng.integers(100_000, 5_000_000, size=days).astype(float),
            },
            index=index,
        )
    return bars


def close_panel(bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Wide DataFrame of closes: rows are dates, columns are tickers."""
    return pd.DataFrame({t: df["close"] for t, df in bars.items()}).sort_index()


def normalize_yfinance(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten yfinance download output to the bars schema used everywhere."""
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [c[0] for c in df.columns]
    df = df.rename(columns={c: c.lower().replace(" ", "_") for c in df.columns})
    keep = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
    out = df[keep].copy()
    out.index = pd.to_datetime(out.index).tz_localize(None)
    return out.sort_index().dropna(subset=["close"])


def fetch_yfinance(ticker: str, period: str = "5y") -> pd.DataFrame:
    """Download daily bars for one ticker via yfinance (needs network)."""
    import yfinance as yf

    df = yf.download(ticker, period=period, auto_adjust=True, progress=False)
    if df is None or df.empty:
        raise ValueError(f"yfinance returned no data for {ticker}")
    return normalize_yfinance(df)
