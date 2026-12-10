"""Load-time benchmark: ArcticDB vs CSV vs Parquet on the same dataset.

Writes a synthetic universe to all three formats, then times a full load of
every ticker (median of several runs). Run: python -m src.benchmark
"""

from __future__ import annotations

import statistics
import tempfile
import time
from pathlib import Path

import pandas as pd

from src.ingest import synthetic_bars
from src.store import BarStore


def _time(fn, runs: int = 3) -> float:
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def run_benchmark(n_tickers: int = 50, days: int = 2500, runs: int = 3) -> pd.DataFrame:
    tickers = [f"T{i:03d}" for i in range(n_tickers)]
    bars = synthetic_bars(tickers=tickers, days=days, seed=11)
    rows_total = sum(len(df) for df in bars.values())

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        csv_dir = tmp / "csv"
        parquet_dir = tmp / "parquet"
        csv_dir.mkdir()
        parquet_dir.mkdir()
        store = BarStore.local(tmp / "arctic")
        for ticker, df in bars.items():
            df.to_csv(csv_dir / f"{ticker}.csv")
            df.to_parquet(parquet_dir / f"{ticker}.parquet")
            store.write_bars(ticker, df)

        def load_csv():
            return {t: pd.read_csv(csv_dir / f"{t}.csv", index_col=0, parse_dates=True) for t in tickers}

        def load_parquet():
            return {t: pd.read_parquet(parquet_dir / f"{t}.parquet") for t in tickers}

        def load_arctic():
            return {t: store.read_bars(t) for t in tickers}

        results = pd.DataFrame(
            [
                {"format": "CSV", "load_seconds": _time(load_csv, runs)},
                {"format": "Parquet", "load_seconds": _time(load_parquet, runs)},
                {"format": "ArcticDB", "load_seconds": _time(load_arctic, runs)},
            ]
        )
        results["rows"] = rows_total
        results["tickers"] = n_tickers
        results["days"] = days
        csv_time = results.loc[results["format"] == "CSV", "load_seconds"].iloc[0]
        results["speedup_vs_csv"] = csv_time / results["load_seconds"]
        return results


def main() -> None:
    results = run_benchmark()
    n_tickers = int(results["tickers"].iloc[0])
    days = int(results["days"].iloc[0])
    rows = int(results["rows"].iloc[0])
    print(f"Dataset: {n_tickers} tickers x {days} days = {rows:,} rows (synthetic)")
    print(results[["format", "load_seconds", "speedup_vs_csv"]].to_string(index=False))


if __name__ == "__main__":
    main()
