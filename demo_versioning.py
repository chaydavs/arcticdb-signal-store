"""End-to-end versioning demo, synthetic mode, no network needed.

Story: a research run computes a momentum signal evaluation from a snapshot.
Then a bad data update corrupts one ticker (a split adjustment applied to
only half its history, the classic vendor bug) and the same evaluation gives a different answer.
Reading as of the snapshot reproduces the original result exactly, and a
rollback restores the latest version. With CSVs, the original data would
simply be gone.

Run: python demo_versioning.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from src.ingest import close_panel, synthetic_bars
from src.signal_eval import evaluate_momentum
from src.store import BarStore


def report(label: str, closes) -> float:
    result = evaluate_momentum(closes, lookback=20)
    ic = result["ic"]
    fr = result["factor"]
    print(
        f"{label:<28} IC {ic.mean_ic:+.4f} (t {ic.t_stat:+.2f})   "
        f"factor alpha {fr.alpha_daily * 1e4:+.2f} bps/day (t {fr.alpha_t_stat:+.2f})"
    )
    return ic.mean_ic


def main() -> None:
    bars = synthetic_bars(days=750, seed=7, planted_momentum=0.0015)
    tickers = list(bars.keys())

    with tempfile.TemporaryDirectory() as tmp:
        store = BarStore.local(Path(tmp) / "arctic")

        print("1. Ingest synthetic bars, one symbol per ticker")
        for ticker, df in bars.items():
            version = store.write_bars(ticker, df)
            print(f"   {ticker}: wrote {len(df)} rows as version {version}")

        print("\n2. Snapshot the inputs, then run the research evaluation")
        store.snapshot("research_run_1")
        original_closes = close_panel(
            {t: store.read_bars(t, as_of="research_run_1") for t in tickers}
        )
        original_ic = report("original (snapshot)", original_closes)

        print("\n3. A bad update corrupts AAPL: split adjustment applied to only")
        print("   the second half of history, faking a 10x jump mid-series")
        corrupted = bars["AAPL"].copy()
        half = len(corrupted) // 2
        for col in ["open", "high", "low", "close"]:
            corrupted.iloc[half:, corrupted.columns.get_loc(col)] *= 10.0
        bad_version = store.write_bars("AAPL", corrupted)
        print(f"   AAPL now at version {bad_version}; versions: {store.list_versions('AAPL')}")
        corrupted_closes = close_panel({t: store.read_bars(t) for t in tickers})
        report("after bad update (latest)", corrupted_closes)

        print("\n4. Time-travel: read as of the snapshot, reproduce the original")
        reproduced_closes = close_panel(
            {t: store.read_bars(t, as_of="research_run_1") for t in tickers}
        )
        reproduced_ic = report("reproduced (snapshot)", reproduced_closes)
        assert reproduced_ic == original_ic, "snapshot read must reproduce exactly"
        print("   Reproduced IC matches the original exactly.")

        print("\n5. Roll back AAPL to the pre-corruption version")
        restored_version = store.rollback("AAPL", version=0)
        print(f"   AAPL restored as version {restored_version}; versions: {store.list_versions('AAPL')}")
        restored_closes = close_panel({t: store.read_bars(t) for t in tickers})
        restored_ic = report("after rollback (latest)", restored_closes)
        assert restored_ic == original_ic, "rollback must restore the original result"
        print("   Latest data now reproduces the original result. Bad version kept in history for audit.")


if __name__ == "__main__":
    main()
