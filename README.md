# 🗄️ ArcticDB Signal Store

⏪ **Versioned market-data store + signal evaluation harness**, built on [ArcticDB](https://github.com/man-group/ArcticDB), the open-source time-series database from Man Group.

🎯 The point: research results you can reproduce exactly, even after bad data lands.

## ❓ Why versioning matters

- 🐛 Vendors ship bad updates: unadjusted splits, revised prices, corrupted rows
- 📁 With CSVs, the old data is gone and last month's result is unreproducible
- ⏪ With ArcticDB, every write is a new version: snapshot your inputs, time-travel to them later, roll back the bad write, keep it in history for audit

## 🧩 What is inside

| | Piece | What it does |
|---|---|---|
| 🗄️ | `src/store.py` | Thin ArcticDB wrapper: write per ticker, read as of version or snapshot, list versions, roll back |
| 📥 | `src/ingest.py` | Synthetic data with a plantable signal (default, offline, deterministic) + real daily bars via yfinance |
| 🧪 | `src/signal_eval.py` | Momentum signal, information coefficient, and the real test: does alpha survive factor regression? |
| ⚡ | `src/benchmark.py` | ArcticDB vs CSV vs Parquet load times on the same dataset |
| 🎬 | `demo_versioning.py` | End-to-end story: snapshot, corrupt, reproduce, roll back |

## ▶️ Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python demo_versioning.py     # 🎬 the versioning story, synthetic mode
.venv/bin/python -m src.benchmark       # ⚡ load-time comparison
.venv/bin/python -m pytest tests/ -q    # ✅ 13 tests
```

## 📊 Results so far (synthetic data, this machine)

🎬 **Demo:** a planted momentum signal evaluates at IC **+0.131** (t +10.6), factor alpha **+20.6 bps/day**. A bad update (split adjustment applied to half of one ticker's history) inflates alpha to **+29.9 bps/day**: bad data manufactures fake alpha. Reading as of the pre-corruption snapshot reproduces **+20.6 exactly**, and rollback restores it as the latest version.

⚡ **Benchmark:** 50 tickers × 2,500 days = 125,000 rows, full load, median of 3:

| Format | Load time | vs CSV |
|---|---|---|
| CSV | 0.387 s | 1.0× |
| Parquet | 0.107 s | 3.6× |
| **ArcticDB** | **0.052 s** | **7.5×** |

Small dataset, local LMDB storage. The gap grows with data size; the versioning is the real reason to use it.

## ⚠️ Honest limits

- 🧪 Synthetic mode is the default: deterministic, offline, and it can plant a signal of known strength so the harness is checked against ground truth (tests verify it detects a planted signal and finds nothing in noise)
- 📥 Real data via yfinance: free, no SLA, Yahoo's adjustment method, no point-in-time constituents, so survivorship bias is on you. A Stooq parser is included; Stooq bot-checks direct CSV downloads from datacenter IPs as of Dec 2026
- 📐 Factor proxies are built from the universe itself, not vendor risk models
- 💸 Long-short returns ignore transaction and borrow costs: this measures information, not P&L

## 🛠️ Working rules

- ✅ Every change ships with a test; the suite must pass before anything is called done
- ✋ Nothing is committed or pushed without explicit confirmation
- ❓ When unsure about a requirement, stop and ask instead of guessing
