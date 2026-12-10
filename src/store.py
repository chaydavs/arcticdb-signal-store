"""Thin ArcticDB wrapper for versioned daily bars.

One symbol per ticker. Every write creates a new version; old versions stay
readable forever (until explicitly pruned), which is the whole point: a bad
data update can be rolled back and any past research result can be reproduced
exactly by reading as of the version or snapshot it was computed from.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import pandas as pd
from arcticdb import Arctic


class BarStore:
    """Versioned store for OHLCV bars, backed by ArcticDB.

    uri: an ArcticDB storage URI. Defaults to a local LMDB directory.
    Examples: "lmdb://./data/arctic", "s3://bucket/prefix?region=us-east-1".
    """

    def __init__(self, uri: str = "lmdb://./data/arctic", library: str = "bars"):
        self.uri = uri
        self._ac = Arctic(uri)
        self._lib = self._ac.get_library(library, create_if_missing=True)

    @classmethod
    def local(cls, path: Union[str, Path], library: str = "bars") -> "BarStore":
        return cls(uri=f"lmdb://{path}", library=library)

    def write_bars(self, ticker: str, bars: pd.DataFrame) -> int:
        """Write bars for a ticker as a new version. Returns the version number."""
        if not isinstance(bars.index, pd.DatetimeIndex):
            raise TypeError("bars must have a DatetimeIndex")
        result = self._lib.write(ticker, bars.sort_index())
        return int(result.version)

    def read_bars(
        self, ticker: str, as_of: Optional[Union[int, str]] = None
    ) -> pd.DataFrame:
        """Read bars. as_of is a version number (int) or snapshot name (str).

        With as_of=None, reads the latest version.
        """
        return self._lib.read(ticker, as_of=as_of).data

    def list_versions(self, ticker: str) -> list[int]:
        """All version numbers for a ticker, newest first."""
        versions = self._lib.list_versions(ticker)
        return sorted((int(v.version) for v in versions), reverse=True)

    def list_symbols(self) -> list[str]:
        return sorted(self._lib.list_symbols())

    def snapshot(self, name: str) -> None:
        """Freeze the current version of every symbol under a name.

        Research runs should snapshot first, then read as_of the snapshot, so
        the exact inputs stay reproducible no matter what is written later.
        """
        self._lib.snapshot(name)

    def list_snapshots(self) -> list[str]:
        return sorted(self._lib.list_snapshots().keys())

    def rollback(self, ticker: str, version: int) -> int:
        """Restore a ticker to an earlier version.

        Implemented as writing the old data as a new version, so the bad
        version remains in history for audit instead of being erased.
        Returns the new version number.
        """
        old = self.read_bars(ticker, as_of=version)
        return self.write_bars(ticker, old)
