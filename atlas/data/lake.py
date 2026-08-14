"""Parquet/Arrow historical data lake layout and IO."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


@dataclass
class DataLake:
    """
    raw/exchange/date/symbol/
    normalized/{trades,quotes,order_events,reference}/
    features/{microstructure,factors,volatility}/
    labels/{1s,10s,1m,5m,1h,1d}/
    """

    root: Path

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        for part in (
            "raw",
            "normalized/trades",
            "normalized/quotes",
            "normalized/order_events",
            "normalized/reference",
            "features/microstructure",
            "features/factors",
            "features/volatility",
            "labels/1s",
            "labels/10s",
            "labels/1m",
            "labels/5m",
            "labels/1h",
            "labels/1d",
            "experiments",
            "models",
        ):
            (self.root / part).mkdir(parents=True, exist_ok=True)

    def raw_path(self, exchange: str, day: date, symbol: str) -> Path:
        p = self.root / "raw" / exchange / day.isoformat() / symbol
        p.mkdir(parents=True, exist_ok=True)
        return p

    def write_parquet(self, relative: str, table: pa.Table | pd.DataFrame, partition: str = "") -> Path:
        path = self.root / relative
        if partition:
            path = path / partition
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(table, pd.DataFrame):
            table = pa.Table.from_pandas(table, preserve_index=False)
        out = path if path.suffix == ".parquet" else path.with_suffix(".parquet")
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, out)
        return out

    def read_parquet(self, relative: str) -> pd.DataFrame:
        return pq.read_table(self.root / relative).to_pandas()

    def write_normalized_trades(self, day: date, symbol: str, df: pd.DataFrame) -> Path:
        return self.write_parquet(
            f"normalized/trades/{day.isoformat()}_{symbol}.parquet", df
        )

    def write_features(self, kind: str, day: date, symbol: str, df: pd.DataFrame) -> Path:
        return self.write_parquet(
            f"features/{kind}/{day.isoformat()}_{symbol}.parquet", df
        )

    def write_labels(self, horizon: str, day: date, symbol: str, df: pd.DataFrame) -> Path:
        return self.write_parquet(
            f"labels/{horizon}/{day.isoformat()}_{symbol}.parquet", df
        )

    def ingest_synthetic_day(
        self,
        day: date,
        symbol: str,
        n: int = 1000,
        seed: int = 0,
        exchange: str = "XNAS",
    ) -> dict[str, Path]:
        """Generate and persist a synthetic trading day into the lake."""
        rng = np.random.default_rng(seed)
        ts0 = int(datetime(day.year, day.month, day.day, 9, 30).timestamp() * 1e9)
        mid = 100.0
        rows = []
        for i in range(n):
            ts = ts0 + i * int(rng.integers(100_000, 5_000_000))
            mid *= np.exp(rng.normal(0, 1e-4))
            side = 1 if rng.random() > 0.5 else -1
            px = mid + side * 0.01 * rng.random()
            qty = float(rng.integers(1, 500))
            rows.append(
                {
                    "ts_exchange": ts,
                    "ts_receive": ts + int(rng.integers(100, 5000)),
                    "venue": exchange,
                    "symbol": symbol,
                    "price": px,
                    "quantity": qty,
                    "side": side,
                    "event_type": "TRADE",
                }
            )
        trades = pd.DataFrame(rows)
        raw = self.raw_path(exchange, day, symbol) / "trades.parquet"
        pq.write_table(pa.Table.from_pandas(trades, preserve_index=False), raw)
        norm = self.write_normalized_trades(day, symbol, trades)

        # Features
        feats = trades.copy()
        feats["log_ret"] = np.log(feats["price"]).diff().fillna(0.0)
        feats["signed_vol"] = feats["side"] * feats["quantity"]
        feat_path = self.write_features("microstructure", day, symbol, feats)

        # Labels for multiple horizons (index-based proxy)
        label_paths = {}
        for h, steps in [("1s", 1), ("10s", 5), ("1m", 20), ("5m", 60)]:
            lab = trades[["ts_exchange"]].copy()
            fwd = np.log(trades["price"].shift(-steps) / trades["price"])
            lab["r"] = fwd
            label_paths[h] = self.write_labels(h, day, symbol, lab.dropna())

        return {"raw": raw, "normalized": norm, "features": feat_path, **label_paths}
