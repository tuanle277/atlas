"""Controlled synthetic market with planted microstructure alpha.

Used for research validation: if ATLAS cannot recover a planted edge,
the platform has a bug — not a market inefficiency.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from atlas.market.lob import BookLevel, LimitOrderBook


@dataclass
class PlantedAlphaConfig:
    n_steps: int = 800
    n_symbols: int = 3
    mid0: float = 100.0
    ofi_coef: float = 8e-5  # planted: r_{t+1} = β * OFI_t + noise
    noise: float = 1e-4
    depth: int = 10
    seed: int = 42


@dataclass
class PlantedTape:
    """Multi-symbol tape with known predictive OFI → forward return link."""

    books: list[list[LimitOrderBook]]  # [t][symbol]
    ofis: np.ndarray  # (T, N)
    forward_returns: np.ndarray  # (T, N) — r_{t→t+1}
    mids: np.ndarray  # (T, N)
    timestamps: np.ndarray  # (T,)
    symbols: list[str]
    beta: float


def generate_planted_tape(cfg: PlantedAlphaConfig | None = None) -> PlantedTape:
    cfg = cfg or PlantedAlphaConfig()
    rng = np.random.default_rng(cfg.seed)
    symbols = [f"S{i}" for i in range(cfg.n_symbols)]
    T, N = cfg.n_steps, cfg.n_symbols

    mids = np.zeros((T, N))
    ofis = np.zeros((T, N))
    books: list[list[LimitOrderBook]] = []
    timestamps = np.zeros(T, dtype=np.int64)

    mids[0] = cfg.mid0 + rng.normal(0, 0.5, N)
    ts = 0
    for t in range(T):
        ts += int(rng.integers(500_000, 2_000_000))
        timestamps[t] = ts
        row: list[LimitOrderBook] = []
        for j in range(N):
            # OFI innovation drives next return
            ofi = rng.normal(0, 40)
            ofis[t, j] = ofi
            if t + 1 < T:
                shock = cfg.ofi_coef * ofi + rng.normal(0, cfg.noise)
                mids[t + 1, j] = mids[t, j] * np.exp(shock)
            elif t == 0:
                pass
            mid = float(mids[t, j])
            book = _book_from_mid(mid, ofi, cfg.depth, rng, ts)
            row.append(book)
        books.append(row)

    # Forward returns realized
    fwd = np.full((T, N), np.nan)
    fwd[:-1] = np.log(mids[1:] / mids[:-1])

    return PlantedTape(
        books=books,
        ofis=ofis,
        forward_returns=fwd,
        mids=mids,
        timestamps=timestamps,
        symbols=symbols,
        beta=cfg.ofi_coef,
    )


def _book_from_mid(
    mid: float,
    ofi: float,
    depth: int,
    rng: np.random.Generator,
    ts: int,
) -> LimitOrderBook:
    """Skew top-of-book sizes so measured OFI ≈ planted ofi sign/magnitude."""
    spread = 0.02
    book = LimitOrderBook(depth=depth, timestamp_ns=ts)
    # Bid heavy when ofi > 0
    skew = np.tanh(ofi / 50.0)
    base = 100.0
    for i in range(depth):
        qb = base * (1 + 0.5 * skew) * rng.uniform(0.8, 1.2)
        qa = base * (1 - 0.5 * skew) * rng.uniform(0.8, 1.2)
        book.bids.append(BookLevel(mid - spread / 2 - i * 0.01, max(1.0, qb)))
        book.asks.append(BookLevel(mid + spread / 2 + i * 0.01, max(1.0, qa)))
    return book


def oracle_ic(tape: PlantedTape) -> float:
    """Oracle IC using true OFI vs forward returns (sanity upper bound)."""
    mask = np.isfinite(tape.forward_returns)
    x = tape.ofis[mask]
    y = tape.forward_returns[mask]
    if x.std() < 1e-15 or y.std() < 1e-15:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])
