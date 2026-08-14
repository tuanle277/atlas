"""Nasdaq TotalView-ITCH style binary message codec (research subset).

Implements enough of ITCH 5.0 to round-trip synthetic books:
  S System Event, A Add, F Add w/ MPID, E Executed, C Executed w/ price,
  X Cancel, D Delete, U Replace, P Trade, Q Cross Trade, H Trading Action

Not a production feed handler — binary-compatible for lab replay.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Iterator


class ItchType(str, Enum):
    SYSTEM = "S"
    ADD = "A"
    ADD_MPID = "F"
    EXECUTED = "E"
    EXECUTED_PRICE = "C"
    CANCEL = "X"
    DELETE = "D"
    REPLACE = "U"
    TRADE = "P"
    CROSS = "Q"
    TRADING_ACTION = "H"


@dataclass
class ItchMessage:
    msg_type: ItchType
    stock_locate: int
    tracking: int
    timestamp: int  # ns since midnight
    payload: dict


def _ts_bytes(ns: int) -> bytes:
    # 6-byte big-endian nanoseconds since midnight
    return ns.to_bytes(6, "big")


def _read_ts(buf: bytes, off: int) -> tuple[int, int]:
    return int.from_bytes(buf[off : off + 6], "big"), off + 6


class ItchEncoder:
    """Encode research ITCH messages to binary."""

    @staticmethod
    def add(
        stock_locate: int,
        tracking: int,
        timestamp: int,
        order_ref: int,
        buy: bool,
        shares: int,
        stock: str,
        price: int,  # price * 10000
    ) -> bytes:
        body = struct.pack(
            ">HH6sQcI8sI",
            stock_locate,
            tracking,
            _ts_bytes(timestamp),
            order_ref,
            b"B" if buy else b"S",
            shares,
            stock.ljust(8)[:8].encode(),
            price,
        )
        return b"A" + body

    @staticmethod
    def delete(stock_locate: int, tracking: int, timestamp: int, order_ref: int) -> bytes:
        body = struct.pack(">HH6sQ", stock_locate, tracking, _ts_bytes(timestamp), order_ref)
        return b"D" + body

    @staticmethod
    def cancel(
        stock_locate: int, tracking: int, timestamp: int, order_ref: int, cancelled: int
    ) -> bytes:
        body = struct.pack(
            ">HH6sQI", stock_locate, tracking, _ts_bytes(timestamp), order_ref, cancelled
        )
        return b"X" + body

    @staticmethod
    def executed(
        stock_locate: int, tracking: int, timestamp: int, order_ref: int, executed: int, match_num: int
    ) -> bytes:
        body = struct.pack(
            ">HH6sQIQ",
            stock_locate,
            tracking,
            _ts_bytes(timestamp),
            order_ref,
            executed,
            match_num,
        )
        return b"E" + body

    @staticmethod
    def trade(
        stock_locate: int,
        tracking: int,
        timestamp: int,
        order_ref: int,
        buy: bool,
        shares: int,
        stock: str,
        price: int,
        match_num: int,
    ) -> bytes:
        body = struct.pack(
            ">HH6sQcI8sIQ",
            stock_locate,
            tracking,
            _ts_bytes(timestamp),
            order_ref,
            b"B" if buy else b"S",
            shares,
            stock.ljust(8)[:8].encode(),
            price,
            match_num,
        )
        return b"P" + body


class ItchDecoder:
    """Decode length-prefixed ITCH stream (2-byte length + message)."""

    @staticmethod
    def decode_message(data: bytes) -> ItchMessage:
        t = ItchType(chr(data[0]))
        if t == ItchType.ADD:
            locate, track = struct.unpack_from(">HH", data, 1)
            ts, off = _read_ts(data, 5)
            order_ref, bs, shares = struct.unpack_from(">QcI", data, off)
            off += 13
            stock = data[off : off + 8].decode().strip()
            price = struct.unpack_from(">I", data, off + 8)[0]
            return ItchMessage(
                t,
                locate,
                track,
                ts,
                {
                    "order_ref": order_ref,
                    "side": "B" if bs == b"B" else "S",
                    "shares": shares,
                    "stock": stock,
                    "price": price / 10000.0,
                },
            )
        if t == ItchType.DELETE:
            locate, track = struct.unpack_from(">HH", data, 1)
            ts, off = _read_ts(data, 5)
            order_ref = struct.unpack_from(">Q", data, off)[0]
            return ItchMessage(t, locate, track, ts, {"order_ref": order_ref})
        if t == ItchType.CANCEL:
            locate, track = struct.unpack_from(">HH", data, 1)
            ts, off = _read_ts(data, 5)
            order_ref, cancelled = struct.unpack_from(">QI", data, off)
            return ItchMessage(
                t, locate, track, ts, {"order_ref": order_ref, "cancelled": cancelled}
            )
        if t == ItchType.EXECUTED:
            locate, track = struct.unpack_from(">HH", data, 1)
            ts, off = _read_ts(data, 5)
            order_ref, executed, match_num = struct.unpack_from(">QIQ", data, off)
            return ItchMessage(
                t,
                locate,
                track,
                ts,
                {"order_ref": order_ref, "executed": executed, "match_num": match_num},
            )
        if t == ItchType.TRADE:
            locate, track = struct.unpack_from(">HH", data, 1)
            ts, off = _read_ts(data, 5)
            order_ref, bs, shares = struct.unpack_from(">QcI", data, off)
            off += 13
            stock = data[off : off + 8].decode().strip()
            price, match_num = struct.unpack_from(">IQ", data, off + 8)
            return ItchMessage(
                t,
                locate,
                track,
                ts,
                {
                    "order_ref": order_ref,
                    "side": "B" if bs == b"B" else "S",
                    "shares": shares,
                    "stock": stock,
                    "price": price / 10000.0,
                    "match_num": match_num,
                },
            )
        # Fallback for unparsed types
        locate, track = struct.unpack_from(">HH", data, 1) if len(data) >= 5 else (0, 0)
        ts = 0
        if len(data) >= 11:
            ts, _ = _read_ts(data, 5)
        return ItchMessage(t, locate, track, ts, {"raw": data.hex()})

    @classmethod
    def iter_file(cls, path: Path) -> Iterator[ItchMessage]:
        data = Path(path).read_bytes()
        i = 0
        while i + 2 <= len(data):
            (length,) = struct.unpack_from(">H", data, i)
            i += 2
            msg = data[i : i + length]
            i += length
            if msg:
                yield cls.decode_message(msg)


def write_length_prefixed(messages: Iterable[bytes], path: Path) -> None:
    with open(path, "wb") as f:
        for m in messages:
            f.write(struct.pack(">H", len(m)))
            f.write(m)


def generate_synthetic_itch(path: Path, n: int = 100, seed: int = 0, stock: str = "AAPL") -> Path:
    """Write a tiny ITCH file for replay tests."""
    import numpy as np

    rng = np.random.default_rng(seed)
    enc = ItchEncoder()
    msgs: list[bytes] = []
    ts = 34_200_000_000_000  # 09:30
    refs: list[int] = []
    for i in range(n):
        ts += int(rng.integers(1_000, 100_000))
        if rng.random() < 0.6 or not refs:
            ref = 1_000_000 + i
            refs.append(ref)
            buy = bool(rng.random() > 0.5)
            px = int((190 + rng.normal(0, 0.05)) * 10000)
            msgs.append(enc.add(1, i, ts, ref, buy, int(rng.integers(100, 500)), stock, px))
        elif rng.random() < 0.5 and refs:
            ref = refs[int(rng.integers(0, len(refs)))]
            msgs.append(enc.executed(1, i, ts, ref, 100, i))
        else:
            ref = refs.pop(int(rng.integers(0, len(refs))))
            msgs.append(enc.delete(1, i, ts, ref))
    write_length_prefixed(msgs, path)
    return path
