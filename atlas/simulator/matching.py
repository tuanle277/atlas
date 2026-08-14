"""Price-time matching engine with iceberg and partial fills."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from uuid import uuid4

from atlas.core.types import OrderType, Side
from atlas.market.orderbook_l3 import BookOrder, L3OrderBook


class LiquidityFlag(str, Enum):
    MAKER = "maker"
    TAKER = "taker"


@dataclass
class MatchFill:
    order_id: int
    contra_id: int | None
    price: float
    quantity: float
    timestamp_ns: int
    liquidity: LiquidityFlag
    fee: float = 0.0


@dataclass
class MatchingEngine:
    """
    Exchange matching: price-time priority, partial fills, iceberg replenishment.
    """

    book: L3OrderBook
    maker_fee_bps: float = -0.2  # rebate
    taker_fee_bps: float = 1.0
    _next_id: int = 1
    fills: list[MatchFill] = field(default_factory=list)

    def next_id(self) -> int:
        oid = self._next_id
        self._next_id += 1
        return oid

    def submit(
        self,
        side: Side,
        quantity: float,
        order_type: OrderType,
        limit_price: float | None,
        timestamp_ns: int,
        hidden: float = 0.0,
        is_ours: bool = False,
    ) -> tuple[int, list[MatchFill]]:
        oid = self.next_id()
        fills: list[MatchFill] = []
        remaining = quantity

        marketable = order_type == OrderType.MARKET or (
            limit_price is not None
            and (
                (side == Side.BUY and self.book.best_ask() is not None and limit_price >= self.book.best_ask())
                or (
                    side == Side.SELL
                    and self.book.best_bid() is not None
                    and limit_price <= self.book.best_bid()
                )
            )
        )

        if marketable:
            raw = self.book.apply_market_order(side, remaining)
            for contra_id, qty, px in raw:
                fee = (self.taker_fee_bps / 1e4) * qty * px
                f = MatchFill(oid, contra_id, px, qty, timestamp_ns, LiquidityFlag.TAKER, fee)
                fills.append(f)
                remaining -= qty
            # If limit and residual, rest
            if order_type == OrderType.LIMIT and remaining > 1e-12 and limit_price is not None:
                self.book.add(
                    BookOrder(
                        order_id=oid,
                        side=side,
                        price=limit_price,
                        quantity=remaining,
                        timestamp_ns=timestamp_ns,
                        hidden=hidden,
                        is_ours=is_ours,
                    )
                )
        else:
            assert limit_price is not None
            self.book.add(
                BookOrder(
                    order_id=oid,
                    side=side,
                    price=limit_price,
                    quantity=quantity,
                    timestamp_ns=timestamp_ns,
                    hidden=hidden,
                    is_ours=is_ours,
                )
            )

        self.fills.extend(fills)
        return oid, fills

    def cancel(self, order_id: int, qty: float | None = None) -> float:
        return self.book.cancel(order_id, qty)
