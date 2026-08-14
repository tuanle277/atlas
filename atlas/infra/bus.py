"""In-process event bus (Kafka/Redpanda-compatible interface)."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class BusMessage:
    topic: str
    key: str | None
    value: dict[str, Any]
    offset: int
    ts_ns: int


@dataclass
class EventBus:
    """
    Research stand-in for Kafka/Redpanda.
    Same produce/consume API — swap for confluent-kafka in production.
    """

    topics: dict[str, deque[BusMessage]] = field(default_factory=lambda: defaultdict(deque))
    offsets: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    subscribers: dict[str, list[Callable[[BusMessage], None]]] = field(
        default_factory=lambda: defaultdict(list)
    )

    def create_topic(self, topic: str) -> None:
        _ = self.topics[topic]

    def produce(self, topic: str, value: dict[str, Any], key: str | None = None, ts_ns: int = 0) -> BusMessage:
        off = self.offsets[topic]
        self.offsets[topic] = off + 1
        msg = BusMessage(topic=topic, key=key, value=value, offset=off, ts_ns=ts_ns)
        self.topics[topic].append(msg)
        for cb in self.subscribers[topic]:
            cb(msg)
        return msg

    def consume(self, topic: str, max_messages: int = 100) -> list[BusMessage]:
        out = []
        q = self.topics[topic]
        while q and len(out) < max_messages:
            out.append(q.popleft())
        return out

    def subscribe(self, topic: str, callback: Callable[[BusMessage], None]) -> None:
        self.subscribers[topic].append(callback)


@dataclass
class StateStore:
    """Redis-like ephemeral key-value for real-time state."""

    data: dict[str, Any] = field(default_factory=dict)
    ttls: dict[str, int] = field(default_factory=dict)

    def set(self, key: str, value: Any, ttl_s: int | None = None) -> None:
        self.data[key] = value
        if ttl_s is not None:
            self.ttls[key] = ttl_s

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def delete(self, key: str) -> None:
        self.data.pop(key, None)
        self.ttls.pop(key, None)


@dataclass
class MetadataDB:
    """Postgres-like metadata store (in-memory / JSON file)."""

    rows: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: defaultdict(list))

    def insert(self, table: str, row: dict[str, Any]) -> None:
        self.rows[table].append(row)

    def query(self, table: str, **eq: Any) -> list[dict[str, Any]]:
        out = self.rows[table]
        for k, v in eq.items():
            out = [r for r in out if r.get(k) == v]
        return out
