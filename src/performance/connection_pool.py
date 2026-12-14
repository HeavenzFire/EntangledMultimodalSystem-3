"""Bounded HTTP/1.1 connection pooling for local service integrations.

Attribution: Zachary Dakota Hulse — OPT#21 / OPT#22 / OPT#25, HeavenzFire Services.
This module is stdlib-only; it does not add telemetry or external dependencies.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPSConnection
from threading import Condition
from time import monotonic
from typing import Mapping
from urllib.parse import urlsplit


@dataclass(frozen=True)
class PoolStats:
    created: int
    reused: int
    discarded: int
    requests: int
    idle: int
    open: int


@dataclass
class _IdleConnection:
    connection: HTTPConnection
    returned_at: float


class ConnectionPool:
    """Thread-safe per-origin pool with bounded sockets and idle expiry.

    A connection is returned to the pool only after the full response body has
    been consumed. Any request/response exception discards the socket.
    """

    def __init__(
        self,
        *,
        max_connections: int = 8,
        max_idle_per_origin: int = 4,
        idle_timeout: float = 30.0,
        acquire_timeout: float = 5.0,
        connect_timeout: float = 5.0,
    ) -> None:
        if max_connections < 1:
            raise ValueError("max_connections must be at least 1")
        if max_idle_per_origin < 0 or max_idle_per_origin > max_connections:
            raise ValueError("max_idle_per_origin must be between 0 and max_connections")
        if min(idle_timeout, acquire_timeout, connect_timeout) <= 0:
            raise ValueError("timeouts must be positive")
        self.max_connections = max_connections
        self.max_idle_per_origin = max_idle_per_origin
        self.idle_timeout = idle_timeout
        self.acquire_timeout = acquire_timeout
        self.connect_timeout = connect_timeout
        self._condition = Condition()
        self._idle: dict[tuple[str, str, int], deque[_IdleConnection]] = {}
        self._open: dict[tuple[str, str, int], int] = {}
        self._closed = False
        self._created = 0
        self._reused = 0
        self._discarded = 0
        self._requests = 0

    @staticmethod
    def _origin(url: str) -> tuple[tuple[str, str, int], str]:
        parsed = urlsplit(url)
        scheme = parsed.scheme.lower()
        if scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("url must be an absolute http:// or https:// URL")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("credentials in URLs are not supported")
        try:
            port = parsed.port or (443 if scheme == "https" else 80)
        except ValueError as exc:
            raise ValueError("url contains an invalid port") from exc
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
        return (scheme, parsed.hostname, port), path

    def _new_connection(self, key: tuple[str, str, int]) -> HTTPConnection:
        scheme, host, port = key
        cls = HTTPSConnection if scheme == "https" else HTTPConnection
        return cls(host, port, timeout=self.connect_timeout)

    def _acquire(self, key: tuple[str, str, int]) -> HTTPConnection:
        deadline = monotonic() + self.acquire_timeout
        while True:
            with self._condition:
                if self._closed:
                    raise RuntimeError("connection pool is closed")
                idle = self._idle.setdefault(key, deque())
                now = monotonic()

                # Prune the entire idle deque before taking the newest socket.
                # A fresh LIFO entry must not keep older expired sockets parked
                # indefinitely and consuming the per-origin connection budget.
                fresh: deque[_IdleConnection] = deque()
                while idle:
                    item = idle.popleft()
                    if now - item.returned_at > self.idle_timeout or item.connection.sock is None:
                        item.connection.close()
                        self._open[key] -= 1
                        self._discarded += 1
                    else:
                        fresh.append(item)
                idle.extend(fresh)

                if idle:
                    item = idle.pop()
                    self._reused += 1
                    return item.connection
                current = self._open.get(key, 0)
                if current < self.max_connections:
                    self._open[key] = current + 1
                    break
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise TimeoutError("timed out waiting for an available HTTP connection")
                self._condition.wait(remaining)
        try:
            connection = self._new_connection(key)
        except Exception:
            with self._condition:
                self._open[key] -= 1
                self._condition.notify()
            raise
        with self._condition:
            self._created += 1
        return connection

    def _release(
        self, key: tuple[str, str, int], connection: HTTPConnection, reusable: bool
    ) -> None:
        with self._condition:
            idle = self._idle.setdefault(key, deque())
            if self._closed or not reusable or connection.sock is None or len(idle) >= self.max_idle_per_origin:
                connection.close()
                self._open[key] -= 1
                self._discarded += 1
            else:
                idle.append(_IdleConnection(connection, monotonic()))
            self._condition.notify()

    def preconnect(self, url: str) -> None:
        """Establish and park one idle socket so a later request skips connect.

        Explicit startup hint: performs DNS/TCP (and TLS for HTTPS) setup but
        sends no HTTP request or application payload.
        """
        key, _ = self._origin(url)
        connection = self._acquire(key)
        reusable = False
        try:
            if connection.sock is None:
                connection.connect()
            reusable = connection.sock is not None
        finally:
            self._release(key, connection, reusable)

    def request(
        self,
        method: str,
        url: str,
        *,
        body: bytes | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> tuple[int, tuple[tuple[str, str], ...], bytes]:
        key, path = self._origin(url)
        connection = self._acquire(key)
        reusable = False
        try:
            connection.request(method.upper(), path, body=body, headers=dict(headers or {}))
            response = connection.getresponse()
            payload = response.read()
            response_headers = tuple(response.getheaders())
            reusable = not response.will_close and connection.sock is not None
            result = (response.status, response_headers, payload)
            with self._condition:
                self._requests += 1
            return result
        finally:
            self._release(key, connection, reusable)

    def stats(self) -> PoolStats:
        with self._condition:
            return PoolStats(
                created=self._created,
                reused=self._reused,
                discarded=self._discarded,
                requests=self._requests,
                idle=sum(len(items) for items in self._idle.values()),
                open=sum(self._open.values()),
            )

    def close(self) -> None:
        with self._condition:
            if self._closed:
                return
            self._closed = True
            for key, items in self._idle.items():
                while items:
                    items.pop().connection.close()
                    self._open[key] -= 1
                    self._discarded += 1
            self._condition.notify_all()

    def __enter__(self) -> "ConnectionPool":
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()
