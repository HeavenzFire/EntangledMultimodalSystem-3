"""Bounded-memory JSON Lines parser for incremental ingestion.

Upstream prefetch (OPT#13) may supply chunks; scheduling stays outside.
"""
from __future__ import annotations

import json
from typing import Any, Iterable, Iterator, Union


class RecordTooLargeError(ValueError):
    """Raised before a record exceeds the configured byte budget."""


class RecordParseError(ValueError):
    """Malformed JSON with stable record and byte-offset context."""

    def __init__(self, record_index: int, byte_offset: int, message: str) -> None:
        self.record_index = record_index
        self.byte_offset = byte_offset
        super().__init__(
            "invalid JSON record {} at byte {}: {}".format(
                record_index, byte_offset, message
            )
        )


class StreamingJSONLParser:
    """Incrementally decode UTF-8 JSONL with a per-record memory bound."""

    def __init__(self, max_record_bytes: int = 1_048_576) -> None:
        if not isinstance(max_record_bytes, int) or isinstance(max_record_bytes, bool):
            raise TypeError("max_record_bytes must be an integer")
        if max_record_bytes < 1:
            raise ValueError("max_record_bytes must be positive")
        self.max_record_bytes = max_record_bytes
        self._buffer = bytearray()
        self._byte_offset = 0
        self._record_index = 0
        self._finished = False

    @property
    def buffered_bytes(self) -> int:
        return len(self._buffer)

    def feed(self, chunk: Union[bytes, bytearray, memoryview]) -> Iterator[Any]:
        if self._finished:
            raise RuntimeError("parser is finished; call reset before feeding")
        if not isinstance(chunk, (bytes, bytearray, memoryview)):
            raise TypeError("chunk must be bytes-like")
        view = memoryview(chunk).cast("B")
        start = 0
        while start < len(view):
            newline = -1
            for pos in range(start, len(view)):
                if view[pos] == 10:
                    newline = pos
                    break
            end = len(view) if newline < 0 else newline
            self._append_checked(view[start:end])
            if newline < 0:
                break
            item = self._decode_buffer()
            self._byte_offset += len(self._buffer) + 1
            self._buffer.clear()
            if item is not _SKIP:
                yield item
            start = newline + 1

    def finish(self) -> Iterator[Any]:
        if self._finished:
            return
        self._finished = True
        item = self._decode_buffer()
        self._buffer.clear()
        if item is not _SKIP:
            yield item

    def reset(self) -> None:
        self._buffer.clear()
        self._byte_offset = 0
        self._record_index = 0
        self._finished = False

    def _append_checked(self, piece: memoryview) -> None:
        if len(self._buffer) + len(piece) > self.max_record_bytes:
            raise RecordTooLargeError(
                "record exceeds max_record_bytes={} at byte {}".format(
                    self.max_record_bytes, self._byte_offset
                )
            )
        self._buffer.extend(piece)

    def _decode_buffer(self) -> Any:
        raw = bytes(self._buffer)
        if raw.endswith(b"\r"):
            raw = raw[:-1]
        if not raw.strip():
            self._record_index += 1
            return _SKIP
        index = self._record_index
        self._record_index += 1
        try:
            return json.loads(raw.decode("utf-8", errors="strict"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RecordParseError(index, self._byte_offset, str(exc)) from exc


class _Skip:
    pass


_SKIP = _Skip()


def parse_chunks(
    chunks: Iterable[Union[bytes, bytearray, memoryview]],
    max_record_bytes: int = 1_048_576,
) -> Iterator[Any]:
    parser = StreamingJSONLParser(max_record_bytes=max_record_bytes)
    for chunk in chunks:
        yield from parser.feed(chunk)
    yield from parser.finish()
