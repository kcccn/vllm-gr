# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Bounded worker-local host DRAM storage."""

from __future__ import annotations

from threading import Lock

from ..store import SnapshotStoreError


class LocalHostSnapshotStore:
    """Retain complete generations until the scheduler asks to discard them."""

    def __init__(self, capacity_bytes: int) -> None:
        if type(capacity_bytes) is not int or capacity_bytes <= 0:
            raise ValueError("local_host capacity_bytes must be a positive integer")
        self._capacity_bytes = capacity_bytes
        self._used_bytes = 0
        self._payloads: dict[str, tuple[bytes, ...]] = {}
        self._closed = False
        self._lock = Lock()

    def batch_put(self, generation: str, payloads: tuple[bytes, ...]) -> None:
        if not payloads or any(not isinstance(part, bytes) or not part for part in payloads):
            raise SnapshotStoreError("A snapshot must contain nonempty byte payloads")
        size = sum(map(len, payloads))
        with self._lock:
            if self._closed:
                raise SnapshotStoreError("The local snapshot store is closed")
            if generation in self._payloads:
                raise SnapshotStoreError("The snapshot generation is already stored")
            if self._used_bytes + size > self._capacity_bytes:
                raise SnapshotStoreError("The local snapshot store has insufficient capacity")
            self._payloads[generation] = payloads
            self._used_bytes += size

    def batch_get(self, generation: str, sizes: tuple[int, ...]) -> tuple[bytes, ...]:
        with self._lock:
            payloads = self._payloads.get(generation)
        if payloads is None or tuple(map(len, payloads)) != sizes:
            raise SnapshotStoreError("A local snapshot is missing or its payload sizes changed")
        return payloads

    def discard(self, generation: str) -> bool:
        with self._lock:
            payloads = self._payloads.pop(generation, ())
            self._used_bytes -= sum(map(len, payloads))
        return True

    def close(self) -> None:
        with self._lock:
            self._payloads.clear()
            self._used_bytes = 0
            self._closed = True
