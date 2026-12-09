# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Store snapshot bytes in Mooncake with independent catalog publication."""

from __future__ import annotations

import json
import logging
import os
import socket
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from threading import TIMEOUT_MAX, Condition, Lock, Thread
from time import monotonic
from typing import Any

import regex as re

from ..store import SnapshotStoreError

logger = logging.getLogger(f"vllm.{__name__}")
_DEFAULT_BUFFER_BYTES = 4 * 1024**3
_DEFAULT_KV_LEASE_TTL_MS = 10_000
_LEASE_RETRY_MARGIN_MS = 100
_MAX_LEASE_RETRIES = 2
# Mooncake's Python remove() returns the native status from include/types.h.
_OBJECT_NOT_FOUND = -704
_OBJECT_HAS_LEASE = -706


@dataclass(frozen=True)
class _DeferredDiscard:
    ready_at: float
    retries: int


def _size(value: object, name: str) -> int:
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str):
        match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(gb|mb|kb|b)?\s*", value.lower())
        if match:
            units = {"gb": 1024**3, "mb": 1024**2, "kb": 1024, "b": 1}
            return int(float(match[1]) * units[match[2] or "b"])
    raise ValueError(f"Invalid Mooncake {name}")


def _setup_arguments(config_path: str | None) -> tuple[tuple[Any, ...], dict[str, str], int]:
    path = config_path if config_path is not None else os.environ.get("MOONCAKE_CONFIG_PATH")
    if not path:
        raise ValueError("Set config_path or MOONCAKE_CONFIG_PATH for mooncake_store")
    with Path(path).open(encoding="utf-8") as config_file:
        config = json.load(config_file)
    if not isinstance(config, dict):
        raise ValueError("The Mooncake config must be a JSON object")

    metadata_server = config.get("metadata_server")
    master_server = config.get("master_server_address")
    if not all(
        isinstance(value, str) and value.strip() for value in (metadata_server, master_server)
    ):
        raise ValueError("Mooncake config requires metadata_server and master_server_address")

    mode = config.get("mode", "embedded")
    if mode not in ("embedded", "standalone-store"):
        raise ValueError(f"Unsupported Mooncake mode: {mode!r}")
    global_default = _DEFAULT_BUFFER_BYTES if mode == "embedded" else 0
    global_size = _size(config.get("global_segment_size", global_default), "global_segment_size")
    local_size = _size(config.get("local_buffer_size", _DEFAULT_BUFFER_BYTES), "local_buffer_size")
    if local_size <= 0 or (global_size > 0) != (mode == "embedded"):
        raise ValueError("Mooncake buffer sizes do not match the selected mode")
    lease_ttl_ms = config.get("kv_lease_ttl_ms", _DEFAULT_KV_LEASE_TTL_MS)
    if (
        type(lease_ttl_ms) is not int
        or not 0 < lease_ttl_ms <= int(TIMEOUT_MAX) * 1000 - _LEASE_RETRY_MARGIN_MS
    ):
        raise ValueError("Mooncake kv_lease_ttl_ms must be a positive supported integer")

    args = (
        config.get("local_hostname", socket.gethostname()),
        metadata_server,
        global_size,
        local_size,
        config.get("protocol", "rdma"),
        config.get("device_name", ""),
        master_server,
    )
    tenant = config.get("tenant_id", "default")
    kwargs = {"tenant_id": tenant} if tenant and tenant != "default" else {}
    return args, kwargs, lease_ttl_ms


def _object_key(generation: str, index: int) -> str:
    digest = sha256(generation.encode()).hexdigest()
    return f"vllm-gr:user-store:v1:{digest}:{index}"


class MooncakeSnapshotStore:
    """Store a generation as individually validated objects via host staging."""

    def __init__(self, config_path: str | None = None) -> None:
        args, kwargs, lease_ttl_ms = _setup_arguments(config_path)
        try:
            from mooncake.store import MooncakeDistributedStore
        except ImportError as exc:
            raise RuntimeError(
                "Install mooncake-transfer-engine for the mooncake_store backend"
            ) from exc

        client = MooncakeDistributedStore()
        try:
            status = client.setup(*args, **kwargs)
            if status != 0:
                raise SnapshotStoreError(f"Mooncake Store setup failed with status {status}")
        except Exception:
            try:
                client.close()
            except Exception:
                logger.exception("Failed to close Mooncake Store after setup failure")
            raise

        self._client = client
        self._objects: dict[str, tuple[str, ...]] = {}
        self._closed = False
        self._lock = Lock()
        self._retry_condition = Condition(self._lock)
        self._retry_thread: Thread | None = None
        self._deferred: dict[str, _DeferredDiscard] = {}
        self._lease_retry_ms = lease_ttl_ms + _LEASE_RETRY_MARGIN_MS

    def batch_put(self, generation: str, payloads: tuple[bytes, ...]) -> None:
        if not payloads or any(not isinstance(part, bytes) or not part for part in payloads):
            raise SnapshotStoreError("A snapshot must contain nonempty byte payloads")
        with self._lock:
            self._require_open()
            if generation in self._objects:
                raise SnapshotStoreError("The snapshot generation is already stored")
            keys = tuple(_object_key(generation, index) for index in range(len(payloads)))
            self._objects[generation] = keys
            try:
                for index, (key, payload) in enumerate(zip(keys, payloads, strict=True)):
                    status = self._client.put(key, payload)
                    if status != 0:
                        raise SnapshotStoreError(
                            f"Mooncake put failed for snapshot object {index}: {status}"
                        )
            except Exception:
                try:
                    self._discard_locked(generation)
                except SnapshotStoreError:
                    logger.exception("Mooncake could not discard a failed snapshot generation")
                raise

    def batch_get(self, generation: str, sizes: tuple[int, ...]) -> tuple[bytes, ...]:
        if not sizes or any(size <= 0 for size in sizes):
            raise SnapshotStoreError("A snapshot read requires positive payload sizes")
        payloads = []
        with self._lock:
            self._require_open()
            for index, size in enumerate(sizes):
                payload = self._client.get(_object_key(generation, index))
                if not isinstance(payload, bytes) or len(payload) != size:
                    raise SnapshotStoreError(
                        f"Mooncake snapshot object {index} is missing or has the wrong size"
                    )
                payloads.append(payload)
        return tuple(payloads)

    def discard(self, generation: str) -> bool:
        with self._lock:
            self._require_open()
            if generation in self._deferred:
                return False
            return self._discard_locked(generation)

    def _discard_locked(self, generation: str, *, retries: int | None = 0) -> bool:
        remaining: dict[str, int | str] = {}
        for key in self._objects.get(generation, ()):
            try:
                status = self._client.remove(key, False)
            except Exception as error:
                remaining[key] = f"{type(error).__name__}: {error}"
                continue
            if status not in (0, _OBJECT_NOT_FOUND):
                remaining[key] = status
        if not remaining:
            self._objects.pop(generation, None)
            return True
        self._objects[generation] = tuple(remaining)

        if (
            _OBJECT_HAS_LEASE in remaining.values()
            and retries is not None
            and retries < _MAX_LEASE_RETRIES
        ):
            self._defer_discard_locked(generation, retries, remaining)
            return False
        raise SnapshotStoreError(
            f"Mooncake discard failed for generation {generation}: {remaining}"
        )

    def _defer_discard_locked(
        self, generation: str, retries: int, remaining: dict[str, int | str]
    ) -> None:
        if self._retry_thread is None:
            worker = Thread(target=self._retry_discards, name="mooncake-discard", daemon=True)
            worker.start()
            self._retry_thread = worker
        ready_at = monotonic() + self._lease_retry_ms / 1000
        self._deferred[generation] = _DeferredDiscard(ready_at, retries)
        self._retry_condition.notify()
        for key, status in remaining.items():
            log = logger.info if status == _OBJECT_HAS_LEASE else logger.warning
            log(
                "[user-store-mooncake] discard deferred generation=%s key=%s "
                "status=%s retry_in_ms=%d",
                generation,
                key,
                status,
                self._lease_retry_ms,
            )

    def _retry_discards(self) -> None:
        while True:
            with self._retry_condition:
                if self._closed or not self._deferred:
                    self._retry_thread = None
                    return
                # Every entry uses the same delay from monotonic time.
                generation, retry = next(iter(self._deferred.items()))
                remaining = retry.ready_at - monotonic()
                if remaining > 0:
                    self._retry_condition.wait(timeout=remaining)
                    continue
                del self._deferred[generation]
                try:
                    complete = self._discard_locked(generation, retries=retry.retries + 1)
                except SnapshotStoreError as error:
                    logger.error("[user-store-mooncake] delayed discard failed: %s", error)
                else:
                    if complete:
                        logger.info(
                            "[user-store-mooncake] discard completed generation=%s", generation
                        )

    def _require_open(self) -> None:
        if self._closed:
            raise SnapshotStoreError("The Mooncake snapshot store is closed")

    def close(self) -> None:
        with self._retry_condition:
            if self._closed:
                return
            self._closed = True
            self._retry_condition.notify()
            for generation in tuple(self._objects):
                retry = self._deferred.get(generation)
                if retry is not None and retry.ready_at > monotonic():
                    logger.warning(
                        "[user-store-mooncake] discard still pending at shutdown generation=%s",
                        generation,
                    )
                    continue
                try:
                    self._discard_locked(generation, retries=None)
                except SnapshotStoreError as error:
                    logger.warning("[user-store-mooncake] shutdown discard incomplete: %s", error)
            self._deferred.clear()
        status = self._client.close()
        if status not in (None, 0):
            raise SnapshotStoreError(f"Mooncake Store close failed with status {status}")
