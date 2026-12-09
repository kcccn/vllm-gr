# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Payload storage boundary and scheduler-owned snapshot publication."""

from __future__ import annotations

from typing import Protocol

from .protocol import SnapshotKey, SnapshotManifest, SnapshotVersionKey


class SnapshotStoreError(RuntimeError):
    """The store could not complete a snapshot operation."""


class SnapshotStore(Protocol):
    """Store the payloads of one generation in manifest order."""

    def batch_put(self, generation: str, payloads: tuple[bytes, ...]) -> None: ...

    def batch_get(self, generation: str, sizes: tuple[int, ...]) -> tuple[bytes, ...]: ...

    def discard(self, generation: str) -> bool:
        """Return True when removed or False after accepting deferred cleanup."""
        ...

    def close(self) -> None: ...


class SnapshotCatalog:
    """Track published generations and reject stale writes in EngineCore."""

    def __init__(self) -> None:
        self._manifests: dict[SnapshotVersionKey, SnapshotManifest] = {}
        self._histories: dict[SnapshotVersionKey, SnapshotKey] = {}
        self._epochs: dict[SnapshotVersionKey, int] = {}
        self._epoch_floor = 0

    def lookup(self, key: SnapshotKey) -> SnapshotManifest | None:
        manifest = self._manifests.get(key.version_key)
        return manifest if manifest is not None and manifest.key == key else None

    def matches_history(self, key: SnapshotKey) -> bool:
        return self._histories.get(key.version_key, key) == key

    def epoch(self, key: SnapshotVersionKey) -> int:
        return self._epochs.get(key, self._epoch_floor)

    def commit(self, manifest: SnapshotManifest, expected_epoch: int) -> bool:
        key = manifest.key.version_key
        if (
            self.epoch(key) != expected_epoch
            or key in self._manifests
            or not self.matches_history(manifest.key)
        ):
            return False
        self._histories[key] = manifest.key
        self._manifests[key] = manifest
        self._epochs[key] = expected_epoch + 1
        return True

    def invalidate(
        self, key: SnapshotVersionKey, *, fence_pending_save: bool = False
    ) -> SnapshotManifest | None:
        manifest = self._manifests.pop(key, None)
        if manifest is not None or fence_pending_save:
            self._epochs[key] = self.epoch(key) + 1
        return manifest

    def clear(self) -> tuple[str, ...]:
        """Revoke the published generations and return their payload handles."""
        generations = tuple(manifest.generation for manifest in self._manifests.values())
        self._manifests.clear()
        # A reset reclaims per-version fences without reusing a prior epoch.
        self._epoch_floor = max(self._epochs.values(), default=self._epoch_floor) + 1
        self._epochs.clear()
        return generations
