# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Serializable snapshot identities and scheduler-to-worker plans."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class SnapshotVersionKey:
    """Identify a user's history version independently of its contents."""

    namespace: str
    cache_salt: str | None
    uid: str
    history_version: str

    def __post_init__(self) -> None:
        for name in ("uid", "history_version"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"UserStoreConnector {name} must be a nonempty string")
        if self.cache_salt is not None and not isinstance(self.cache_salt, str):
            raise ValueError("UserStoreConnector cache_salt must be a string or None")


@dataclass(frozen=True, slots=True)
class SnapshotKey:
    namespace: str
    cache_salt: str | None
    uid: str
    history_version: str
    history_length: int
    history_digest: str

    @property
    def version_key(self) -> SnapshotVersionKey:
        return SnapshotVersionKey(self.namespace, self.cache_salt, self.uid, self.history_version)


@dataclass(frozen=True, slots=True)
class SnapshotManifest:
    key: SnapshotKey
    generation: str
    num_tokens: int
    block_size: int
    layout_id: str
    sizes: tuple[int, ...]
    digests: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SnapshotLoadPlan:
    request_id: str
    operation_id: str
    manifest: SnapshotManifest
    block_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class SnapshotSavePlan:
    request_id: str
    operation_id: str
    key: SnapshotKey
    generation: str
    num_tokens: int
    block_size: int
    block_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class SnapshotReceipt:
    request_id: str
    operation_id: str
    generation: str
    kind: Literal["load", "save"]
    block_ids: tuple[int, ...]
    success: bool
    manifest: SnapshotManifest | None = None
    error: str | None = None
