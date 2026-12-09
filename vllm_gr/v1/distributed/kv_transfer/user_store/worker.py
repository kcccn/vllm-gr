# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Execute one page-aligned user-history transfer outside model replay."""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
from typing import TYPE_CHECKING, Protocol

from .protocol import SnapshotManifest, SnapshotReceipt

if TYPE_CHECKING:
    from .protocol import SnapshotLoadPlan, SnapshotSavePlan
    from .store import SnapshotStore


class UserStoreDrainError(RuntimeError):
    """A device access could not be drained and the allocator must not reuse its pages."""


class UserStoreTransfer(Protocol):
    """The platform owns the KV page layout and the device access fence."""

    @property
    def layout_id(self) -> str: ...

    def register_kv_caches(self, kv_caches: Mapping[str, object]) -> None: ...

    def payload_sizes(self, block_ids: tuple[int, ...], block_size: int) -> tuple[int, ...]: ...

    def copy_to_host(self, block_ids: tuple[int, ...]) -> tuple[bytes, ...]: ...

    def copy_from_host(self, block_ids: tuple[int, ...], payloads: tuple[bytes, ...]) -> None: ...


def _payload_digests(payloads: tuple[bytes, ...], sizes: tuple[int, ...]) -> tuple[str, ...]:
    if tuple(map(len, payloads)) != sizes:
        raise ValueError("Snapshot payload sizes do not match the transfer plan")
    return tuple(sha256(payload).hexdigest() for payload in payloads)


class UserStoreWorker:
    """Stage snapshots through a bounded host buffer, independent of the selected store."""

    def __init__(
        self,
        store: SnapshotStore,
        transfer: UserStoreTransfer,
        *,
        max_snapshot_bytes: int = 256 << 20,
    ) -> None:
        if type(max_snapshot_bytes) is not int or max_snapshot_bytes <= 0:
            raise ValueError("max_snapshot_bytes must be a positive integer")
        self.store = store
        self.transfer = transfer
        self.max_snapshot_bytes = max_snapshot_bytes

    def register_kv_caches(self, kv_caches: Mapping[str, object]) -> None:
        self.transfer.register_kv_caches(kv_caches)

    def _expected_sizes(
        self,
        block_ids: tuple[int, ...],
        block_size: int,
        num_tokens: int,
        history_length: int,
    ) -> tuple[int, ...]:
        if not 0 < num_tokens == len(block_ids) * block_size <= history_length:
            raise ValueError("Snapshot plan must cover whole pages within the verified history")
        sizes = self.transfer.payload_sizes(block_ids, block_size)
        if not sizes or any(size <= 0 for size in sizes):
            raise ValueError("A snapshot must cover at least one nonempty KV payload")
        if sum(sizes) > self.max_snapshot_bytes:
            raise ValueError("Snapshot exceeds max_snapshot_bytes")
        return sizes

    def restore_snapshot(self, plan: SnapshotLoadPlan) -> SnapshotReceipt:
        manifest = plan.manifest
        try:
            sizes = self._expected_sizes(
                plan.block_ids,
                manifest.block_size,
                manifest.num_tokens,
                manifest.key.history_length,
            )
            if manifest.layout_id != self.transfer.layout_id or manifest.sizes != sizes:
                raise ValueError("Snapshot is incompatible with the registered KV layout")
            payloads = self.store.batch_get(manifest.generation, sizes)
            if _payload_digests(payloads, sizes) != manifest.digests:
                raise ValueError("Snapshot payload digest verification failed")
            self.transfer.copy_from_host(plan.block_ids, payloads)
        except UserStoreDrainError:
            raise
        except Exception as error:
            return SnapshotReceipt(
                plan.request_id,
                plan.operation_id,
                manifest.generation,
                "load",
                plan.block_ids,
                False,
                error=str(error),
            )
        return SnapshotReceipt(
            plan.request_id, plan.operation_id, manifest.generation, "load", plan.block_ids, True
        )

    def stage_snapshot(self, plan: SnapshotSavePlan) -> SnapshotReceipt:
        try:
            sizes = self._expected_sizes(
                plan.block_ids, plan.block_size, plan.num_tokens, plan.key.history_length
            )
            payloads = self.transfer.copy_to_host(plan.block_ids)
            manifest = SnapshotManifest(
                key=plan.key,
                generation=plan.generation,
                num_tokens=plan.num_tokens,
                block_size=plan.block_size,
                layout_id=self.transfer.layout_id,
                sizes=sizes,
                digests=_payload_digests(payloads, sizes),
            )
            self.store.batch_put(plan.generation, payloads)
        except UserStoreDrainError:
            raise
        except Exception as error:
            return SnapshotReceipt(
                plan.request_id,
                plan.operation_id,
                plan.generation,
                "save",
                plan.block_ids,
                False,
                error=str(error),
            )
        return SnapshotReceipt(
            plan.request_id,
            plan.operation_id,
            plan.generation,
            "save",
            plan.block_ids,
            True,
            manifest=manifest,
        )

    def discard(self, generation: str) -> bool:
        return self.store.discard(generation)

    def close(self) -> None:
        self.store.close()
