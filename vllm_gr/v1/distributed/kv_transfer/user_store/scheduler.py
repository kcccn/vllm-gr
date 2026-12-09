# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Scheduler-owned snapshot and transfer state."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, replace
from uuid import uuid4

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    KVConnectorWorkerMetadata,
)
from vllm.v1.outputs import KVConnectorOutput

from vllm_gr.v1.distributed.kv_transfer.user_store.protocol import (
    SnapshotKey,
    SnapshotLoadPlan,
    SnapshotManifest,
    SnapshotReceipt,
    SnapshotSavePlan,
    SnapshotVersionKey,
)
from vllm_gr.v1.distributed.kv_transfer.user_store.store import SnapshotCatalog

logger = logging.getLogger(__name__)
_MAX_DISCARD_ATTEMPTS = 3


@dataclass(frozen=True)
class UserStoreDiscardPlan:
    generation: str
    operation_id: str
    attempt: int


@dataclass(frozen=True)
class UserStoreDiscardReceipt:
    generation: str
    operation_id: str
    success: bool
    error: str | None = None
    deferred: bool = False


@dataclass(frozen=True)
class UserStoreMetadata(KVConnectorMetadata):
    loads: tuple[SnapshotLoadPlan, ...] = ()
    saves: tuple[SnapshotSavePlan, ...] = ()
    discards: tuple[UserStoreDiscardPlan, ...] = ()


@dataclass(frozen=True)
class UserStoreWorkerMetadata(KVConnectorWorkerMetadata):
    receipts: tuple[SnapshotReceipt, ...]
    discard_receipts: tuple[UserStoreDiscardReceipt, ...] = ()

    def aggregate(self, other: KVConnectorWorkerMetadata) -> UserStoreWorkerMetadata:
        if not isinstance(other, UserStoreWorkerMetadata):
            raise TypeError("Cannot aggregate different KV connector metadata types")
        return UserStoreWorkerMetadata(
            self.receipts + other.receipts, self.discard_receipts + other.discard_receipts
        )


@dataclass(frozen=True)
class _Load:
    plan: SnapshotLoadPlan
    request: object


@dataclass
class _Save:
    plan: SnapshotSavePlan
    epoch: int
    dispatched: bool = False
    retired: bool | None = None
    receipt: SnapshotReceipt | None = None


class UserStoreScheduler:
    """Publish and adopt snapshots at scheduler-owned lifecycle boundaries."""

    def __init__(self) -> None:
        self.catalog = SnapshotCatalog()
        self._candidates: dict[str, SnapshotManifest] = {}
        self._loads: dict[str, _Load] = {}
        self._queued_loads: dict[str, SnapshotLoadPlan] = {}
        self._cancelled_loads: set[str] = set()
        self._failed_loads: set[str] = set()
        self._ready: dict[str, int] = {}
        self._saves: dict[str, _Save] = {}
        self._discard: set[str] = set()
        self._discard_attempts: dict[str, int] = {}
        self._discard_inflight: dict[str, UserStoreDiscardPlan] = {}
        self._released_saves: list[tuple[str, tuple[int, ...]]] = []

    def _matches_history(self, key: SnapshotKey) -> bool:
        version = key.version_key
        epoch = self.catalog.epoch(version)
        return self.catalog.matches_history(key) and not any(
            save.plan.key.version_key == version
            and save.plan.key != key
            and save.retired is not False
            and save.epoch == epoch
            for save in self._saves.values()
        )

    def validate_history(self, key: SnapshotKey) -> None:
        if not self._matches_history(key):
            raise ValueError("user_kv history changed without a new history_version")

    def prepare_restore(
        self, request_id: str, key: SnapshotKey, prompt_length: int, block_size: int
    ) -> int:
        """Offer complete history pages for an admitted GR reuse request."""
        if (
            request_id in self._loads
            or request_id in self._ready
            or request_id in self._failed_loads
        ):
            return 0
        manifest = self.catalog.lookup(key)
        if (
            manifest is None
            or manifest.block_size != block_size
            or manifest.num_tokens > key.history_length
            or not 0 < manifest.num_tokens < prompt_length
            or manifest.num_tokens % block_size
        ):
            self._candidates.pop(request_id, None)
            return 0
        self._candidates[request_id] = manifest
        return manifest.num_tokens

    def clear_restore_candidate(self, request_id: str) -> None:
        """Drop an unbound proposal without changing active transfer state."""
        self._candidates.pop(request_id, None)

    def matched_tokens(self, request_id: str, local_tokens: int) -> tuple[int, bool]:
        """Return the planned native async hit without adopting any pages."""
        candidate = self._candidates.get(request_id)
        if local_tokens or candidate is None or self.catalog.lookup(candidate.key) != candidate:
            return 0, False
        return candidate.num_tokens, True

    def bind_restore_plan(
        self,
        request_id: str,
        request: object,
        num_external_tokens: int,
        block_ids: tuple[int, ...],
    ) -> None:
        candidate = self._candidates.pop(request_id, None)
        if num_external_tokens == 0:
            return
        if candidate is None or candidate.num_tokens != num_external_tokens:
            raise ValueError("Native KV allocation does not match the user store candidate")
        num_blocks = num_external_tokens // candidate.block_size
        if len(block_ids) < num_blocks:
            raise ValueError("Native KV allocation does not cover the user store restore")
        plan = SnapshotLoadPlan(request_id, uuid4().hex, candidate, block_ids[:num_blocks])
        self._loads[request_id] = _Load(plan, request)
        self._queued_loads[request_id] = plan

    def ready_tokens(self, request_id: str) -> int:
        return self._ready.get(request_id, 0)

    def has_pending_restore(self, request_id: str) -> bool:
        return request_id in self._loads

    def has_restore_state(self, request_id: str) -> bool:
        """Keep the GR owner through transfer, adoption, or cold fallback."""
        return (
            request_id in self._loads
            or request_id in self._ready
            or request_id in self._failed_loads
        )

    def queue_save(
        self,
        request_id: str,
        key: SnapshotKey,
        num_tokens: int,
        block_size: int,
        block_ids: tuple[int, ...],
    ) -> bool:
        """Register the exact history pages for which the caller holds a pin."""
        if (
            request_id in self._saves
            or self.catalog.lookup(key) is not None
            or not 0 < num_tokens <= key.history_length
            or num_tokens % block_size
            or len(block_ids) != num_tokens // block_size
            or not self._matches_history(key)
        ):
            return False
        plan = SnapshotSavePlan(
            request_id, uuid4().hex, key, uuid4().hex, num_tokens, block_size, block_ids
        )
        self._saves[request_id] = _Save(plan, self.catalog.epoch(key.version_key))
        return True

    def finish_populate(self, request_id: str, success: bool) -> None:
        save = self._saves.get(request_id)
        if save is None:
            return
        save.retired = success
        if not success and not save.dispatched:
            self._released_saves.append((request_id, save.plan.block_ids))
            del self._saves[request_id]
            return
        self._finish_save(save)

    def has_pending_save(self, request_id: str) -> bool:
        """Check for save I/O still waiting on its matching Worker receipt."""
        save = self._saves.get(request_id)
        return save is not None and save.receipt is None

    def _finish_save(self, save: _Save) -> None:
        receipt = save.receipt
        if receipt is None or (receipt.success and save.retired is None):
            return
        manifest = receipt.manifest
        if (
            not save.retired
            or not receipt.success
            or manifest is None
            or not self.catalog.commit(manifest, save.epoch)
        ):
            self._discard.add(save.plan.generation)
        del self._saves[save.plan.request_id]

    def invalidate_snapshot(self, key: SnapshotVersionKey) -> bool:
        pending_save = any(save.plan.key.version_key == key for save in self._saves.values())
        manifest = self.catalog.invalidate(key, fence_pending_save=pending_save)
        if manifest is not None:
            self._discard.add(manifest.generation)
        return manifest is not None

    def reset_cache(self) -> bool:
        if self._loads or self._saves:
            return False
        self._candidates.clear()
        self._discard.update(self.catalog.clear())
        return True

    def finish_request(self, request_id: str) -> None:
        """Forget adoption state, while keeping already allocated receive work drainable."""
        self._candidates.pop(request_id, None)
        self._ready.pop(request_id, None)
        self._failed_loads.discard(request_id)
        if request_id in self._loads:
            # A native request that finished while waiting for KV remains in
            # the scheduler until the matching receive completion releases it.
            self._cancelled_loads.add(request_id)

    def cancel_request(self, request_id: str) -> None:
        self.finish_request(request_id)
        self.finish_populate(request_id, False)

    def take_released_saves(self) -> tuple[tuple[str, tuple[int, ...]], ...]:
        released = tuple(self._released_saves)
        self._released_saves.clear()
        return released

    def has_pending_work(self) -> bool:
        # An acknowledged save can await Beam retirement while the engine is
        # paused. It needs no more I/O, but its released pin still needs draining.
        return bool(
            self._loads
            or self._discard
            or self._released_saves
            or any(save.receipt is None for save in self._saves.values())
        )

    def build_step_metadata(self) -> UserStoreMetadata:
        loads = tuple(self._queued_loads.values())
        self._queued_loads.clear()
        saves = []
        for save in self._saves.values():
            if not save.dispatched:
                save.dispatched = True
                saves.append(save.plan)
        referenced = {load.plan.manifest.generation for load in self._loads.values()}
        discards = []
        for generation in sorted(self._discard - referenced - self._discard_inflight.keys()):
            attempt = self._discard_attempts.get(generation, 0) + 1
            plan = UserStoreDiscardPlan(generation, uuid4().hex, attempt)
            self._discard_attempts[generation] = attempt
            self._discard_inflight[generation] = plan
            discards.append(plan)
        return UserStoreMetadata(loads, tuple(saves), tuple(discards))

    def _matching_discard(self, receipt: UserStoreDiscardReceipt) -> UserStoreDiscardPlan | None:
        plan = self._discard_inflight.get(receipt.generation)
        return plan if plan is not None and plan.operation_id == receipt.operation_id else None

    def _apply_discard_receipt(self, receipt: UserStoreDiscardReceipt) -> None:
        plan = self._matching_discard(receipt)
        if plan is None:
            return
        del self._discard_inflight[plan.generation]
        if receipt.success or receipt.deferred or plan.attempt >= _MAX_DISCARD_ATTEMPTS:
            self._discard.remove(plan.generation)
            del self._discard_attempts[plan.generation]
            if not receipt.success and not receipt.deferred:
                logger.error(
                    "User-store discard exhausted %d attempts for generation %s: %s",
                    plan.attempt,
                    plan.generation,
                    receipt.error,
                )

    @staticmethod
    def _matches(receipt: SnapshotReceipt, plan: SnapshotLoadPlan | SnapshotSavePlan) -> bool:
        generation = (
            plan.manifest.generation if isinstance(plan, SnapshotLoadPlan) else plan.generation
        )
        return (
            receipt.request_id == plan.request_id
            and receipt.operation_id == plan.operation_id
            and receipt.generation == generation
            and receipt.block_ids == plan.block_ids
        )

    def _validate_receipt(
        self, receipt: SnapshotReceipt, requests: Mapping[str, object] | None
    ) -> SnapshotReceipt | None:
        request_id = receipt.request_id
        if receipt.kind == "load":
            load = self._loads.get(request_id)
            if load is None or not self._matches(receipt, load.plan):
                return None
            if requests is not None and requests.get(request_id) is not load.request:
                return None
            requested_manifest = load.plan.manifest
            if receipt.success and (
                request_id in self._cancelled_loads
                or self.catalog.lookup(requested_manifest.key) != requested_manifest
            ):
                return replace(receipt, success=False, error="Snapshot is no longer eligible")
            return receipt
        if receipt.kind != "save":
            return None
        save = self._saves.get(request_id)
        if save is None or save.receipt is not None or not self._matches(receipt, save.plan):
            return None
        manifest = receipt.manifest
        if receipt.success and (
            manifest is None
            or manifest.key != save.plan.key
            or manifest.generation != save.plan.generation
            or manifest.num_tokens != save.plan.num_tokens
            or manifest.block_size != save.plan.block_size
        ):
            return replace(
                receipt, success=False, error="Snapshot manifest does not match its plan"
            )
        return receipt

    def filter_output(
        self, output: KVConnectorOutput, requests: Mapping[str, object] | None = None
    ) -> KVConnectorOutput:
        """Expose native request-ID completions only for matching transfer receipts."""
        metadata = output.kv_connector_worker_meta
        if not isinstance(metadata, UserStoreWorkerMetadata):
            metadata = UserStoreWorkerMetadata(())
        accepted = []
        accepted_discards = []
        finished = set()
        failed = set()
        seen = set()
        for receipt in metadata.receipts:
            if receipt.operation_id in seen:
                continue
            validated = self._validate_receipt(receipt, requests)
            if validated is None:
                continue
            seen.add(receipt.operation_id)
            accepted.append(validated)
            if validated.kind == "load":
                finished.add(validated.request_id)
                if not validated.success:
                    failed.add(validated.request_id)
        for discard in metadata.discard_receipts:
            if discard.operation_id not in seen and self._matching_discard(discard) is not None:
                seen.add(discard.operation_id)
                accepted_discards.append(discard)
        return replace(
            output,
            finished_sending=None,
            finished_recving=finished or None,
            failed_recving=failed,
            invalid_block_ids=set(),
            kv_connector_worker_meta=(
                UserStoreWorkerMetadata(tuple(accepted), tuple(accepted_discards))
                if accepted or accepted_discards
                else None
            ),
        )

    def apply_transfer_receipts(self, output: KVConnectorOutput) -> None:
        metadata = output.kv_connector_worker_meta
        if not isinstance(metadata, UserStoreWorkerMetadata):
            return
        for candidate in metadata.receipts:
            receipt = self._validate_receipt(candidate, None)
            if receipt is None:
                continue
            request_id = receipt.request_id
            if receipt.kind == "load":
                cancelled = request_id in self._cancelled_loads
                self._cancelled_loads.discard(request_id)
                load = self._loads.pop(request_id)
                if cancelled:
                    continue
                if receipt.success:
                    self._ready[request_id] = load.plan.manifest.num_tokens
                else:
                    self._failed_loads.add(request_id)
            else:
                save = self._saves[request_id]
                save.receipt = receipt
                self._released_saves.append((request_id, save.plan.block_ids))
                self._finish_save(save)
        for discard in metadata.discard_receipts:
            self._apply_discard_receipt(discard)
