# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""vLLM V1 hooks for whole-snapshot user-history KV transfer."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorTransferResults,
    KVConnectorWorkerMetadata,
)

from vllm_gr.v1.distributed.kv_transfer.user_store.protocol import SnapshotReceipt
from vllm_gr.v1.distributed.kv_transfer.user_store.scheduler import (
    UserStoreDiscardReceipt,
    UserStoreMetadata,
    UserStoreScheduler,
    UserStoreWorkerMetadata,
)

if TYPE_CHECKING:
    import torch
    from vllm.config import VllmConfig
    from vllm.config.kv_transfer import KVTransferConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.attention.backend import AttentionMetadata
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request

    from vllm_gr.v1.distributed.kv_transfer.user_store.store import SnapshotStore
    from vllm_gr.v1.distributed.kv_transfer.user_store.worker import UserStoreWorker

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class UserStoreConfig:
    store_backend: Literal["local_host", "mooncake_store"]
    max_snapshot_bytes: int
    capacity_bytes: int | None
    config_path: str | None


def _positive_bytes(config: dict[str, Any], name: str, default: int) -> int:
    value = config.get(name, default)
    if type(value) is not int or value <= 0:
        raise ValueError(f"UserStoreConnector {name} must be a positive integer")
    return value


def read_user_store_config(transfer_config: KVTransferConfig | None) -> UserStoreConfig | None:
    if transfer_config is None or transfer_config.kv_connector != "UserStoreConnector":
        return None
    if transfer_config.kv_role != "kv_both":
        raise ValueError("UserStoreConnector requires kv_role='kv_both'")
    if getattr(transfer_config, "kv_load_failure_policy", "fail") != "recompute":
        raise ValueError("UserStoreConnector requires kv_load_failure_policy='recompute'")
    config = transfer_config.kv_connector_extra_config or {}
    backend = config.get("store_backend")
    if backend not in ("local_host", "mooncake_store"):
        raise ValueError("UserStoreConnector store_backend must be local_host or mooncake_store")
    allowed = {"store_backend", "max_snapshot_bytes"}
    allowed.add("capacity_bytes" if backend == "local_host" else "config_path")
    unknown = config.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown UserStoreConnector options: {sorted(unknown)}")
    max_snapshot_bytes = _positive_bytes(config, "max_snapshot_bytes", 256 << 20)
    if backend == "local_host":
        capacity_bytes = _positive_bytes(config, "capacity_bytes", 1 << 30)
        return UserStoreConfig(
            "local_host", min(max_snapshot_bytes, capacity_bytes), capacity_bytes, None
        )
    config_path = config.get("config_path")
    if config_path is not None and (not isinstance(config_path, str) or not config_path.strip()):
        raise ValueError("UserStoreConnector config_path must be a nonempty path")
    return UserStoreConfig("mooncake_store", max_snapshot_bytes, None, config_path)


def has_user_store_step_work(scheduler_output: SchedulerOutput) -> bool:
    metadata = scheduler_output.kv_connector_metadata
    return isinstance(metadata, UserStoreMetadata) and bool(
        metadata.loads or metadata.saves or metadata.discards
    )


class UserStoreConnector(KVConnectorBase_V1):
    """Adapt the native scheduler and worker roles to the user snapshot store."""

    @classmethod
    def supports_sleep_mode(cls, kv_transfer_config: KVTransferConfig) -> bool:
        # Snapshot transfer holds registered views of the active KV allocation.
        return False

    def __init__(
        self, vllm_config: VllmConfig, role: KVConnectorRole, kv_cache_config: KVCacheConfig
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        config = read_user_store_config(vllm_config.kv_transfer_config)
        if config is None:
            raise ValueError("Missing UserStoreConnector configuration")
        self.user_store_scheduler: UserStoreScheduler | None = None
        self._worker: UserStoreWorker | None = None
        self._receipts: list[SnapshotReceipt] = []
        self._discard_receipts: list[UserStoreDiscardReceipt] = []
        if role == KVConnectorRole.SCHEDULER:
            self.user_store_scheduler = UserStoreScheduler()
        else:
            from vllm_gr.v1.distributed.kv_transfer.user_store.worker import (
                UserStoreWorker,
            )
            from vllm_gr.v1.worker.npu.user_store_transfer import (
                AscendUserStoreTransfer,
            )

            transfer = AscendUserStoreTransfer(kv_cache_config)
            store: SnapshotStore
            if config.store_backend == "local_host":
                from vllm_gr.v1.distributed.kv_transfer.user_store.backends.local_host import (
                    LocalHostSnapshotStore,
                )

                assert config.capacity_bytes is not None
                store = LocalHostSnapshotStore(config.capacity_bytes)
            else:
                from vllm_gr.v1.distributed.kv_transfer.user_store.backends.mooncake_store import (
                    MooncakeSnapshotStore,
                )

                store = MooncakeSnapshotStore(config.config_path)
            self._worker = UserStoreWorker(
                store,
                transfer,
                max_snapshot_bytes=config.max_snapshot_bytes,
            )

    @property
    def requires_kv_delivery(self) -> bool:
        return False

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        assert self._worker is not None
        self._worker.register_kv_caches(kv_caches)

    def start_load_kv(self, forward_context: ForwardContext, **kwargs: Any) -> None:
        assert self._worker is not None
        metadata = cast(UserStoreMetadata, self._get_connector_metadata())
        for load in metadata.loads:
            self._receipts.append(self._worker.restore_snapshot(load))
        # Complete transfer-only saves within this step. Sources are from an
        # earlier Prefill and remain pinned until the scheduler sees the receipt.
        for save in metadata.saves:
            self._receipts.append(self._worker.stage_snapshot(save))
        for discard in metadata.discards:
            try:
                complete = self._worker.discard(discard.generation)
            except Exception as error:
                result = UserStoreDiscardReceipt(
                    discard.generation, discard.operation_id, False, str(error)
                )
                logger.warning(
                    "Could not discard user-store generation %s on attempt %d",
                    discard.generation,
                    discard.attempt,
                    exc_info=True,
                )
            else:
                result = UserStoreDiscardReceipt(
                    discard.generation, discard.operation_id, complete, deferred=not complete
                )
            self._discard_receipts.append(result)

    def wait_for_layer_load(self, layer_name: str) -> None:
        return

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs: Any,
    ) -> None:
        return

    def wait_for_save(self) -> None:
        return

    def get_transfer_results(self, finished_req_ids: set[str]) -> KVConnectorTransferResults:
        # GR produces native request-ID signals only after validating receipts.
        return KVConnectorTransferResults()

    def build_connector_worker_meta(self) -> KVConnectorWorkerMetadata | None:
        if not self._receipts and not self._discard_receipts:
            return None
        result = UserStoreWorkerMetadata(tuple(self._receipts), tuple(self._discard_receipts))
        self._receipts.clear()
        self._discard_receipts.clear()
        return result

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        assert self.user_store_scheduler is not None
        return self.user_store_scheduler.matched_tokens(request.request_id, num_computed_tokens)

    def update_state_after_alloc(
        self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int
    ) -> None:
        assert self.user_store_scheduler is not None
        allocated: tuple[int, ...] = ()
        if num_external_tokens:
            (group_ids,) = blocks.get_block_ids()
            allocated = tuple(group_ids)
        self.user_store_scheduler.bind_restore_plan(
            request.request_id, request, num_external_tokens, allocated
        )

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> KVConnectorMetadata:
        assert self.user_store_scheduler is not None
        if scheduler_output.total_num_scheduled_tokens:
            return UserStoreMetadata()
        return self.user_store_scheduler.build_step_metadata()

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        assert self.user_store_scheduler is not None
        self.user_store_scheduler.apply_transfer_receipts(connector_output)

    def has_pending_push_work(self) -> bool:
        scheduler = self.user_store_scheduler
        return scheduler is not None and scheduler.has_pending_work()

    def request_finished(
        self, request: Request, block_ids: list[int]
    ) -> tuple[bool, dict[str, Any] | None]:
        assert self.user_store_scheduler is not None
        self.user_store_scheduler.finish_request(request.request_id)
        # Native WAITING_FOR_REMOTE_KVS drains receives before freeing the
        # target. GR holds a distinct block reference for pending saves.
        return False, None

    def reset_cache(self) -> bool:
        assert self.user_store_scheduler is not None
        return self.user_store_scheduler.reset_cache()

    def shutdown(self) -> None:
        # The native V2 wrapper can retain the connector after shutdown.
        worker = self._worker
        self._worker = None
        if worker is not None:
            worker.close()
