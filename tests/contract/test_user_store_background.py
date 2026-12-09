# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc,no-untyped-call"

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import Mock

import pytest
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason
from vllm.v1.outputs import KVConnectorOutput

from vllm_gr.v1.beam.dispatch import GR_STAGE_OUTPUT_ATTR
from vllm_gr.v1.core.sched.beam_async_scheduler import _begin_terminal_drain
from vllm_gr.v1.core.sched.beam_session import GRResourceStatus, GRSessionStatus
from vllm_gr.v1.core.sched.scheduler_patch import (
    _abort_gr_owner_waiting_for_save,
    _patch_scheduler_update_from_output,
)
from vllm_gr.v1.distributed.kv_transfer.user_store.connector import UserStoreConnector
from vllm_gr.v1.distributed.kv_transfer.user_store.protocol import (
    SnapshotKey,
    SnapshotManifest,
    SnapshotReceipt,
)
from vllm_gr.v1.distributed.kv_transfer.user_store.scheduler import (
    UserStoreDiscardReceipt,
    UserStoreMetadata,
    UserStoreWorkerMetadata,
)
from vllm_gr.v1.distributed.kv_transfer.user_store.store import SnapshotStoreError

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.kv_cache_interface import KVCacheConfig

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

_KEY = SnapshotKey("test", "salt", "user", "v1", 128, "a" * 64)


@pytest.fixture
def connector() -> UserStoreConnector:
    transfer = KVTransferConfig(
        kv_connector="UserStoreConnector",
        kv_role="kv_both",
        kv_load_failure_policy="recompute",
        kv_connector_extra_config={"store_backend": "local_host"},
    )
    return UserStoreConnector(
        cast("VllmConfig", SimpleNamespace(kv_transfer_config=transfer)),
        KVConnectorRole.SCHEDULER,
        cast("KVCacheConfig", object()),
    )


def test_acked_save_is_idle_after_source_release_until_beam_retires(
    connector: UserStoreConnector,
) -> None:
    scheduler = connector.user_store_scheduler
    assert scheduler is not None
    assert scheduler.queue_save("request", _KEY, 128, 128, (7,))
    assert scheduler.has_pending_save("request")
    assert connector.has_pending_push_work()
    (plan,) = scheduler.build_step_metadata().saves
    assert connector.has_pending_push_work()
    manifest = SnapshotManifest(_KEY, plan.generation, 128, 128, "layout", (32,), ("a" * 64,))
    receipt = SnapshotReceipt(
        plan.request_id, plan.operation_id, plan.generation, "save", plan.block_ids, True, manifest
    )
    output = KVConnectorOutput(kv_connector_worker_meta=UserStoreWorkerMetadata((receipt,)))
    connector.update_connector_output(scheduler.filter_output(output))
    assert not scheduler.has_pending_save("request")
    assert connector.has_pending_push_work()  # The scheduler still holds a source pin.
    assert scheduler.take_released_saves() == (("request", (7,)),)
    # Keep-pause can now go idle with the request still waiting to be retired.
    assert scheduler.build_step_metadata() == UserStoreMetadata()
    assert not connector.has_pending_push_work()
    assert scheduler.catalog.lookup(_KEY) is None
    scheduler.finish_populate("request", True)
    assert scheduler.catalog.lookup(_KEY) == manifest
    assert not connector.has_pending_push_work()


@pytest.fixture
def fused_populate(connector: UserStoreConnector) -> Any:
    store = connector.user_store_scheduler
    assert store is not None

    class NativeScheduler:
        def __init__(self) -> None:
            self.connector = connector
            native_request = SimpleNamespace(client_index=0)
            self.requests = {"request": native_request}
            self.session = SimpleNamespace(
                session_id="request",
                request=SimpleNamespace(items=(SimpleNamespace(request=native_request),)),
                request_ids=("request",),
                status=GRSessionStatus.RUNNING,
                resource_status=GRResourceStatus.RUNNING,
                issued_stages=3,
                owner_generation=1,
                worker_resources_allocated=True,
                terminal_result_pending=False,
                _pending_terminal_result=None,
                _terminal_emitted=False,
                _in_flight_dispatches={3},
                user_kv=SimpleNamespace(ref=SimpleNamespace(operation="populate")),
            )
            self._gr_owner = "request"
            self._gr_v1_sessions = {"request": self.session}
            self._gr_user_kv_cache = SimpleNamespace(
                publish=Mock(return_value=True), release=Mock()
            )
            self.freed = Mock()
            self.page = SimpleNamespace(block_id=7)
            self._gr_user_store_save_pins = {"request": (self.page,)}
            self.kv_cache_manager = SimpleNamespace(
                block_pool=SimpleNamespace(free_blocks=lambda blocks: self.freed(tuple(blocks)))
            )

        def update_gr_from_output(
            self,
            session: SimpleNamespace,
            scheduler_output: SimpleNamespace,
            model_runner_output: SimpleNamespace,
        ) -> SimpleNamespace:
            session._in_flight_dispatches.clear()
            session.worker_resources_allocated = False
            _begin_terminal_drain(session, model_runner_output.terminal)
            return SimpleNamespace(error=None)

        def update_from_output(
            self, scheduler_output: SimpleNamespace, model_runner_output: SimpleNamespace
        ) -> dict[int, EngineCoreOutputs]:
            kv_output = getattr(model_runner_output, "kv_connector_output", None)
            if kv_output is not None:
                connector.update_connector_output(kv_output)
            if not scheduler_output.total_num_scheduled_tokens:
                return {}
            # Native stop processing can retire the Request in the fused stage.
            self.requests.pop("request")
            return {
                0: EngineCoreOutputs(
                    outputs=[EngineCoreOutput("request", [0], finish_reason=FinishReason.LENGTH)],
                    finished_requests={"request"},
                )
            }

        def deliver_fused(self) -> dict[int, EngineCoreOutputs]:
            step = SimpleNamespace(total_num_scheduled_tokens=1)
            setattr(
                step,
                GR_STAGE_OUTPUT_ATTR,
                {"request": SimpleNamespace(owner_generation=1, dispatch_id=3)},
            )
            return self.update_from_output(
                step, SimpleNamespace(terminal=SimpleNamespace(failure=None))
            )

        def deliver_save(self, receipt: SnapshotReceipt) -> dict[int, EngineCoreOutputs]:
            return self.update_from_output(
                SimpleNamespace(total_num_scheduled_tokens=0),
                SimpleNamespace(
                    kv_connector_output=KVConnectorOutput(
                        kv_connector_worker_meta=UserStoreWorkerMetadata((receipt,))
                    )
                ),
            )

    _patch_scheduler_update_from_output(NativeScheduler)
    return NativeScheduler()


def _save_receipt(step: UserStoreMetadata, *, success: bool) -> SnapshotReceipt:
    (plan,) = step.saves
    manifest = (
        SnapshotManifest(_KEY, plan.generation, 128, 128, "layout", (32,), ("a" * 64,))
        if success
        else None
    )
    return SnapshotReceipt(
        "request", plan.operation_id, plan.generation, "save", (7,), success, manifest
    )


@pytest.mark.parametrize("outcome", ["stored", "failed", "invalidated"])
def test_fused_populate_terminal_waits_on_transfer_only_receipt(
    connector: UserStoreConnector, fused_populate: Any, outcome: str
) -> None:
    store = connector.user_store_scheduler
    assert store is not None
    assert store.queue_save("request", _KEY, 128, 128, (7,))

    pending = fused_populate.deliver_fused()[0]
    assert pending.outputs[0].finish_reason is None
    assert not pending.finished_requests
    assert not fused_populate.requests
    assert fused_populate._gr_owner == "request"
    assert store.catalog.lookup(_KEY) is None
    fused_populate.freed.assert_not_called()

    receipt = _save_receipt(store.build_step_metadata(), success=outcome != "failed")
    if outcome == "invalidated":
        assert not store.invalidate_snapshot(_KEY.version_key)
    complete = fused_populate.deliver_save(receipt)[0]
    assert complete.finished_requests == {"request"}
    assert complete.outputs[0].finish_reason == FinishReason.LENGTH
    assert complete.outputs[0].kv_transfer_params["gr_batch_result"].failure is None
    assert store.catalog.lookup(_KEY) == (receipt.manifest if outcome == "stored" else None)
    assert not fused_populate._gr_v1_sessions
    assert not fused_populate.deliver_save(receipt)
    fused_populate.freed.assert_called_once_with((fused_populate.page,))


@pytest.mark.parametrize("dispatched", [True, False])
def test_abort_fused_populate_after_native_removes_request(
    connector: UserStoreConnector, fused_populate: Any, dispatched: bool
) -> None:
    store = connector.user_store_scheduler
    assert store is not None
    assert store.queue_save("request", _KEY, 128, 128, (7,))
    fused_populate.deliver_fused()
    assert not fused_populate.requests
    receipt = _save_receipt(store.build_step_metadata(), success=True) if dispatched else None
    _abort_gr_owner_waiting_for_save(fused_populate, ["request"])
    assert not fused_populate._gr_v1_sessions
    if receipt is not None:
        fused_populate.freed.assert_not_called()
        assert not fused_populate.deliver_save(receipt)
    fused_populate.freed.assert_called_once_with((fused_populate.page,))
    assert store.catalog.lookup(_KEY) is None


def test_fused_populate_uses_save_acknowledged_before_terminal(
    connector: UserStoreConnector,
    fused_populate: Any,
) -> None:
    store = connector.user_store_scheduler
    assert store is not None
    assert store.queue_save("request", _KEY, 128, 128, (7,))
    receipt = _save_receipt(store.build_step_metadata(), success=True)
    assert not fused_populate.deliver_save(receipt)
    assert store.catalog.lookup(_KEY) is None
    complete = fused_populate.deliver_fused()[0]
    assert complete.finished_requests == {"request"}
    assert complete.outputs[0].finish_reason == FinishReason.LENGTH
    assert store.catalog.lookup(_KEY) == receipt.manifest
    fused_populate.freed.assert_called_once_with((fused_populate.page,))


def test_fused_populate_without_queued_save_finalizes_immediately(fused_populate: Any) -> None:
    fused_populate._gr_user_store_save_pins.clear()
    complete = fused_populate.deliver_fused()[0]
    assert complete.finished_requests == {"request"}
    assert complete.outputs[0].finish_reason == FinishReason.LENGTH
    assert not fused_populate._gr_v1_sessions
    fused_populate.freed.assert_not_called()


def _discard_result(*receipts: UserStoreDiscardReceipt) -> KVConnectorOutput:
    return KVConnectorOutput(kv_connector_worker_meta=UserStoreWorkerMetadata((), receipts))


def test_discard_retries_after_worker_exception_and_ignores_old_ack(
    connector: UserStoreConnector, monkeypatch: pytest.MonkeyPatch
) -> None:
    scheduler = connector.user_store_scheduler
    assert scheduler is not None
    assert scheduler.catalog.commit(
        SnapshotManifest(_KEY, "original", 128, 128, "layout", (32,), ("a" * 64,)), 0
    )
    assert scheduler.reset_cache()
    discard = Mock(side_effect=[SnapshotStoreError("transient Mooncake remove failure"), True])
    monkeypatch.setattr(connector, "_worker", SimpleNamespace(discard=discard))

    def run_worker_step(step: UserStoreMetadata) -> UserStoreDiscardReceipt:
        monkeypatch.setattr(connector, "_get_connector_metadata", lambda: step)
        connector.start_load_kv(cast("ForwardContext", None))
        metadata = connector.build_connector_worker_meta()
        assert isinstance(metadata, UserStoreWorkerMetadata)
        assert not metadata.receipts
        (receipt,) = metadata.discard_receipts
        assert connector.build_connector_worker_meta() is None
        return receipt

    first_step = scheduler.build_step_metadata()
    (first,) = first_step.discards
    assert scheduler.build_step_metadata() == UserStoreMetadata()
    receipt = run_worker_step(first_step)
    assert receipt.generation == first.generation == "original"
    assert receipt.operation_id == first.operation_id
    assert not receipt.success
    connector.update_connector_output(scheduler.filter_output(_discard_result(receipt, receipt)))
    assert connector.has_pending_push_work()

    retry_step = scheduler.build_step_metadata()
    (retry,) = retry_step.discards
    assert retry.generation == first.generation
    assert retry.operation_id != first.operation_id
    assert retry.attempt == first.attempt + 1
    old_success = _discard_result(replace(receipt, success=True))
    assert scheduler.filter_output(old_success).kv_connector_worker_meta is None
    connector.update_connector_output(old_success)
    assert connector.has_pending_push_work()
    assert scheduler.build_step_metadata() == UserStoreMetadata()

    accepted = run_worker_step(retry_step)
    assert accepted.success
    connector.update_connector_output(scheduler.filter_output(_discard_result(receipt, accepted)))
    connector.update_connector_output(_discard_result(accepted))
    assert not connector.has_pending_push_work()
    assert scheduler.build_step_metadata() == UserStoreMetadata()
    assert [call.args for call in discard.call_args_list] == [("original",), ("original",)]


def test_worker_deferred_discard_retires_step_without_claiming_deletion(
    connector: UserStoreConnector, monkeypatch: pytest.MonkeyPatch
) -> None:
    scheduler = connector.user_store_scheduler
    assert scheduler is not None
    manifest = SnapshotManifest(_KEY, "original", 128, 128, "layout", (32,), ("a" * 64,))
    assert scheduler.catalog.commit(manifest, 0)
    assert scheduler.reset_cache()
    assert scheduler.catalog.lookup(_KEY) is None
    worker = Mock()
    worker.discard.return_value = False
    monkeypatch.setattr(connector, "_worker", worker)
    step = scheduler.build_step_metadata()
    (plan,) = step.discards
    monkeypatch.setattr(connector, "_get_connector_metadata", lambda: step)
    connector.start_load_kv(cast("ForwardContext", None))
    metadata = connector.build_connector_worker_meta()
    assert isinstance(metadata, UserStoreWorkerMetadata)
    (receipt,) = metadata.discard_receipts
    assert receipt.operation_id == plan.operation_id
    assert not receipt.success
    assert receipt.deferred
    worker.discard.assert_called_once_with("original")

    connector.update_connector_output(scheduler.filter_output(_discard_result(receipt)))
    assert not connector.has_pending_push_work()
    assert scheduler.build_step_metadata() == UserStoreMetadata()


def test_discard_retry_budget_reaches_idle_on_permanent_failure(
    connector: UserStoreConnector, caplog: pytest.LogCaptureFixture
) -> None:
    scheduler = connector.user_store_scheduler
    assert scheduler is not None
    assert scheduler.catalog.commit(
        SnapshotManifest(_KEY, "original", 128, 128, "layout", (32,), ("a" * 64,)), 0
    )
    assert scheduler.reset_cache()
    for attempt in range(1, 4):
        (plan,) = scheduler.build_step_metadata().discards
        assert plan.attempt == attempt
        receipt = UserStoreDiscardReceipt(plan.generation, plan.operation_id, False, "still busy")
        connector.update_connector_output(scheduler.filter_output(_discard_result(receipt)))
    assert "discard exhausted 3 attempts" in caplog.text
    assert not connector.has_pending_push_work()
    assert scheduler.build_step_metadata() == UserStoreMetadata()
