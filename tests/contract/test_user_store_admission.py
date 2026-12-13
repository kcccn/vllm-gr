# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Startup boundary for the opt-in UserStoreConnector."""

from types import SimpleNamespace

import pytest

from vllm_gr.config.execution import validate_gr_execution_runtime, validate_user_kv_startup
from vllm_gr.config.models import GRConfig, UserKVConfig
from vllm_gr.v1.distributed.kv_transfer.user_store.backends.mooncake_store import (
    MooncakeSnapshotStore,
)
from vllm_gr.v1.distributed.kv_transfer.user_store.connector import UserStoreConnector

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.fixture  # type: ignore[misc]
def runtime() -> SimpleNamespace:
    return SimpleNamespace(
        _vllm_gr_parsed_config=GRConfig(
            user_kv=UserKVConfig(enabled=True, namespace="test", max_users=1, max_blocks=1)
        ),
        device_config=SimpleNamespace(device_type="npu"),
        model_config=SimpleNamespace(enable_sleep_mode=False),
        scheduler_config=SimpleNamespace(
            async_scheduling=True, disable_hybrid_kv_cache_manager=True
        ),
        kv_transfer_config=SimpleNamespace(
            kv_connector="UserStoreConnector",
            kv_connector_module_path="vllm_gr.v1.distributed.kv_transfer.user_store.connector",
            kv_role="kv_both",
            kv_load_failure_policy="recompute",
            kv_connector_extra_config={"store_backend": "local_host"},
        ),
    )


@pytest.mark.parametrize("device_type", ["npu", "cuda", "third"])  # type: ignore[misc]
@pytest.mark.parametrize("store_backend", ["local_host", "mooncake_store"])  # type: ignore[misc]
def test_admits_configured_v2_store(
    runtime: SimpleNamespace, store_backend: str, device_type: str
) -> None:
    runtime.device_config.device_type = device_type
    runtime.kv_transfer_config.kv_connector_extra_config["store_backend"] = store_backend
    validate_gr_execution_runtime(runtime)


@pytest.mark.parametrize(  # type: ignore[misc]
    ("section", "name", "invalid", "message"),
    [
        (None, "_vllm_gr_parsed_config", GRConfig(), "requires gr.user_kv.enabled"),
        ("model_config", "enable_sleep_mode", True, "does not support sleep mode"),
        ("scheduler_config", "disable_hybrid_kv_cache_manager", False, "disable_hybrid"),
        ("kv_transfer_config", "kv_connector", "OtherConnector", "does not support kv_transfer"),
        ("kv_transfer_config", "kv_connector_module_path", "wrong", "connector module path"),
        ("kv_transfer_config", "kv_load_failure_policy", "fail", "load_failure_policy"),
        (
            "kv_transfer_config",
            "kv_connector_extra_config",
            None,
            "store_backend must be local_host or mooncake_store",
        ),
    ],
)
def test_rejects_unsupported_user_store_runtime(
    runtime: SimpleNamespace, section: str | None, name: str, invalid: object, message: str
) -> None:
    owner = runtime if section is None else getattr(runtime, section)
    setattr(owner, name, invalid)
    with pytest.raises(ValueError, match=message):
        validate_gr_execution_runtime(runtime)


def test_cuda_platform_routes_user_store_startup_and_transfer(runtime: SimpleNamespace) -> None:
    import torch
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec

    from tests.helpers.rocm_platform import RocmGRPlatform
    from vllm_gr.platforms.cuda.platform import CudaGRPlatform
    from vllm_gr.platforms.interface import UnspecifiedGRPlatform
    from vllm_gr.v1.worker.cuda.user_store_transfer import CudaUserStoreTransfer

    platform = object.__new__(CudaGRPlatform)
    with pytest.raises(ValueError, match="requires CUDA ModelRunner V2"):
        platform.validate_user_store_startup(runtime)
    runtime.device_config.device_type = "cuda"
    platform.validate_user_store_startup(runtime)
    runtime.weight_transfer_config = SimpleNamespace(backend="nccl")
    with pytest.raises(ValueError, match="weight_transfer_config"):
        platform.validate_user_store_startup(runtime)
    runtime.weight_transfer_config = None
    with pytest.raises(ValueError, match="not supported on this platform"):
        UnspecifiedGRPlatform().validate_user_store_startup(runtime)
    with pytest.raises(ValueError, match="not supported on this platform"):
        object.__new__(RocmGRPlatform).validate_user_store_startup(runtime)

    def config(block_size: int) -> KVCacheConfig:
        spec = FullAttentionSpec(
            block_size=block_size, num_kv_heads=2, head_size=8, dtype=torch.float16
        )
        return KVCacheConfig(
            num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[KVCacheGroupSpec(["l"], spec)]
        )

    assert isinstance(platform.create_user_store_transfer(config(16)), CudaUserStoreTransfer)
    with pytest.raises(ValueError, match="multiple of 16"):
        platform.create_user_store_transfer(config(8))


def test_cuda_v2_rejects_weight_reload_with_user_store(runtime: SimpleNamespace) -> None:
    from unittest.mock import Mock

    import torch

    from vllm_gr.v1.worker.cuda.v2.model_runner import CudaGRModelRunnerV2
    from vllm_gr.v1.worker.cuda.worker import CudaGRWorker

    runtime.device_config.device_type = "cuda"
    runner = object.__new__(CudaGRModelRunnerV2)
    runner.vllm_config = runtime
    with pytest.raises(ValueError, match="requires an engine restart"):
        runner.reload_weights()

    model = torch.nn.Linear(2, 2, bias=False)
    torch.nn.init.ones_(model.weight)
    worker = object.__new__(CudaGRWorker)
    worker.vllm_config = runtime
    worker.model_runner = SimpleNamespace(get_model=lambda: model)
    worker.weight_transfer_engine = Mock()
    worker._weight_update_active = False
    for is_draft in (False, True):
        with pytest.raises(ValueError, match="requires an engine restart"):
            worker._start_weight_update(is_draft=is_draft)
    worker.weight_transfer_engine.start_weight_update.assert_not_called()
    assert not worker._weight_update_active

    with pytest.raises(ValueError, match="requires an engine restart"):
        worker.reset_weights()
    assert torch.equal(model.weight, torch.ones(2, 2))


def test_connector_disables_native_sleep_mode(runtime: SimpleNamespace) -> None:
    assert not UserStoreConnector.supports_sleep_mode(runtime.kv_transfer_config)


def test_mooncake_missing_config_names_supported_options(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MOONCAKE_CONFIG_PATH", raising=False)
    with pytest.raises(
        ValueError, match="^Set config_path or MOONCAKE_CONFIG_PATH for mooncake_store$"
    ):
        MooncakeSnapshotStore()


def _third_party_runtime(runtime: SimpleNamespace, *, device_type: str) -> SimpleNamespace:
    runtime._vllm_gr_parsed_config = GRConfig(
        beam_max_width=8,
        user_kv=UserKVConfig(enabled=True, namespace="test", max_users=1, max_blocks=2),
    )
    runtime.device_config.device_type = device_type
    return runtime


def test_third_platform_residency_without_snapshot(
    monkeypatch: pytest.MonkeyPatch, runtime: SimpleNamespace
) -> None:
    import torch
    from vllm.v1.kv_cache_interface import FullAttentionSpec

    from vllm_gr import platforms
    from vllm_gr.platforms.interface import GRPlatform
    from vllm_gr.v1.engine.user_kv_init import init_user_kv_cache

    policy = SimpleNamespace()

    class ResidencyOnlyPlatform(GRPlatform):
        backend_id = "third"
        device_type = "third"

        def validate_user_kv_startup(self, config: object) -> None:
            pass

        def get_user_kv_graph_policy(self, executor: object) -> object:
            return policy

    platform = ResidencyOnlyPlatform()
    cfg = _third_party_runtime(runtime, device_type="third")
    cfg.kv_transfer_config = None
    validate_user_kv_startup(cfg, platform)

    spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=32, dtype=torch.float16)
    scheduler = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=16),
        kv_cache_manager=SimpleNamespace(
            enable_caching=True,
            block_pool=SimpleNamespace(num_gpu_blocks=8),
            kv_cache_config=SimpleNamespace(kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec)]),
        ),
    )
    engine = SimpleNamespace(scheduler=scheduler, model_executor=SimpleNamespace())
    monkeypatch.setattr(platforms, "get_current_gr_platform", lambda required=True: platform)
    init_user_kv_cache(engine, cfg._vllm_gr_parsed_config)
    assert scheduler._gr_user_kv_cache.graph_policy is policy

    cfg.kv_transfer_config = SimpleNamespace(
        kv_connector="UserStoreConnector",
        kv_connector_module_path="vllm_gr.v1.distributed.kv_transfer.user_store.connector",
        kv_role="kv_both",
        kv_load_failure_policy="recompute",
        kv_connector_extra_config={"store_backend": "local_host"},
    )
    with pytest.raises(ValueError, match="not supported on this platform"):
        validate_user_kv_startup(cfg, platform)


def test_third_platform_snapshot_round_trip(
    monkeypatch: pytest.MonkeyPatch, runtime: SimpleNamespace
) -> None:
    from collections.abc import Mapping

    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    from vllm_gr import platforms
    from vllm_gr.platforms.interface import GRPlatform
    from vllm_gr.v1.distributed.kv_transfer.user_store.protocol import (
        SnapshotKey,
        SnapshotLoadPlan,
        SnapshotSavePlan,
    )

    class FakeTransfer:
        layout_id = "third-layout"

        def __init__(self) -> None:
            self.kv_caches: Mapping[str, object] = {}
            self.restored: dict[tuple[int, ...], tuple[bytes, ...]] = {}

        def register_kv_caches(self, kv_caches: Mapping[str, object]) -> None:
            self.kv_caches = kv_caches

        def payload_sizes(self, block_ids: tuple[int, ...], block_size: int) -> tuple[int, ...]:
            assert block_size == 16
            return (len(block_ids) * 4,)

        def copy_to_host(self, block_ids: tuple[int, ...]) -> tuple[bytes, ...]:
            return (b"abcd" * len(block_ids),)

        def copy_from_host(self, block_ids: tuple[int, ...], payloads: tuple[bytes, ...]) -> None:
            self.restored[block_ids] = payloads

    transfer = FakeTransfer()
    created: list[object] = []

    class SnapshotPlatform(GRPlatform):
        backend_id = "third"
        device_type = "third"

        def validate_user_kv_startup(self, config: object) -> None:
            pass

        def validate_user_store_startup(self, config: object) -> None:
            pass

        def create_user_store_transfer(self, kv_cache_config: object) -> object:
            created.append(kv_cache_config)
            return transfer

    platform = SnapshotPlatform()
    cfg = _third_party_runtime(runtime, device_type="third")
    validate_user_kv_startup(cfg, platform)

    monkeypatch.setattr(platforms, "get_current_gr_platform", lambda required=True: platform)
    scheduler_conn = UserStoreConnector(cfg, KVConnectorRole.SCHEDULER, None)
    assert created == []
    assert scheduler_conn.user_store_scheduler is not None

    worker_conn = UserStoreConnector(cfg, KVConnectorRole.WORKER, SimpleNamespace(num_blocks=8))
    assert len(created) == 1
    assert worker_conn._worker is not None
    worker_conn.register_kv_caches({"layer0": object()})
    assert "layer0" in transfer.kv_caches

    key = SnapshotKey("scope", None, "uid", "v1", 32, "0" * 64)
    save = SnapshotSavePlan("producer", "write-1", key, "gen-1", 32, 16, (1, 3))
    save_receipt = worker_conn._worker.stage_snapshot(save)
    assert save_receipt.success
    assert save_receipt.manifest is not None
    assert save_receipt.manifest.layout_id == "third-layout"

    load = SnapshotLoadPlan("consumer", "read-1", save_receipt.manifest, (2, 5))
    load_receipt = worker_conn._worker.restore_snapshot(load)
    assert load_receipt.success
    assert transfer.restored[(2, 5)] == (b"abcdabcd",)

    worker_conn.shutdown()
    assert worker_conn._worker is None


def test_cuda_device_string_does_not_grant_snapshot(runtime: SimpleNamespace) -> None:
    from vllm_gr.platforms.interface import GRPlatform

    class CudaNamedResidencyOnlyPlatform(GRPlatform):
        backend_id = "cuda-variant"
        device_type = "cuda"

        def validate_user_kv_startup(self, config: object) -> None:
            pass

    platform = CudaNamedResidencyOnlyPlatform()
    cfg = _third_party_runtime(runtime, device_type="cuda")
    cfg.kv_transfer_config = None
    validate_user_kv_startup(cfg, platform)

    cfg.kv_transfer_config = SimpleNamespace(
        kv_connector="UserStoreConnector",
        kv_connector_module_path="vllm_gr.v1.distributed.kv_transfer.user_store.connector",
        kv_role="kv_both",
        kv_load_failure_policy="recompute",
        kv_connector_extra_config={"store_backend": "local_host"},
    )
    with pytest.raises(ValueError, match="not supported on this platform"):
        validate_user_kv_startup(cfg, platform)


def test_cuda_disjoint_page_storage_edge_cases() -> None:
    from vllm_gr.v1.worker.cuda.user_store_transfer import _has_disjoint_page_storage

    # Disjoint single-block and interleaved multi-block ranges pass.
    assert _has_disjoint_page_storage([(0, 16, 4, 1), (4, 16, 4, 1)])
    assert _has_disjoint_page_storage([(0, 16, 4, 4), (4, 16, 4, 4), (8, 16, 4, 4)])
    # Wrap-around overlap (m0 + 1): layer 0 page 1 [16, 20) overlaps layer 1 page 0 [14, 18).
    assert not _has_disjoint_page_storage([(0, 16, 4, 2), (14, 16, 4, 2)])
    assert not _has_disjoint_page_storage([(14, 16, 4, 2), (0, 16, 4, 2)])
    # Single-block overlap and conservative rejection for mismatched strides / span > stride.
    assert not _has_disjoint_page_storage([(0, 16, 4, 1), (2, 16, 4, 1)])
    assert not _has_disjoint_page_storage([(0, 4, 1, 2), (1, 6, 1, 2)])
    assert not _has_disjoint_page_storage([(0, 4, 6, 2), (2, 4, 6, 2)])
