# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Startup boundary for the opt-in Ascend V2 UserStoreConnector."""

from types import SimpleNamespace

import pytest

from vllm_gr.config.execution import validate_gr_execution_runtime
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


@pytest.mark.parametrize("store_backend", ["local_host", "mooncake_store"])  # type: ignore[misc]
def test_admits_configured_ascend_v2_store(runtime: SimpleNamespace, store_backend: str) -> None:
    runtime.kv_transfer_config.kv_connector_extra_config["store_backend"] = store_backend
    validate_gr_execution_runtime(runtime)


@pytest.mark.parametrize(  # type: ignore[misc]
    ("section", "name", "invalid", "message"),
    [
        (None, "_vllm_gr_parsed_config", GRConfig(), "requires gr.user_kv.enabled"),
        ("device_config", "device_type", "cuda", "requires Ascend ModelRunner V2"),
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


def test_connector_disables_native_sleep_mode(runtime: SimpleNamespace) -> None:
    assert not UserStoreConnector.supports_sleep_mode(runtime.kv_transfer_config)


def test_mooncake_missing_config_names_supported_options(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MOONCAKE_CONFIG_PATH", raising=False)
    with pytest.raises(
        ValueError, match="^Set config_path or MOONCAKE_CONFIG_PATH for mooncake_store$"
    ):
        MooncakeSnapshotStore()
