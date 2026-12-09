# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Beam startup requirements shared by frontends and workers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from vllm_gr.config.models import GRConfig

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_gr.platforms.interface import GRPlatform


def is_user_store_connector(config: Any) -> bool:
    transfer = getattr(config, "kv_transfer_config", None)
    name = (
        transfer.get("kv_connector")
        if isinstance(transfer, Mapping)
        else getattr(transfer, "kv_connector", None)
    )
    return name == "UserStoreConnector"


def _validate_user_store_runtime(config: Any) -> None:
    from vllm_gr.v1.distributed.kv_transfer.user_store.connector import (
        read_user_store_config,
    )

    transfer = config.kv_transfer_config
    read_user_store_config(transfer)
    if not GRConfig.from_vllm_config(config).user_kv.enabled:
        raise ValueError("UserStoreConnector requires gr.user_kv.enabled")
    # The supported Ascend 0.34 runtime constructs its vendor V2 runner
    # directly. Native CUDA/MUSA runner selection flags do not control it.
    if getattr(getattr(config, "device_config", None), "device_type", None) != "npu":
        raise ValueError("UserStoreConnector requires Ascend ModelRunner V2")
    if getattr(transfer, "kv_connector_module_path", None) != (
        "vllm_gr.v1.distributed.kv_transfer.user_store.connector"
    ):
        raise ValueError("UserStoreConnector requires its vLLM-GR connector module path")
    if not getattr(config.scheduler_config, "disable_hybrid_kv_cache_manager", False):
        raise ValueError("UserStoreConnector requires disable_hybrid_kv_cache_manager=True")
    if getattr(getattr(config, "model_config", None), "enable_sleep_mode", False):
        raise ValueError("UserStoreConnector does not support sleep mode")


def require_beam_config(config: object) -> None:
    if GRConfig.from_vllm_config(config).beam_max_width is None:
        raise ValueError("Beam search requires gr.beam_width configured at engine startup")


def validate_gr_execution_config(config: Any) -> None:
    """Reject unsupported Asynchronous scheduling runtimes before native/Worker request allocation."""
    require_beam_config(config)
    validate_gr_execution_runtime(config)


def validate_user_kv_startup(config: VllmConfig, platform: GRPlatform) -> None:
    """Check static User KV requirements before native Worker startup."""
    platform.validate_user_kv_startup(config)
    validate_gr_execution_config(config)


def validate_gr_execution_runtime(config: Any) -> None:
    """Validate runtime capabilities after the persistent protocol is admitted."""
    if not config.scheduler_config.async_scheduling:
        raise ValueError("Asynchronous scheduling requires async_scheduling=True")
    if getattr(config.scheduler_config, "enable_chunked_prefill", False):
        raise ValueError("beam_search requires enable_chunked_prefill=False")
    if getattr(config.scheduler_config, "long_prefill_token_threshold", 0):
        raise ValueError("beam_search does not support partial Prefill scheduling")
    parallel = getattr(config, "parallel_config", None)
    for name in (
        "tensor_parallel_size",
        "pipeline_parallel_size",
        "data_parallel_size",
        "decode_context_parallel_size",
        "prefill_context_parallel_size",
    ):
        if getattr(parallel, name, 1) != 1:
            raise ValueError("Asynchronous scheduling requires TP/PP/DP/DCP/PCP=1")
    if getattr(parallel, "use_ubatching", False):
        raise ValueError("Asynchronous scheduling does not support microbatching")
    for name in ("speculative_config", "lora_config", "ec_transfer_config"):
        if getattr(config, name, None) is not None:
            raise ValueError(f"Asynchronous scheduling does not support {name}")
    if getattr(config, "kv_transfer_config", None) is not None:
        if not is_user_store_connector(config):
            raise ValueError("Asynchronous scheduling does not support kv_transfer_config")
        _validate_user_store_runtime(config)
    model = getattr(config, "model_config", None)
    if any(
        getattr(model, name, False)
        for name in ("is_encoder_decoder", "is_hybrid", "is_multimodal_model")
    ):
        raise ValueError("Asynchronous scheduling requires a uniform text decoder model")
    dtype = getattr(model, "dtype", None)
    if dtype is not None and str(dtype) not in ("torch.float16", "torch.bfloat16"):
        raise ValueError("Asynchronous scheduling requires FP16 or BF16")
    if getattr(model, "quantization", None) is not None:
        raise ValueError("Asynchronous scheduling does not support quantization")
