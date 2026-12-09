# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CUDA platform extensions for GR."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.platforms.cuda import CudaPlatform, CudaPlatformBase

from .. import cuda_family, cuda_platform_plugin, get_vendor_platform
from ..interface import GRPlatform

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.executor.abstract import Executor

    from vllm_gr.v1.core.user_kv_cache import UserKVGraphPolicy


class CudaGRPlatform(GRPlatform, CudaPlatform):
    native_platform_type = CudaPlatformBase
    backend_id = "cuda"
    beam_attention_backend_cls = (
        "vllm_gr.v1.attention.backends.cuda.beam_attn.CudaBeamAttentionBackend"
    )
    canonical_constraint_backend = cuda_family.CANONICAL_CONSTRAINT_BACKEND
    supports_online_trie_reload = True
    default_worker_decision = cuda_family.DEFAULT_WORKER_DECISION
    supports_unconstrained = cuda_family.SUPPORTS_UNCONSTRAINED
    supports_dynamic_width = cuda_family.SUPPORTS_DYNAMIC_WIDTH
    supports_short_suffix_attention = True

    @classmethod
    def reset_global_graph_pool(cls) -> None:
        # Wrappers imported before the worker installed the GR platform may
        # still capture through the vendor class. vLLM resets the current
        # class at shutdown, which otherwise shadows the old pool on its base.
        super().reset_global_graph_pool()
        vendor = get_vendor_platform()
        if isinstance(vendor, CudaPlatformBase) and not isinstance(vendor, GRPlatform):
            vendor.reset_global_graph_pool()

    def get_gr_worker_cls(self) -> str:
        return cuda_family.WORKER_CLS

    def check_and_update_gr_config(self, config: VllmConfig) -> None:
        cuda_family.check_and_update_gr_config(config, "CUDA")

    def check_environment(self) -> dict[str, str]:
        from ..compat import check_vllm_runtime

        if cuda_platform_plugin() is None:
            raise RuntimeError("CUDA integration requires the native CUDA platform")

        report = check_vllm_runtime()
        report["platform"] = "cuda"
        return report

    def validate_user_kv_startup(self, config: VllmConfig) -> None:
        from .user_kv import validate_cuda_user_kv_startup

        validate_cuda_user_kv_startup(config)

    def get_user_kv_graph_policy(self, executor: Executor) -> UserKVGraphPolicy:
        from .user_kv import load_cuda_user_kv_graph_policy

        return load_cuda_user_kv_graph_policy(executor)
