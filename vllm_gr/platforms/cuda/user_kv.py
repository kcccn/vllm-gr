# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CUDA ModelRunner V2 startup and captured shapes for managed user history."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from vllm_gr.config import GRConfig

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.executor.abstract import Executor


@dataclass(frozen=True, slots=True)
class CudaUserKVGraphPolicy:
    buckets: tuple[int, ...]
    max_kv_len: int
    decode_width: int

    def validate_decode_width(self, width: int) -> None:
        if width != self.decode_width:
            raise ValueError("user_kv requires the startup CUDA B=1 Beam width")

    def validate_beam_params(self, params: Any) -> None:
        if getattr(params, "per_parent_beam_widths", None) is not None:
            raise ValueError("CUDA user_kv does not support per_parent_beam_widths")

    def validate_prefill(self, query_tokens: int, kv_tokens: int) -> None:
        # Match GRPrefillCudaGraphManager.dispatch on the captured B=1 FULL grid.
        i = bisect_left(self.buckets, query_tokens)
        if not (0 < query_tokens <= kv_tokens <= self.max_kv_len and i < len(self.buckets)):
            raise ValueError(
                f"user_kv has no CUDA Prefill capture for Q={query_tokens}, KV={kv_tokens}"
            )


def validate_cuda_user_kv_startup(config: VllmConfig) -> None:
    if config.device_config.device_type != "cuda" or config.parallel_config.world_size != 1:
        raise ValueError("gr.user_kv requires a single CUDA rank")
    gr = GRConfig.from_vllm_config(config)
    if (
        config.model_config.enforce_eager
        or not gr.deployment.prefill_graph_enabled
        or (gr.beam_max_decode_steps > 1 and not gr.beam_graph_enabled)
    ):
        raise ValueError("gr.user_kv requires CUDA Prefill and Beam graphs")
    if 1 not in gr.deployment.beam_batch_sizes:
        raise ValueError("gr.user_kv requires B=1 in gr.beam_batch_sizes")
    if gr.deployment.dense_prefill != "off":
        raise ValueError("gr.user_kv requires dense_prefill=off")


def validate_cuda_user_store_startup(config: VllmConfig) -> None:
    if getattr(getattr(config, "device_config", None), "device_type", None) != "cuda":
        raise ValueError("UserStoreConnector requires CUDA ModelRunner V2")
    if getattr(config, "weight_transfer_config", None) is not None:
        raise ValueError("UserStoreConnector does not support weight_transfer_config")


def load_cuda_user_kv_graph_policy(executor: Executor) -> CudaUserKVGraphPolicy:
    reports: list[Any] = executor.collective_rpc("get_gr_beam_graph_runtime_stats")
    if not isinstance(reports, (list, tuple)) or len(reports) != 1:
        raise ValueError("gr.user_kv requires one CUDA Worker graph report")
    stats = reports[0]
    if not isinstance(stats, Mapping) or stats.get("runner") != "CudaGRModelRunnerV2":
        raise ValueError("gr.user_kv requires a CudaGRModelRunnerV2 report")
    invalid = "gr.user_kv received an invalid CUDA graph report"
    try:
        buckets = tuple(
            sorted(
                {
                    int(num_tokens)
                    for num_reqs, num_tokens in stats["prefill_graph_captured_shapes"]
                    if num_reqs == 1 and int(num_tokens) > 0
                }
            )
        )
        max_kv_len = int(stats["max_model_len"])
        steps = int(stats["beam_max_decode_steps"])
        decode_width = int(stats["beam_max_width"])
        has_decode = steps == 1 or any(
            b == 1 and w == decode_width and prefix == 0
            for b, w, prefix in stats["cuda_beam_decode_shapes"]
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(invalid) from error
    if steps <= 0 or max_kv_len <= 0 or decode_width <= 0:
        raise ValueError(invalid)
    if not buckets or not has_decode:
        raise ValueError("gr.user_kv requires B=1 CUDA Prefill and Beam Decode captures")
    return CudaUserKVGraphPolicy(buckets, max_kv_len, decode_width)
