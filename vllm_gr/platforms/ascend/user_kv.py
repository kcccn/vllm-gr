# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Ascend startup requirements and captured graph policy for User KV."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.executor.abstract import Executor


@dataclass(frozen=True, slots=True)
class AscendUserKVGraphPolicy:
    prefill_bounds: Mapping[int, int]
    decode_widths: frozenset[int]

    def validate_decode_width(self, width: int) -> None:
        if width not in self.decode_widths:
            raise ValueError("user_kv requires a captured xllm Beam FULL width for B=1")

    def validate_prefill(self, query_tokens: int, kv_tokens: int) -> None:
        if self.prefill_bounds.get(query_tokens, 0) < kv_tokens:
            raise ValueError(
                f"user_kv requires an exact TND Prefill capture for Q={query_tokens}, KV={kv_tokens}"
            )


def validate_ascend_user_kv_startup(config: VllmConfig) -> None:
    if config.device_config.device_type != "npu":
        raise ValueError("gr.user_kv requires an Ascend NPU")
    if config.model_config.enforce_eager:
        raise ValueError("gr.user_kv requires graph mode")
    if config.parallel_config.world_size != 1:
        raise ValueError("gr.user_kv requires a single Ascend rank (world_size=1)")


def validate_ascend_user_store_startup(config: VllmConfig) -> None:
    if getattr(getattr(config, "device_config", None), "device_type", None) != "npu":
        raise ValueError("UserStoreConnector requires Ascend ModelRunner V2")


def load_ascend_user_kv_graph_policy(executor: Executor) -> AscendUserKVGraphPolicy:
    reports = executor.collective_rpc("get_gr_beam_graph_runtime_stats")
    if not isinstance(reports, (list, tuple)) or len(reports) != 1:
        raise ValueError("gr.user_kv requires exactly one Ascend Worker graph report")
    stats = reports[0]
    invalid_report = "gr.user_kv received an invalid Ascend Worker graph report"
    if not isinstance(stats, Mapping):
        raise ValueError(invalid_report)
    kv_bounds = stats.get("gr_prefill_kv_bounds", {})
    if not isinstance(kv_bounds, Mapping):
        raise ValueError(invalid_report)
    try:
        bounds = {
            bucket: kv_bounds[f"{bucket}:1"]
            for bucket, batch_size in stats.get("gr_prefill_captures", ())
            if batch_size == 1 and f"{bucket}:1" in kv_bounds
        }
        widths = frozenset(width for batch, width in stats.get("captured_shapes", ()) if batch == 1)
    except (TypeError, ValueError) as error:
        raise ValueError(invalid_report) from error
    if any(
        type(bucket) is not int or bucket <= 0 or type(bound) is not int or bound <= 0
        for bucket, bound in bounds.items()
    ) or any(type(width) is not int or width <= 0 for width in widths):
        raise ValueError(invalid_report)
    if not bounds or not widths:
        raise ValueError("gr.user_kv requires B=1 TND Prefill and xllm Beam FULL captures")
    return AscendUserKVGraphPolicy(bounds, widths)
