# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Whole-page host staging for the CUDA ModelRunner V2 Beam KV cache."""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
from math import prod
from typing import TYPE_CHECKING

import torch
from vllm.v1.kv_cache_interface import FullAttentionSpec

from vllm_gr.v1.distributed.kv_transfer.user_store.worker import UserStoreDrainError

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig


def _has_injective_strides(shape: tuple[int, ...], strides: tuple[int, ...]) -> bool:
    """Whether distinct indices address distinct elements of the view."""
    if any(stride <= 0 for stride in strides):
        return False
    dims = sorted((stride, size) for size, stride in zip(shape, strides, strict=True) if size > 1)
    span = 1
    for stride, size in dims:
        if stride < span:
            return False
        span = size * stride
    return True


def _has_disjoint_page_storage(
    regions: list[tuple[int, int, int, int]],
) -> bool:
    """Whether per-layer periodic byte ranges are pairwise disjoint across layers.

    Each region is ``(base_ptr, stride_bytes, span_bytes, count)`` representing
    ``count`` disjoint intervals ``[base + k * stride, base + k * stride + span)``
    for ``0 <= k < count``. Covers contiguous-page layouts (``LBNHC``, ``LBHNC``,
    ``LHBNC``, ``BLNHC``, ``BLHNC``) and head-interleaved ``BHLNC`` while
    rejecting shifted or partially overlapping layer views.
    """
    for i, (base_i, stride_i, span_i, count_i) in enumerate(regions):
        end_i = base_i + (count_i - 1) * stride_i + span_i
        for base_j, stride_j, span_j, count_j in regions[i + 1 :]:
            end_j = base_j + (count_j - 1) * stride_j + span_j
            if end_i <= base_j or end_j <= base_i:
                continue
            if count_i == 1 and count_j == 1:
                return False
            if span_i > stride_i or span_j > stride_j or stride_i != stride_j:
                return False
            offset = (base_j - base_i) % stride_i
            if offset < span_i or offset + span_j > stride_i:
                return False
    return True


def _layer_storage_region(
    tensor: torch.Tensor,
    num_blocks: int,
    page_shape: tuple[int, int, int],
) -> tuple[int, int, int, int]:
    """Describe one layer's ``[num_blocks, H, N, K+V]`` view as periodic byte spans."""
    strides = tensor.stride()
    elem_size = tensor.element_size()
    num_heads, block_size, kv_dim = page_shape
    block_stride = strides[0] * elem_size
    head_stride = strides[1] * elem_size
    head_span = ((block_size - 1) * strides[2] + (kv_dim - 1) * strides[3] + 1) * elem_size
    if num_heads > 1 and block_stride == num_heads * head_stride and head_span <= head_stride:
        return (tensor.data_ptr(), head_stride, head_span, num_blocks * num_heads)
    page_span = (
        sum((size - 1) * stride for size, stride in zip(page_shape, strides[1:], strict=True)) + 1
    ) * elem_size
    return (tensor.data_ptr(), block_stride, page_span, num_blocks)


class CudaUserStoreTransfer:
    """Copy the runner's registered 4D [B, H, N, K+V] per-layer KV views."""

    def __init__(self, kv_cache_config: KVCacheConfig) -> None:
        groups = kv_cache_config.kv_cache_groups
        spec = groups[0].kv_cache_spec if len(groups) == 1 else None
        if (
            type(spec) is not FullAttentionSpec
            or spec.block_size < 16
            or spec.block_size % 16 != 0
            or spec.sliding_window is not None
            or spec.attention_chunk_size is not None
            or spec.non_causal
            or spec.dtype not in (torch.float16, torch.bfloat16)
            or spec.num_heads != spec.num_kv_heads
            or spec.tokens_per_state != 1
            or spec.state_content_bytes is not None
        ):
            raise ValueError(
                "UserStoreConnector requires one dense BF16 or FP16 KV cache group "
                "with block_size a multiple of 16"
            )
        self._names = sorted(groups[0].layer_names)
        self._num_blocks = kv_cache_config.num_blocks
        self._block_size = spec.block_size
        self._num_kv_heads = spec.num_kv_heads
        self._head_size = spec.head_size
        self._head_size_v = spec.head_size_v or spec.head_size
        self._page_shape = (
            self._num_kv_heads,
            self._block_size,
            self._head_size + self._head_size_v,
        )
        self._dtype = spec.dtype
        self._tensors: tuple[torch.Tensor, ...] = ()
        self._page_sizes: tuple[int, ...] = ()
        self._layout_id: str | None = None

    @property
    def layout_id(self) -> str:
        if self._layout_id is None:
            raise ValueError("CUDA KV caches are not registered")
        return self._layout_id

    def register_kv_caches(self, kv_caches: Mapping[str, object]) -> None:
        if not self._names or set(kv_caches) != set(self._names):
            raise ValueError("Registered CUDA KV layers do not match the cache group")

        tensors: list[torch.Tensor] = []
        page_sizes: list[int] = []
        layout = []
        regions: list[tuple[int, int, int, int]] = []
        checked_shape = (self._num_blocks, *self._page_shape)
        for name in self._names:
            tensor = kv_caches[name]
            if not isinstance(tensor, torch.Tensor):
                raise ValueError("Each CUDA KV cache must be a tensor")
            strides = tensor.stride()
            if (
                tensor.device.type != "cuda"
                or (tensors and tensor.device != tensors[0].device)
                or tensor.dtype != self._dtype
                or tensor.ndim != 4
                or tensor.shape[0] < self._num_blocks
                or tuple(tensor.shape[1:]) != self._page_shape
                or not _has_injective_strides(checked_shape, strides)
            ):
                raise ValueError(f"Unsupported CUDA user-store KV view for layer {name}")
            regions.append(_layer_storage_region(tensor, self._num_blocks, self._page_shape))
            tensors.append(tensor)
            page_sizes.append(prod(self._page_shape) * tensor.element_size())
            layout.append(
                (
                    name,
                    str(tensor.dtype),
                    self._num_kv_heads,
                    self._block_size,
                    self._head_size,
                    self._head_size_v,
                )
            )
        if not _has_disjoint_page_storage(regions):
            raise ValueError("Unsupported CUDA user-store KV view: overlapping layer storage")

        self._tensors = tuple(tensors)
        self._page_sizes = tuple(page_sizes)
        self._layout_id = sha256(repr(("cuda-v2-bhnc", layout)).encode()).hexdigest()

    def payload_sizes(self, block_ids: tuple[int, ...], block_size: int) -> tuple[int, ...]:
        if not self._tensors or block_size != self._block_size:
            raise ValueError("Snapshot block size does not match the registered CUDA KV pages")
        if (
            not block_ids
            or any(
                type(block_id) is not int or not 0 < block_id < self._num_blocks
                for block_id in block_ids
            )
            or len(set(block_ids)) != len(block_ids)
        ):
            raise ValueError("Snapshot plan contains invalid CUDA KV page IDs")
        return tuple(size * len(block_ids) for size in self._page_sizes)

    def drain(self) -> None:
        """Establish read/write visibility across CUDA streams before emitting a receipt."""
        try:
            torch.cuda.synchronize(self._tensors[0].device)
        except Exception as error:
            raise UserStoreDrainError("Could not drain CUDA user-store transfer") from error

    def copy_to_host(self, block_ids: tuple[int, ...]) -> tuple[bytes, ...]:
        self.payload_sizes(block_ids, self._block_size)
        self.drain()
        payloads = []
        try:
            for tensor in self._tensors:
                host = torch.empty(
                    (len(block_ids), *self._page_shape), dtype=tensor.dtype, device="cpu"
                )
                for index, block_id in enumerate(block_ids):
                    host[index].copy_(tensor[block_id], non_blocking=False)
                payloads.append(host.view(torch.uint8).numpy().tobytes())
        finally:
            self.drain()
        return tuple(payloads)

    def copy_from_host(self, block_ids: tuple[int, ...], payloads: tuple[bytes, ...]) -> None:
        sizes = self.payload_sizes(block_ids, self._block_size)
        if tuple(map(len, payloads)) != sizes:
            raise ValueError("Snapshot data does not match the resolved CUDA pages")
        # Native V2 can zero or copy freshly allocated pages before no_forward.
        self.drain()
        try:
            for payload, tensor in zip(payloads, self._tensors, strict=True):
                host = torch.frombuffer(bytearray(payload), dtype=tensor.dtype).reshape(
                    len(block_ids), *self._page_shape
                )
                for index, block_id in enumerate(block_ids):
                    tensor[block_id].copy_(host[index], non_blocking=False)
        finally:
            self.drain()
