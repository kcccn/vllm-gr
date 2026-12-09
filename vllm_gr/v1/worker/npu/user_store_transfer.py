# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Whole-page host staging for the Ascend V2 Beam KV cache."""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
from math import prod
from typing import TYPE_CHECKING

import torch
import torch_npu
from vllm import envs
from vllm.v1.kv_cache_interface import FullAttentionSpec

from vllm_gr.v1.distributed.kv_transfer.user_store.worker import UserStoreDrainError

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig

_ACL_FORMAT_ND = 2


class AscendUserStoreTransfer:
    """Copy the runner's registered, block-first NHD K/V views."""

    def __init__(self, kv_cache_config: KVCacheConfig) -> None:
        groups = kv_cache_config.kv_cache_groups
        spec = groups[0].kv_cache_spec if len(groups) == 1 else None
        if (
            type(spec) is not FullAttentionSpec
            or spec.block_size != 128
            or spec.sliding_window is not None
            or spec.attention_chunk_size is not None
            or spec.non_causal
            or spec.dtype not in (torch.float16, torch.bfloat16)
        ):
            raise ValueError(
                "UserStoreConnector requires one dense 128-token BF16 or FP16 KV cache group"
            )
        self._names = sorted(groups[0].layer_names)
        # Registration sees the V2 physical allocation including graph scratch pages.
        # The connector is constructed first with the scheduler's logical page limit.
        self._num_blocks = kv_cache_config.num_blocks
        self._block_size = spec.block_size
        self._page_shapes = (
            (spec.block_size, spec.num_kv_heads, spec.head_size),
            (spec.block_size, spec.num_kv_heads, spec.head_size_v or spec.head_size),
        )
        self._dtype = spec.dtype
        self._tensors: tuple[torch.Tensor, ...] = ()
        self._page_sizes: tuple[int, ...] = ()
        self._layout_id: str | None = None

    @property
    def layout_id(self) -> str:
        if self._layout_id is None:
            raise ValueError("Ascend KV caches are not registered")
        return self._layout_id

    def register_kv_caches(self, kv_caches: Mapping[str, object]) -> None:
        if envs.VLLM_KV_CACHE_LAYOUT not in (None, "NHD", "LBNHC"):
            raise ValueError("UserStoreConnector requires the Ascend NHD KV layout")
        if not self._names or set(kv_caches) != set(self._names):
            raise ValueError("Registered Ascend KV layers do not match the cache group")

        tensors: list[torch.Tensor] = []
        page_sizes: list[int] = []
        layout = []
        addresses: set[int] = set()
        for name in self._names:
            native = kv_caches[name]
            pair = (
                native.unbind(0)
                if isinstance(native, torch.Tensor) and native.ndim == 5
                else native
            )
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ValueError("Each Ascend layer must register a K/V tensor pair")
            for index, (tensor, shape) in enumerate(zip(pair, self._page_shapes, strict=True)):
                if not isinstance(tensor, torch.Tensor):
                    raise ValueError("Each Ascend K/V cache must be a tensor")
                if (
                    tensor.device.type != "npu"
                    or (tensors and tensor.device != tensors[0].device)
                    or tensor.dtype != self._dtype
                    or torch_npu.get_npu_format(tensor) != _ACL_FORMAT_ND
                    or tensor.ndim != 4
                    or tensor.shape[0] < self._num_blocks
                    or tuple(tensor.shape[1:]) != shape
                    or not tensor.is_contiguous()
                    or tensor.data_ptr() in addresses
                ):
                    raise ValueError(f"Unsupported Ascend user-store KV view for layer {name}")
                tensors.append(tensor)
                addresses.add(tensor.data_ptr())
                page_sizes.append(prod(shape) * tensor.element_size())
                layout.append((name, index, str(tensor.dtype), shape, tensor.stride()))

        self._tensors = tuple(tensors)
        self._page_sizes = tuple(page_sizes)
        self._layout_id = sha256(repr(("ascend-v2-bnh", layout)).encode()).hexdigest()

    def payload_sizes(self, block_ids: tuple[int, ...], block_size: int) -> tuple[int, ...]:
        if not self._tensors or block_size != self._block_size:
            raise ValueError("Snapshot block size does not match the registered Ascend KV pages")
        if (
            not block_ids
            or any(
                type(block_id) is not int or not 0 < block_id < self._num_blocks
                for block_id in block_ids
            )
            or len(set(block_ids)) != len(block_ids)
        ):
            raise ValueError("Snapshot plan contains invalid Ascend KV page IDs")
        return tuple(size * len(block_ids) for size in self._page_sizes)

    def drain(self) -> None:
        """Establish read/write visibility across streams before a receipt is emitted."""
        try:
            torch.npu.synchronize(self._tensors[0].device)
        except Exception as error:
            raise UserStoreDrainError("Could not drain Ascend user-store transfer") from error

    def copy_to_host(self, block_ids: tuple[int, ...]) -> tuple[bytes, ...]:
        self.payload_sizes(block_ids, self._block_size)
        self.drain()
        payloads = []
        try:
            for tensor in self._tensors:
                host = torch.empty(
                    (len(block_ids), *tensor.shape[1:]), dtype=tensor.dtype, device="cpu"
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
            raise ValueError("Snapshot data does not match the resolved Ascend pages")
        # Native V2 can zero or copy freshly allocated pages before no_forward.
        self.drain()
        try:
            for payload, tensor in zip(payloads, self._tensors, strict=True):
                host = torch.frombuffer(bytearray(payload), dtype=tensor.dtype).reshape(
                    len(block_ids), *tensor.shape[1:]
                )
                for index, block_id in enumerate(block_ids):
                    tensor[block_id].copy_(host[index], non_blocking=False)
        finally:
            self.drain()
