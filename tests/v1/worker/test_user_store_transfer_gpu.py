# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import pytest
import torch

pytestmark = [pytest.mark.l2, pytest.mark.gpu_test]


@pytest.mark.parametrize("layout", ["LBNHC", "LBHNC", "BLNHC", "BHLNC"])  # type: ignore[misc]
def test_cuda_v2_transfer_round_trips_registered_pages(layout: str) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
    )

    from vllm_gr.v1.worker.cuda.user_store_transfer import CudaUserStoreTransfer

    heads, block, head_size, num_blocks = 2, 16, 8, 4
    spec = FullAttentionSpec(
        block_size=block, num_kv_heads=heads, head_size=head_size, dtype=torch.float16
    )
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["a", "b"], spec)],
    )
    # Native V2 binds strided [B, H, N, K+V] per-layer views of one allocation.
    if layout == "LBNHC":
        physical = torch.zeros(2, num_blocks, block, heads, 2 * head_size, dtype=torch.float16)
        logical = physical.cuda().permute(0, 1, 3, 2, 4)
    elif layout == "BLNHC":
        physical = torch.zeros(num_blocks, 2, block, heads, 2 * head_size, dtype=torch.float16)
        logical = physical.cuda().permute(1, 0, 3, 2, 4)
    elif layout == "BHLNC":
        physical = torch.zeros(num_blocks, heads, 2, block, 2 * head_size, dtype=torch.float16)
        logical = physical.cuda().permute(2, 0, 1, 3, 4)
    else:
        logical = torch.zeros(
            2, num_blocks, heads, block, 2 * head_size, dtype=torch.float16, device="cuda"
        )
    caches = {"a": logical[0], "b": logical[1]}
    caches["a"][1].copy_(torch.randn(heads, block, 2 * head_size))
    caches["b"][1].copy_(torch.randn(heads, block, 2 * head_size))
    caches["a"][3].fill_(7)
    untouched = caches["a"][3].clone()

    transfer = CudaUserStoreTransfer(config)
    transfer.register_kv_caches(caches)
    for invalid in ((0,), (num_blocks,)):
        with pytest.raises(ValueError, match="invalid CUDA KV page IDs"):
            transfer.copy_to_host(invalid)
    payloads = transfer.copy_to_host((1,))
    assert tuple(map(len, payloads)) == transfer.payload_sizes((1,), block)
    transfer.copy_from_host((2,), payloads)
    for cache in caches.values():
        torch.testing.assert_close(cache[2], cache[1])
    torch.testing.assert_close(caches["a"][3], untouched)

    with pytest.raises(ValueError, match="do not match the cache group"):
        transfer.register_kv_caches({"a": caches["a"]})
    with pytest.raises(ValueError, match="Unsupported CUDA user-store KV view"):
        transfer.register_kv_caches({"a": caches["a"], "b": caches["a"].cpu()})
    with pytest.raises(ValueError, match="Unsupported CUDA user-store KV view"):
        transfer.register_kv_caches({"a": caches["a"], "b": caches["a"]})
    aliased_stride = caches["b"][:1].expand(num_blocks, -1, -1, -1)
    with pytest.raises(ValueError, match="Unsupported CUDA user-store KV view"):
        transfer.register_kv_caches({"a": caches["a"], "b": aliased_stride})
    shifted = torch.zeros(
        num_blocks + 1, heads, block, 2 * head_size, dtype=torch.float16, device="cuda"
    )
    with pytest.raises(ValueError, match="overlapping layer storage"):
        transfer.register_kv_caches({"a": shifted[:-1], "b": shifted[1:]})


@pytest.mark.parametrize("direction", ["h2d", "d2h"])  # type: ignore[misc]
@pytest.mark.parametrize("fail_on_call", [1, 2])  # type: ignore[misc]
def test_cuda_v2_transfer_drain_failure_raises_drain_error(
    monkeypatch: pytest.MonkeyPatch, direction: str, fail_on_call: int
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
    )

    from vllm_gr.v1.distributed.kv_transfer.user_store.worker import UserStoreDrainError
    from vllm_gr.v1.worker.cuda.user_store_transfer import CudaUserStoreTransfer

    spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float16)
    config = KVCacheConfig(
        num_blocks=3, kv_cache_tensors=[], kv_cache_groups=[KVCacheGroupSpec(["a"], spec)]
    )
    cache = torch.zeros(3, 1, 16, 16, dtype=torch.float16, device="cuda")
    transfer = CudaUserStoreTransfer(config)
    transfer.register_kv_caches({"a": cache})
    payloads = transfer.copy_to_host((1,))

    real_sync = torch.cuda.synchronize
    calls = 0

    def fail_sync(device: object = None) -> None:
        nonlocal calls
        calls += 1
        if calls == fail_on_call:
            raise RuntimeError("device lost")
        real_sync(device)

    monkeypatch.setattr(torch.cuda, "synchronize", fail_sync)
    with pytest.raises(UserStoreDrainError, match="Could not drain CUDA user-store transfer"):
        if direction == "h2d":
            transfer.copy_from_host((2,), payloads)
        else:
            transfer.copy_to_host((1,))
    assert calls == fail_on_call
