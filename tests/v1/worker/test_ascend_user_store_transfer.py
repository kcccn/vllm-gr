# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import pytest
import torch

pytestmark = [pytest.mark.l2, pytest.mark.npu_test]


@pytest.mark.parametrize("combined", [True, False])  # type: ignore[misc]
def test_ascend_v2_transfer_uses_native_pages_excluding_graph_scratch(combined: bool) -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")

    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
    )

    from vllm_gr.v1.worker.npu.user_store_transfer import AscendUserStoreTransfer

    spec = FullAttentionSpec(block_size=128, num_kv_heads=1, head_size=16, dtype=torch.float16)
    config = KVCacheConfig(
        num_blocks=3,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["layer"], spec)],
    )
    # The physical V2 tensor includes one appended ACL Graph scratch page.
    cache = torch.zeros(2, 4, 128, 1, 16, dtype=torch.float16, device="npu")
    cache[0, 1].fill_(2)
    cache[1, 1].fill_(3)
    cache[:, 3].fill_(7)
    scratch = cache[:, 3].cpu()
    transfer = AscendUserStoreTransfer(config)
    transfer.register_kv_caches({"layer": cache if combined else cache.unbind(0)})

    with pytest.raises(ValueError, match="invalid Ascend KV page IDs"):
        transfer.copy_to_host((0,))
    with pytest.raises(ValueError, match="invalid Ascend KV page IDs"):
        transfer.copy_to_host((3,))
    payloads = transfer.copy_to_host((1,))
    transfer.copy_from_host((2,), payloads)
    torch.testing.assert_close(cache[:, 2].cpu(), cache[:, 1].cpu())
    torch.testing.assert_close(cache[:, 3].cpu(), scratch)
