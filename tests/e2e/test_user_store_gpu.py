# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CUDA ModelRunner V2 UserStoreConnector restore through the offline API."""

import os
from pathlib import Path
from typing import Any, Literal

import pytest
import torch

from vllm_gr.user_kv import UserKVRef, history_token_digest

pytestmark = [pytest.mark.gpu_test, pytest.mark.model_test, pytest.mark.slow, pytest.mark.l3]


@pytest.mark.parametrize("store_backend", ["local_host", "mooncake_store"])  # type: ignore[misc]
def test_cuda_v2_user_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, store_backend: str
) -> None:
    model = os.environ.get("VLLM_GR_TEST_MODEL")
    if not model or not Path(model).is_dir() or not torch.accelerator.is_available():
        pytest.skip("requires CUDA and a local OneRec checkpoint")
    if store_backend == "mooncake_store" and not os.environ.get("MOONCAKE_CONFIG_PATH"):
        pytest.skip("Mooncake backend requires MOONCAKE_CONFIG_PATH")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    from vllm.config.compilation import CUDAGraphMode

    from tests.e2e import test_onerec_scheduler_gpu as onerec
    from vllm_gr import GRLLM
    from vllm_gr.v1.distributed.kv_transfer.user_store.backends.local_host import (
        LocalHostSnapshotStore,
    )
    from vllm_gr.v1.distributed.kv_transfer.user_store.backends.mooncake_store import (
        MooncakeSnapshotStore,
    )
    from vllm_gr.v1.distributed.kv_transfer.user_store.store import SnapshotStoreError
    from vllm_gr.v1.worker.cuda.beam_decode_graph import (
        BeamDecodeGraph,
        BeamDecodeGraphSignature,
    )
    from vllm_gr.v1.worker.cuda.user_store_transfer import CudaUserStoreTransfer
    from vllm_gr.v1.worker.cuda.v2.gpu_prefill_graph_runner_v2 import (
        GRPrefillCudaGraphManager,
    )

    store_cls: type[Any] = (
        LocalHostSnapshotStore if store_backend == "local_host" else MooncakeSnapshotStore
    )
    orig_dispatch = GRPrefillCudaGraphManager.dispatch
    orig_run_fullgraph = GRPrefillCudaGraphManager.run_fullgraph
    orig_replay = BeamDecodeGraph.replay
    orig_copy_from_host = CudaUserStoreTransfer.copy_from_host
    orig_batch_put = store_cls.batch_put
    orig_batch_get = store_cls.batch_get
    prefills: list[tuple[int, int, int]] = []
    full_replays: list[int] = []
    signatures: list[Any] = []
    restored_blocks: list[tuple[int, ...]] = []
    batch_gets = 0
    fail_next_put = False

    def observe_prefill(
        manager: GRPrefillCudaGraphManager, num_reqs: int, num_tokens: int, *args: Any, **kw: Any
    ) -> Any:
        desc = orig_dispatch(manager, num_reqs, num_tokens, *args, **kw)
        if manager._prefill_scope is not None:
            assert desc.cg_mode is CUDAGraphMode.FULL
            runner = manager.runner
            req_id = next(iter(manager._prefill_scope.num_scheduled_tokens))
            idx = runner.req_states.req_id_to_index[req_id]
            computed = int(runner.req_states.num_computed_tokens_np[idx])
            prefills.append((computed, num_tokens, desc.num_tokens))
        return desc

    def observe_fullgraph(manager: GRPrefillCudaGraphManager, desc: Any) -> Any:
        full_replays.append(desc.num_tokens)
        return orig_run_fullgraph(manager, desc)

    def observe_decode(graph: Any) -> Any:
        result = orig_replay(graph)
        signatures.append(graph.signature)
        return result

    def observe_copy_from_host(
        transfer: CudaUserStoreTransfer, block_ids: tuple[int, ...], payloads: tuple[bytes, ...]
    ) -> None:
        orig_copy_from_host(transfer, block_ids, payloads)
        restored_blocks.append(block_ids)

    def maybe_fail_put(store: Any, generation: str, payloads: tuple[bytes, ...]) -> None:
        nonlocal fail_next_put
        if fail_next_put:
            fail_next_put = False
            raise SnapshotStoreError("injected store write failure")
        orig_batch_put(store, generation, payloads)

    def observe_batch_get(store: Any, generation: str, sizes: tuple[int, ...]) -> tuple[bytes, ...]:
        nonlocal batch_gets
        batch_gets += 1
        return orig_batch_get(store, generation, sizes)

    monkeypatch.setattr(GRPrefillCudaGraphManager, "dispatch", observe_prefill)
    monkeypatch.setattr(GRPrefillCudaGraphManager, "run_fullgraph", observe_fullgraph)
    monkeypatch.setattr(BeamDecodeGraph, "replay", observe_decode)
    monkeypatch.setattr(CudaUserStoreTransfer, "copy_from_host", observe_copy_from_host)
    monkeypatch.setattr(store_cls, "batch_put", maybe_fail_put)
    monkeypatch.setattr(store_cls, "batch_get", observe_batch_get)
    monkeypatch.setattr(onerec, "_BEAM_WIDTH", 8)
    _, _, config, source, _, _ = onerec._inputs(tmp_path)
    config.update(
        prefill_token_buckets=[16, 256],
        user_kv=dict(enabled=True, namespace="test", max_users=1, max_blocks=8),
    )
    params = onerec._params(3)
    # 142 prompt tokens plus one begin token. History covers 8 complete
    # 16-token pages (128) and 5 tail tokens; warm Prefill runs Q=15 in bucket 16.
    ids = source[:142]
    history_len = 133
    digest = history_token_digest(ids[:history_len])

    with GRLLM(
        model=model,
        dtype=os.environ.get("VLLM_GR_TEST_DTYPE", "bfloat16"),
        trust_remote_code=True,
        async_scheduling=True,
        enable_prefix_caching=True,
        enable_chunked_prefill=False,
        disable_hybrid_kv_cache_manager=True,
        max_num_seqs=1,
        max_model_len=256,
        max_num_batched_tokens=256,
        max_logprobs=8,
        block_size=16,
        gpu_memory_utilization=0.4,
        distributed_executor_backend="uni",
        attention_config={"backend": "CUSTOM"},
        kv_transfer_config={
            "kv_connector": "UserStoreConnector",
            "kv_connector_module_path": "vllm_gr.v1.distributed.kv_transfer.user_store.connector",
            "kv_role": "kv_both",
            "kv_load_failure_policy": "recompute",
            "kv_connector_extra_config": {"store_backend": store_backend},
        },
        gr=config,
    ) as llm:

        def run(
            uid: str | None,
            operation: Literal["populate", "reuse"],
            cached: int,
            *,
            version: str = "1",
            prompt: list[int] = ids,
        ) -> list[Any]:
            refs = [UserKVRef(uid, version, history_len, digest, operation)] if uid else None
            count, replays, before = len(prefills), len(full_replays), len(signatures)
            output = llm.beam_search(
                [{"prompt_token_ids": prompt, "cache_salt": "shared" if uid else "native"}],
                params,
                user_kv_refs=refs,
            )
            assert len(prefills) == count + 1
            actual_cached, query, bucket = prefills[-1]
            assert actual_cached == cached
            expected = (15, 16) if cached == 128 else (143, 256)
            assert (query, bucket) == expected
            # The managed Prefill actually replays the B=1 FULL graph.
            assert full_replays[replays:] == [bucket]
            assert signatures[before:] == [BeamDecodeGraphSignature(1, 8, 8, 0)] * 2
            print(f"{uid or 'native'} {operation} v{version}: cached={cached}, Q={query}")
            return list(output[0].sequences)

        def assert_same(expected: list[Any], actual: list[Any]) -> None:
            assert [s.tokens for s in actual] == [s.tokens for s in expected]
            assert [s.cum_logprob for s in actual] == pytest.approx(
                [s.cum_logprob for s in expected], abs=1e-4, rel=1e-5
            )

        cold = run(None, "reuse", 0)
        # Same-shape warm control: native APC holds the same 8 history pages.
        assert llm.reset_prefix_cache()
        seed = ids.copy()
        seed[128] = next(token for token in ids if token != seed[128])
        run(None, "reuse", 0, prompt=seed)
        native_warm = run(None, "reuse", 128)
        assert llm.reset_prefix_cache()

        # 1. A successful populate returns after its snapshot is published.
        assert_same(cold, run("a", "populate", 0))
        assert llm.reset_prefix_cache(), "populate retained its source pages after returning"
        # The local directory and APC are empty: 128 cached tokens + H2D copy prove restore.
        restores_before = len(restored_blocks)
        assert_same(native_warm, run("a", "reuse", 128))
        assert len(restored_blocks) == restores_before + 1 and len(restored_blocks[-1]) == 8

        # 2. An unpublished version takes the cold path.
        assert llm.reset_prefix_cache()
        assert_same(cold, run("a", "reuse", 0, version="2"))
        run("a", "populate", 0, version="2")

        # 3. A revoked version takes the cold path; other versions survive.
        assert llm.reset_prefix_cache()
        assert llm.invalidate_user_kv_snapshot("a", "1", cache_salt="shared")
        assert_same(cold, run("a", "reuse", 0))
        assert llm.reset_prefix_cache()
        restores_before = len(restored_blocks)
        assert_same(native_warm, run("a", "reuse", 128, version="2"))
        assert len(restored_blocks) == restores_before + 1 and len(restored_blocks[-1]) == 8

        # 4. Eviction from local User KV (max_users=1) still restores via the store
        # even when native APC retains pages for the evicted user.
        assert llm.reset_prefix_cache()
        assert_same(cold, run("evict-a", "populate", 0))
        assert_same(cold, run("evict-b", "populate", 0))
        restores_before = len(restored_blocks)
        assert_same(native_warm, run("evict-a", "reuse", 128))
        assert len(restored_blocks) == restores_before + 1 and len(restored_blocks[-1]) == 8

        # 5. A failed store write leaves inference successful without publishing,
        # and a subsequent complete populate publishes cleanly.
        assert llm.reset_prefix_cache()
        fail_next_put = True
        assert_same(cold, run("a", "populate", 0, version="3"))
        assert not fail_next_put
        assert llm.reset_prefix_cache()
        restores_before, gets_before = len(restored_blocks), batch_gets
        assert_same(cold, run("a", "reuse", 0, version="3"))
        assert len(restored_blocks) == restores_before and batch_gets == gets_before
        assert_same(cold, run("a", "populate", 0, version="3"))
        assert llm.reset_prefix_cache()
        restores_before, gets_before = len(restored_blocks), batch_gets
        assert_same(native_warm, run("a", "reuse", 128, version="3"))
        assert len(restored_blocks) == restores_before + 1 and len(restored_blocks[-1]) == 8
        assert batch_gets == gets_before + 1
