# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CUDA ModelRunner V2 managed user history through the offline API."""

import os
from pathlib import Path
from typing import Any, Literal
from unittest.mock import patch

import pytest
import torch

from vllm_gr.user_kv import UserKVRef, history_token_digest

pytestmark = [pytest.mark.gpu_test, pytest.mark.model_test, pytest.mark.slow, pytest.mark.l3]


@pytest.mark.timeout(600)
def test_cuda_v2_user_history(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    from vllm.config.compilation import CUDAGraphMode

    from tests.e2e import test_onerec_scheduler_gpu as onerec
    from vllm_gr import GRLLM
    from vllm_gr.entrypoints.beam_search.exceptions import BeamSearchEngineError
    from vllm_gr.v1.worker.cuda.beam_decode_graph import (
        BeamDecodeGraph,
        BeamDecodeGraphSignature,
    )
    from vllm_gr.v1.worker.cuda.stage_capture import CaptureRefusal
    from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import CudaStageHooksV2
    from vllm_gr.v1.worker.cuda.v2.gpu_model_runner_v2_resources import get_v2_runtime
    from vllm_gr.v1.worker.cuda.v2.gpu_prefill_graph_runner_v2 import (
        GRPrefillCudaGraphManager,
    )

    orig_dispatch = GRPrefillCudaGraphManager.dispatch
    orig_decode = CudaStageHooksV2.decode_logits
    orig_replay = BeamDecodeGraph.replay
    pages: list[tuple[int, int, int, tuple[int, ...]]] = []
    signatures: list[Any] = []
    replayed: list[Any] = []
    live_runner: Any = None
    reject_prefill = False
    reject_decode = False

    def observe_prefill(
        manager: GRPrefillCudaGraphManager,
        num_reqs: int,
        num_tokens: int,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        nonlocal live_runner, reject_prefill
        live_runner = manager.runner
        if reject_prefill:
            reject_prefill = False
            with monkeypatch.context() as ctx:
                ctx.setattr(manager, "_successful", set())
                return orig_dispatch(manager, num_reqs, num_tokens, *args, **kwargs)
        desc = orig_dispatch(manager, num_reqs, num_tokens, *args, **kwargs)
        if manager._prefill_scope is not None:
            assert desc.cg_mode is CUDAGraphMode.FULL
            runner = manager.runner
            req_id = next(iter(manager._prefill_scope.num_scheduled_tokens))
            idx = runner.req_states.req_id_to_index[req_id]
            computed = int(runner.req_states.num_computed_tokens_np[idx])
            prompt_len = int(runner.req_states.prompt_len.np[idx])
            num_blocks = (prompt_len + 15) // 16
            blocks = tuple(
                int(b) for b in runner.block_tables.block_tables[0].gpu[idx, :num_blocks].tolist()
            )
            pages.append((computed, num_tokens, desc.num_tokens, blocks))
        return desc

    def observe_decode(graph: Any) -> Any:
        result = orig_replay(graph)
        signatures.append(graph.signature)
        replayed.append(graph.wrapper.concrete_cudagraph_entries[graph.descriptor].cudagraph)
        return result

    def inject_decode(hooks: Any, owner: Any) -> Any:
        nonlocal reject_decode
        if reject_decode:
            reject_decode = False
            runtime = get_v2_runtime(hooks.worker)
            with monkeypatch.context() as failure:
                failure.setitem(runtime.startup_shape_failures, (1, 8), CaptureRefusal("injected"))
                return orig_decode(hooks, owner)
        return orig_decode(hooks, owner)

    monkeypatch.setattr(GRPrefillCudaGraphManager, "dispatch", observe_prefill)
    monkeypatch.setattr(BeamDecodeGraph, "replay", observe_decode)
    monkeypatch.setattr(CudaStageHooksV2, "decode_logits", inject_decode)
    monkeypatch.setattr(onerec, "_BEAM_WIDTH", 8)
    model, _, config, source, _, _ = onerec._inputs(tmp_path)
    config.update(
        prefill_token_buckets=[16, 256],
        user_kv=dict(enabled=True, namespace="test", max_users=1, max_blocks=8),
    )
    params = onerec._params(3)
    # _params(3) appends 1 begin token: 142 + 1 = 143 prompt tokens total.
    # 133 = 8 complete 16-token pages (128) + 5 unaligned tail tokens;
    # warm reuse runs Q = 143 - 128 = 15 tokens and pads into bucket 16.
    ids = source[:142]
    history_len = 133
    digest = history_token_digest(ids[:history_len])
    # User B has a distinct history prefix to verify cross-user cache isolation.
    ids_b = ids.copy()
    ids_b[0] = next(token for token in source if token != ids[0])
    digest_b = history_token_digest(ids_b[:history_len])

    with GRLLM(
        model=model,
        dtype=os.environ.get("VLLM_GR_TEST_DTYPE", "bfloat16"),
        trust_remote_code=True,
        async_scheduling=True,
        enable_prefix_caching=True,
        enable_chunked_prefill=False,
        max_num_seqs=1,
        max_model_len=256,
        max_num_batched_tokens=256,
        max_logprobs=8,
        block_size=16,
        gpu_memory_utilization=0.4,
        distributed_executor_backend="uni",
        attention_config={"backend": "CUSTOM"},
        compilation_config={"ir_enable_torch_wrap": False},
        gr=config,
    ) as llm:

        def run(
            uid: str | None,
            operation: Literal["populate", "reuse"],
            cached: int,
            prompt: list[int] = ids,
            prompt_digest: str = digest,
        ) -> list[Any]:
            refs = [UserKVRef(uid, "1", history_len, prompt_digest, operation)] if uid else None
            before = len(signatures)
            count = len(pages)
            output = llm.beam_search(
                [{"prompt_token_ids": prompt, "cache_salt": "shared" if uid else "native"}],
                params,
                user_kv_refs=refs,
            )
            assert len(pages) == count + 1
            actual_cached, query_tokens, bucket_tokens, actual_blocks = pages[-1]
            assert actual_cached == cached
            if cached == 128:
                assert query_tokens == 15 and bucket_tokens == 16
            else:
                assert query_tokens == 143 and bucket_tokens == 256
            assert signatures[before:] == [BeamDecodeGraphSignature(1, 8, 8, 0)] * 2
            print(
                f"{uid or 'native'} {operation}: cached={cached}, Q={query_tokens}, "
                f"bucket={bucket_tokens}, pages={actual_blocks}, Decode={signatures[-1]}"
            )
            return list(output[0].sequences)

        cold = run(None, "reuse", 0)
        cold_b = run(None, "reuse", 0, ids_b, digest_b)
        prompt_len = len(ids)
        assert [s.tokens[prompt_len:] for s in cold_b] != [s.tokens[prompt_len:] for s in cold] or [
            s.cum_logprob for s in cold_b
        ] != pytest.approx([s.cum_logprob for s in cold], abs=1e-4, rel=1e-5)

        # Seed native APC with the same 8 complete pages and a different first tail token.
        assert llm.reset_prefix_cache()
        seed = ids.copy()
        seed[128] = next(token for token in ids if token != seed[128])
        run(None, "reuse", 0, seed)
        native_warm = run(None, "reuse", 128)

        # Seed an independent native APC warm baseline for user B.
        assert llm.reset_prefix_cache()
        seed_b = ids_b.copy()
        seed_b[128] = next(token for token in ids_b if token != seed_b[128])
        run(None, "reuse", 0, seed_b, digest_b)
        native_warm_b = run(None, "reuse", 128, ids_b, digest_b)
        assert llm.reset_prefix_cache()

        # 1. Switching from unmanaged dynamic Beam must keep the startup graph for A.
        startup_graph = replayed[-1]
        dynamic = onerec._params(3)
        dynamic.dynamic_beam_widths = [8, 4, 2]
        result = llm.beam_search([{"prompt_token_ids": ids, "cache_salt": "dynamic"}], dynamic)
        assert len(result[0].sequences) == 2
        with patch.object(BeamDecodeGraph, "capture", side_effect=AssertionError("recapture")):
            populated = run("a", "populate", 0)
        assert all(graph is startup_graph for graph in replayed[-2:])
        original_a = pages[-1][3][:8]
        warm_a = run("a", "reuse", 128)
        assert len(set(original_a)) == 8 and pages[-1][3][:8] == original_a
        # Same prompt, digest, version, and salt under another UID must miss without disturbing A.
        miss_b_same_prompt = run("b", "reuse", 0)
        warm_a_after_b_miss = run("a", "reuse", 128)
        assert pages[-1][3][:8] == original_a

        # 2. Switch to user B (isolation under shared cache_salt) and evict user A (max_users=1).
        miss_b = run("b", "reuse", 0, ids_b, digest_b)
        populated_b = run("b", "populate", 0, ids_b, digest_b)
        original_b = pages[-1][3][:8]
        evicted_a = run("a", "reuse", 0)
        warm_b = run("b", "reuse", 128, ids_b, digest_b)
        assert pages[-1][3][:8] == original_b

        # 3. Clear cache and verify next request completes cleanly on the same engine.
        assert live_runner is not None
        assert live_runner.req_states.num_reqs == 0 and not live_runner.req_states.req_id_to_index
        assert llm.reset_prefix_cache()
        after_reset_b = run("b", "reuse", 0, ids_b, digest_b)
        after_reset_a = run("a", "reuse", 0)

        # 4. Prefill & Decode graph replay rejection recover cleanly on the same engine.
        reject_prefill = True
        with pytest.raises(BeamSearchEngineError) as exc:
            run("c", "populate", 0)
        assert exc.value.failure.code == "user_kv_replay_rejected"
        assert live_runner.req_states.num_reqs == 0 and not live_runner.req_states.req_id_to_index
        after_prefill_reject = run("c", "reuse", 0)

        reject_decode = True
        with pytest.raises(BeamSearchEngineError) as exc:
            run("c", "populate", 0)
        assert exc.value.failure.code == "user_kv_replay_rejected"
        assert live_runner.req_states.num_reqs == 0 and not live_runner.req_states.req_id_to_index
        # Verify rejected populate did not publish history before resetting cache.
        after_decode_reject = run("c", "reuse", 0)
        assert llm.reset_prefix_cache()

        run("c", "populate", 0)
        warm_c = run("c", "reuse", 128)

        for actual in (warm_a, warm_a_after_b_miss, warm_c):
            assert [s.tokens for s in actual] == [s.tokens for s in native_warm]
            assert [s.cum_logprob for s in actual] == pytest.approx(
                [s.cum_logprob for s in native_warm], abs=1e-4, rel=1e-5
            )
        for actual in (
            populated,
            miss_b_same_prompt,
            evicted_a,
            after_reset_a,
            after_prefill_reject,
            after_decode_reject,
        ):
            assert [s.tokens for s in actual] == [s.tokens for s in cold]
            assert [s.cum_logprob for s in actual] == pytest.approx(
                [s.cum_logprob for s in cold], abs=1e-4, rel=1e-5
            )
        for actual in (miss_b, populated_b, after_reset_b):
            assert [s.tokens for s in actual] == [s.tokens for s in cold_b]
            assert [s.cum_logprob for s in actual] == pytest.approx(
                [s.cum_logprob for s in cold_b], abs=1e-4, rel=1e-5
            )
        # User B reuse must match user B's independent native warm baseline and stay isolated from A.
        assert [s.tokens for s in warm_b] == [s.tokens for s in native_warm_b]
        assert [s.cum_logprob for s in warm_b] == pytest.approx(
            [s.cum_logprob for s in native_warm_b], abs=1e-4, rel=1e-5
        )
        assert [s.tokens[prompt_len:] for s in warm_b] != [
            s.tokens[prompt_len:] for s in warm_a
        ] or [s.cum_logprob for s in warm_b] != pytest.approx(
            [s.cum_logprob for s in warm_a], abs=1e-4, rel=1e-5
        )
