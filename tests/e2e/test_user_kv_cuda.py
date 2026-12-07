# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CUDA V1 managed history through the offline API and native block table."""

import os
from pathlib import Path
from typing import Any, Literal

import pytest
import torch

from vllm_gr.user_kv import UserKVRef, history_token_digest

pytestmark = [pytest.mark.gpu_test, pytest.mark.model_test, pytest.mark.slow, pytest.mark.l3]


def test_cuda_user_history(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    model = os.environ.get("VLLM_GR_TEST_MODEL")
    if not model or not Path(model).is_dir() or not torch.accelerator.is_available():
        pytest.skip("requires CUDA and a local OneRec checkpoint")
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    from tests.e2e import test_onerec_scheduler_gpu as onerec
    from vllm_gr import GRLLM
    from vllm_gr.entrypoints.beam_search.exceptions import BeamSearchEngineError
    from vllm_gr.v1.worker.cuda.beam_decode_graph import BeamDecodeGraph
    from vllm_gr.v1.worker.cuda.v1.gpu_beam_stage_runner_v1 import CudaStageHooksV1
    from vllm_gr.v1.worker.cuda.v1.gpu_prefill_graph_runner import GPUPrefillGraphRunner

    prefill = GPUPrefillGraphRunner.execute_model_prefill
    decode = CudaStageHooksV1.decode_logits
    replay = BeamDecodeGraph.replay
    pages: list[tuple[int, tuple[int, ...]]] = []
    signatures: list[Any] = []
    reject_prefill = False
    reject_decode = False

    def observe(graphs: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal reject_prefill
        if reject_prefill:
            reject_prefill = False
            graphs.last_replay_reason = "injected"
            return None
        result = prefill(graphs, *args, **kwargs)
        assert result is not None and graphs.last_replay_reason == "replay"
        runner = graphs.model_runner
        batch = runner.input_batch
        computed = int(batch.num_computed_tokens_cpu[0])
        length = int(batch.num_prompt_tokens[0])
        blocks = tuple(runner.requests[batch.req_ids[0]].block_ids[0])
        slots = batch.block_table[0].slot_mapping.gpu[: length - computed].tolist()
        assert slots == [blocks[pos // 16] * 16 + pos % 16 for pos in range(computed, length)]
        pages.append((computed, blocks))
        return result

    def observe_decode(graph: Any) -> Any:
        result = replay(graph)
        signatures.append(graph.signature)
        return result

    def inject(hooks: Any, owner: Any) -> Any:
        nonlocal reject_decode
        if reject_decode:
            reject_decode = False
            with monkeypatch.context() as failure:
                failure.setattr(hooks.worker, "_gr_decode_capture_failures", {1: "injected"})
                return decode(hooks, owner)
        return decode(hooks, owner)

    monkeypatch.setattr(GPUPrefillGraphRunner, "execute_model_prefill", observe)
    monkeypatch.setattr(BeamDecodeGraph, "replay", observe_decode)
    monkeypatch.setattr(CudaStageHooksV1, "decode_logits", inject)
    monkeypatch.setattr(onerec, "_BEAM_WIDTH", 8)
    _, _, config, source, _, _ = onerec._inputs(tmp_path)
    config.update(
        prefill_kv_bound=256,
        user_kv=dict(enabled=True, namespace="test", max_users=1, max_blocks=8),
    )
    params = onerec._params(3)
    ids = source[:143]
    # 133 = 8 complete 16-token pages (128) + 5 unaligned tail tokens; CUDA pads Q=15 into bucket 16.
    history_len = 133
    digest = history_token_digest(ids[:history_len])
    with GRLLM(
        model=model,
        dtype=os.environ.get("VLLM_GR_TEST_DTYPE", "float16"),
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
        gr=config,
    ) as llm:

        def run(
            uid: str | None,
            operation: Literal["populate", "reuse"],
            cached: int,
            prompt: list[int] = ids,
        ) -> list[Any]:
            refs = [UserKVRef(uid, "1", history_len, digest, operation)] if uid else None
            before = len(signatures)
            count = len(pages)
            output = llm.beam_search(
                [{"prompt_token_ids": prompt, "cache_salt": uid or "native"}],
                params,
                user_kv_refs=refs,
            )
            assert len(pages) == count + 1 and pages[-1][0] == cached
            assert len(signatures) == before + 2
            print(
                f"{uid or 'native'} {operation}: cached={cached}, pages={pages[-1][1]}, Decode={signatures[-1]}"
            )
            return list(output[0].sequences)

        cold = run(None, "reuse", 0)
        # Seed native APC with the same 8 complete pages and a different first tail token.
        assert llm.reset_prefix_cache()
        seed = ids.copy()
        seed[128] = next(token for token in ids if token != seed[128])
        run(None, "reuse", 0, seed)
        native_warm = run(None, "reuse", 128)
        populated = run("a", "populate", 0)
        original = pages[-1][1][:8]
        warm = run("a", "reuse", 128)
        assert len(set(original)) == 8 and pages[-1][1][:8] == original
        run("b", "populate", 0)
        evicted = run("a", "reuse", 0)
        warm_b = run("b", "reuse", 128)
        assert llm.reset_prefix_cache()
        after_reset = run("b", "reuse", 0)
        reject_prefill = True
        with pytest.raises(BeamSearchEngineError) as exc:
            run("c", "populate", 0)
        assert exc.value.failure.code == "user_kv_replay_rejected"
        after_prefill_reject = run("c", "reuse", 0)
        reject_decode = True
        with pytest.raises(BeamSearchEngineError) as exc:
            run("c", "populate", 0)
        assert exc.value.failure.code == "user_kv_replay_rejected"
        after_decode_reject = run("c", "reuse", 0)
        run("c", "populate", 0)
        warm_c = run("c", "reuse", 128)

        for actual in (warm, warm_b, warm_c):
            assert [s.tokens for s in actual] == [s.tokens for s in native_warm]
            assert [s.cum_logprob for s in actual] == pytest.approx(
                [s.cum_logprob for s in native_warm], abs=1e-4, rel=1e-5
            )
        for actual in (populated, evicted, after_reset, after_prefill_reject, after_decode_reject):
            assert [s.tokens for s in actual] == [s.tokens for s in cold]
            assert [s.cum_logprob for s in actual] == pytest.approx(
                [s.cum_logprob for s in cold], abs=1e-4, rel=1e-5
            )
        cold_scores = {tuple(s.tokens): s.cum_logprob for s in cold}
        warm_scores = {tuple(s.tokens): s.cum_logprob for s in warm}
        common = set(cold_scores) & set(warm_scores)
        delta = max((abs(cold_scores[t] - warm_scores[t]) for t in common), default=0.0)
        print(
            f"cold vs reuse cross-shape diagnostic: common={len(common)}/{len(cold)}, "
            f"max cumulative logprob difference {delta:.8f}"
        )
