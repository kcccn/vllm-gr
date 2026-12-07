# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CUDA user-history graph admission and Worker replay contracts."""

from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from tests.helpers.gr_config import config_host
from vllm_gr.config import GRConfig
from vllm_gr.platforms.cuda.user_kv import (
    load_cuda_user_kv_graph_policy,
    validate_cuda_user_kv_startup,
)
from vllm_gr.v1.beam.batch_contracts import BeamBatchParams, BeamOutputOptions
from vllm_gr.v1.beam.dispatch import GRDeviceStateRef, GRStageKind, GRStageMetadata
from vllm_gr.v1.worker.cuda.v1.gpu_beam_stage_runner_v1 import CudaStageHooksV1
from vllm_gr.v1.worker.cuda.v1.gpu_model_runner_patch import (
    make_patched_model_forward_gpu,
)
from vllm_gr.v1.worker.model_runner_contracts import UserKVGraphReplayRejected

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.mark.parametrize(  # type: ignore[misc]
    "mode",
    ["ok", "one_step", "device", "rank", "eager", "v2", "prefill", "decode", "batch", "dense"],
)
def test_cuda_startup(mode: str) -> None:
    runtime = config_host()
    runtime.device_config = SimpleNamespace(device_type="cpu" if mode == "device" else "cuda")
    runtime.parallel_config = SimpleNamespace(world_size=2 if mode == "rank" else 1)
    runtime.model_config.enforce_eager = mode == "eager"
    runtime.use_v2_model_runner = mode == "v2"
    gr = GRConfig(
        beam_graph_enabled=mode not in ("decode", "one_step"),
        beam_max_decode_steps=1 if mode == "one_step" else 3,
    )
    replace(
        gr,
        deployment=replace(
            gr.deployment,
            prefill_graph_enabled=mode != "prefill",
            beam_batch_sizes=(2, 4) if mode == "batch" else (1, 2, 4),
            dense_prefill="fa2" if mode == "dense" else "off",
        ),
    ).write_to_vllm_config(runtime)
    if mode in ("ok", "one_step"):
        validate_cuda_user_kv_startup(runtime)
    else:
        with pytest.raises(ValueError, match="gr.user_kv"):
            validate_cuda_user_kv_startup(runtime)


@pytest.mark.parametrize(  # type: ignore[misc]
    "mode", ["ok", "one_step", "workers", "v2", "missing_decode", "missing_steps", "width_mismatch"]
)
def test_report_and_bucket_selection(mode: str) -> None:
    report = dict(
        runner="CudaGRModelRunnerV2" if mode == "v2" else "CudaGRModelRunnerV1",
        beam_max_width=8,
        beam_max_decode_steps=1 if mode == "one_step" else 3,
        gr_prefill_buckets=[1, 16, 32, 64],
        gr_prefill_captures=[[1, 1], [16, 1], [32, 2], [64, 1]],
        gr_prefill_kv_bounds={"1:1": 64, "16:1": 128, "64:1": 256},
        cuda_beam_decode_shapes=(
            []
            if mode in ("missing_decode", "one_step")
            else [[1, 4, 0]]
            if mode == "width_mismatch"
            else [[1, 8, 0], [2, 4, 32]]
        ),
        prefill_graph_captured_shapes=[[1, 4]],
    )
    if mode == "missing_steps":
        report.pop("beam_max_decode_steps")
    executor = Mock()
    executor.collective_rpc.return_value = [report] * (2 if mode == "workers" else 1)
    if mode not in ("ok", "one_step"):
        with pytest.raises(ValueError, match="gr.user_kv"):
            load_cuda_user_kv_graph_policy(executor)
        return
    policy = load_cuda_user_kv_graph_policy(executor)
    policy.validate_prefill(7, 128)
    policy.validate_decode_width(8)
    for width in (0, 4, 9):
        with pytest.raises(ValueError):
            policy.validate_decode_width(width)
    for query, length in [(17, 64), (7, 129), (65, 65)]:
        with pytest.raises(ValueError):
            policy.validate_prefill(query, length)


@pytest.mark.parametrize("invalid", ["", "cached", "total", "mapping", "bound", "replay"])  # type: ignore[misc]
def test_managed_prefill(invalid: str, monkeypatch: pytest.MonkeyPatch) -> None:
    import vllm_gr.v1.worker.cuda.v1.gpu_model_runner_patch as patch

    tokens = torch.arange(3)
    stage = GRStageMetadata(
        session_id="s",
        dispatch_id=0,
        stage_index=0,
        kind=GRStageKind.PREFILL,
        decode_step=None,
        is_last_stage=False,
        input_device_state=None,
        output_device_state=GRDeviceStateRef("s", 0),
        beam_params=BeamBatchParams(8, 2, 0.0, (), True),
        output_options=BeamOutputOptions(8, True, True, True),
        num_prompt_tokens=19,
        request_ids=("req",),
        num_prompt_tokens_by_request=(19,),
        user_kv_cached_tokens=0 if invalid == "cached" else 16,
        user_kv_managed=True,
    )
    output = SimpleNamespace(
        gr_stage_metadata={"req": stage},
        num_scheduled_tokens={"req": 3},
        total_num_scheduled_tokens=2 if invalid == "total" else 3,
    )
    graph = Mock()
    graph.match_bucket.return_value = 16
    graph.has_captured_graph.return_value = True
    graph.last_replay_reason = "injected"
    graph.buffers = {
        16: SimpleNamespace(
            block_table_buf=Mock(), max_seq_len_bounds={1: 16 if invalid == "bound" else 128}
        )
    }
    graph.execute_model_prefill.return_value = None if invalid == "replay" else tokens
    mapping = SimpleNamespace(gpu=None if invalid == "mapping" else tokens)
    runner = SimpleNamespace(
        input_batch=SimpleNamespace(
            num_reqs=1,
            req_ids=["req"],
            req_id_to_index={"req": 0},
            num_prompt_tokens=[19],
            num_computed_tokens_cpu=[16],
            block_table=[SimpleNamespace(slot_mapping=mapping)],
        ),
        model_config=SimpleNamespace(enforce_eager=False),
        _current_scheduler_output=output,
        _prefill_graph_runner=graph,
    )
    monkeypatch.setattr(patch, "is_prefill_graph_enabled", lambda _: True)
    monkeypatch.setattr(patch, "_get_gr_config", lambda _: GRConfig())

    def native(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("managed Prefill fell back to eager")

    forward = make_patched_model_forward_gpu(native)
    if invalid:
        with pytest.raises(UserKVGraphReplayRejected):
            forward(runner, tokens, tokens)
        if invalid != "replay":
            graph.execute_model_prefill.assert_not_called()
    else:
        assert forward(runner, tokens, tokens) is tokens


@pytest.mark.parametrize("mode", ["ready", "lazy", "eager", "unsupported", "stale"])  # type: ignore[misc]
def test_managed_decode(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.v1.worker import gr_context
    from vllm_gr.v1.worker.cuda.v1 import gpu_beam_stage_runner_v1 as hooks_module

    worker = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=mode == "eager"),
        _gr_decode_capture_failures={1: "failed"} if mode == "unsupported" else {},
    )
    hooks = CudaStageHooksV1(worker)
    graph = Mock()
    graph.ready = mode != "lazy"
    graph.can_replay.return_value = mode != "stale"

    def capture(*args: Any, **kwargs: Any) -> None:
        graph.ready = True

    graph.capture.side_effect = capture
    monkeypatch.setattr(hooks, "decode_graph", lambda *_: graph)
    monkeypatch.setattr(gr_context, "_get_gr_config", lambda _: GRConfig(beam_graph_enabled=True))
    monkeypatch.setattr(hooks_module, "_hidden_logits", lambda _, x: x)
    owner = Mock(
        inputs=SimpleNamespace(width=8),
        bindings=[1],
        previous=SimpleNamespace(user_kv_managed=True),
        metadata=SimpleNamespace(prefix_length_bucket=32),
        graph=None,
    )
    if mode in ("eager", "unsupported", "stale"):
        with pytest.raises(UserKVGraphReplayRejected):
            hooks.decode_logits(owner)
        graph.replay.assert_not_called()
    else:
        assert hooks.decode_logits(owner) is graph.replay.return_value
        assert graph.capture.call_count == int(mode == "lazy")
        graph.select.assert_called_once_with(1, 8, 32)
    owner._forward.assert_not_called()
