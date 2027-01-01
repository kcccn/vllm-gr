# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CUDA ModelRunner V2 user-history graph admission and Worker replay contracts."""

from dataclasses import replace
from threading import Condition, Lock
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from tests.helpers.gr_config import config_host
from vllm_gr.config import GRConfig
from vllm_gr.platforms.cuda.user_kv import (
    load_cuda_user_kv_graph_policy,
    validate_cuda_user_kv_startup,
)
from vllm_gr.user_kv import UserKVPrefillPlan
from vllm_gr.v1.beam.batch_contracts import BeamBatchParams, BeamOutputOptions
from vllm_gr.v1.beam.dispatch import GRDeviceStateRef, GRStageKind, GRStageMetadata
from vllm_gr.v1.worker.cuda.stage_capture import CaptureRefusal
from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import CudaStageHooksV2
from vllm_gr.v1.worker.cuda.v2.gpu_model_runner_v2_resources import V2RuntimeState
from vllm_gr.v1.worker.cuda.v2.gpu_prefill_graph_runner_v2 import (
    GRPrefillCudaGraphManager,
    PrefillCapturePlan,
    is_prefill_phase_batch_v2,
)
from vllm_gr.v1.worker.model_runner_contracts import UserKVGraphReplayRejected

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def _stage(
    *,
    kind: GRStageKind = GRStageKind.PREFILL,
    cached_tokens: int | None = 16,
    managed: bool = True,
) -> GRStageMetadata:
    is_decode = kind is GRStageKind.DECODE
    return GRStageMetadata(
        session_id="s",
        dispatch_id=1 if is_decode else 0,
        stage_index=1 if is_decode else 0,
        kind=kind,
        decode_step=0 if is_decode else None,
        is_last_stage=False,
        input_device_state=GRDeviceStateRef("s", 0) if is_decode else None,
        output_device_state=GRDeviceStateRef("s", 1 if is_decode else 0),
        beam_params=BeamBatchParams(8, 2, 0.0, (), True),
        output_options=BeamOutputOptions(8, True, True, True),
        num_prompt_tokens=19,
        request_ids=("req",),
        num_prompt_tokens_by_request=(19,),
        user_kv_plan=(
            UserKVPrefillPlan("reuse", cached_tokens)
            if managed and cached_tokens is not None
            else None
        ),
    )


@pytest.mark.parametrize(  # type: ignore[misc]
    "mode",
    ["ok", "one_step", "device", "rank", "eager", "prefill", "decode", "batch", "dense"],
)
def test_cuda_v2_startup(mode: str) -> None:
    runtime = config_host()
    runtime.device_config = SimpleNamespace(device_type="cpu" if mode == "device" else "cuda")
    runtime.parallel_config = SimpleNamespace(world_size=2 if mode == "rank" else 1)
    runtime.model_config.enforce_eager = mode == "eager"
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
    "mode",
    [
        "ok",
        "one_step",
        "workers",
        "v1",
        "missing_decode",
        "nonzero_prefix",
        "missing_steps",
        "missing_max_len",
        "width_mismatch",
        "no_b1_prefill",
    ],
)
def test_v2_report_and_bucket_selection(mode: str) -> None:
    report = dict(
        runner="CudaGRModelRunnerV1" if mode == "v1" else "CudaGRModelRunnerV2",
        beam_max_width=8,
        beam_max_decode_steps=1 if mode == "one_step" else 3,
        max_model_len=256,
        prefill_graph_captured_shapes=(
            [[2, 32]] if mode == "no_b1_prefill" else [[1, 1], [1, 16], [2, 32], [1, 64]]
        ),
        cuda_beam_decode_shapes=(
            []
            if mode in ("missing_decode", "one_step")
            else [[1, 8, 32]]
            if mode == "nonzero_prefix"
            else [[1, 4, 0]]
            if mode == "width_mismatch"
            else [[1, 8, 0], [2, 4, 32]]
        ),
    )
    if mode == "missing_steps":
        report.pop("beam_max_decode_steps")
    if mode == "missing_max_len":
        report.pop("max_model_len")
    executor = Mock()
    executor.collective_rpc.return_value = [report] * (2 if mode == "workers" else 1)
    if mode not in ("ok", "one_step"):
        with pytest.raises(ValueError, match="gr.user_kv"):
            load_cuda_user_kv_graph_policy(executor)
        return
    policy = load_cuda_user_kv_graph_policy(executor)
    policy.validate_prefill(7, 128)
    policy.validate_prefill(64, 256)
    policy.validate_decode_width(8)
    for width in (0, 4, 9):
        with pytest.raises(ValueError):
            policy.validate_decode_width(width)
    for query, length in [(0, 16), (17, 16), (65, 65), (16, 257)]:
        with pytest.raises(ValueError):
            policy.validate_prefill(query, length)


@pytest.mark.parametrize(  # type: ignore[misc]
    "invalid",
    [
        "",
        "skipped_bucket",
        "cached",
        "batch",
        "query",
        "piecewise_only",
        "missing_bucket",
        "missing_req",
        pytest.param((8, 19), id="live_cached_mismatch"),
        pytest.param((0, 19), id="live_cached_zero"),
        pytest.param((16, 20), id="live_prompt_mismatch"),
        pytest.param((15, 18), id="live_geometry_shifted"),
    ],
)
def test_v2_managed_prefill_dispatch(invalid: str | tuple[int, int]) -> None:
    stage = _stage(cached_tokens=0 if invalid == "cached" else 16)
    query_tokens = 2 if invalid == "query" else 3
    scheduler_output = SimpleNamespace(
        gr_stage_metadata={"req": stage},
        num_scheduled_tokens={"req": query_tokens},
    )
    computed, prompt = invalid if isinstance(invalid, tuple) else (16, 19)
    req_states = SimpleNamespace(
        req_id_to_index={} if invalid == "missing_req" else {"req": 0},
        num_computed_tokens_np=np.array([computed], dtype=np.int32),
        prompt_len=SimpleNamespace(np=np.array([prompt], dtype=np.int32)),
    )
    runner = SimpleNamespace(req_states=req_states)

    manager = object.__new__(GRPrefillCudaGraphManager)
    manager.runner = runner
    manager.plan = PrefillCapturePlan(
        buckets=(
            (1,)
            if invalid == "missing_bucket"
            else (1, 16, 32)
            if invalid == "skipped_bucket"
            else (1, 16)
        ),
        full=True,
        piecewise=True,
        batch_sizes=(1,),
        max_model_len=256,
    )
    manager._require_fresh = False
    manager._prefill_scope = None
    manager._capture_finished = True
    manager.max_num_reqs = 2 if invalid == "batch" else 1
    expected_bucket = 32 if invalid == "skipped_bucket" else 16
    full_desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, expected_bucket, 1)
    pw_desc = BatchExecutionDescriptor(CUDAGraphMode.PIECEWISE, 16, None)
    b2_full = BatchExecutionDescriptor(CUDAGraphMode.FULL, 16, 2)
    manager._successful = {pw_desc} if invalid == "piecewise_only" else {full_desc, pw_desc}
    manager.graphs = {} if invalid == "piecewise_only" else {full_desc: object()}
    if invalid == "batch":
        manager._successful.add(b2_full)
        manager.graphs[b2_full] = object()
    manager.dispatch_counts = {"FULL": 0, "PIECEWISE": 0, "NONE": 0}

    num_reqs = 2 if invalid == "batch" else 1
    with manager.prefill_scope(scheduler_output):
        if invalid and invalid != "skipped_bucket":
            pattern = "geometry changed" if invalid in ("cached", "batch", "query") else None
            with pytest.raises(UserKVGraphReplayRejected, match=pattern):
                manager.dispatch(
                    num_reqs=num_reqs, num_tokens=query_tokens, uniform_token_count=None
                )
            assert manager.dispatch_counts == {"FULL": 0, "PIECEWISE": 0, "NONE": 0}
        else:
            desc = manager.dispatch(
                num_reqs=num_reqs, num_tokens=query_tokens, uniform_token_count=None
            )
            assert desc == full_desc
            assert manager.dispatch_counts["FULL"] == 1


def test_v2_prefill_lengths_follow_request_ids() -> None:
    stage = replace(
        _stage(managed=False),
        request_ids=("a", "b", "c"),
        num_prompt_tokens=111,
        num_prompt_tokens_by_request=(19, 37, 55),
    )
    output = SimpleNamespace(num_scheduled_tokens={"c": 7, "a": 3, "b": 5})
    # Worker rows: B, C, unused, A. Neither stage nor scheduling order applies.
    states = SimpleNamespace(
        req_id_to_index={"b": 0, "c": 1, "a": 3},
        num_computed_tokens_np=[32, 48, 0, 16],
        prompt_len=SimpleNamespace(np=[37, 55, 0, 19]),
    )
    runner = SimpleNamespace(req_states=states)
    assert is_prefill_phase_batch_v2(runner, output, expected_stage=stage)

    # C is stale but still has seven query tokens.
    states.num_computed_tokens_np[1] = 47
    states.prompt_len.np[1] = 54
    assert not is_prefill_phase_batch_v2(runner, output, expected_stage=stage)
    assert is_prefill_phase_batch_v2(runner, output)
    assert not is_prefill_phase_batch_v2(runner, output, require_fresh=True)


def test_v2_managed_prefill_requires_gr_graph_manager() -> None:
    stage = _stage()
    scheduler_output = SimpleNamespace(gr_stage_metadata={"req": stage})
    worker = SimpleNamespace(cudagraph_manager=object())
    hooks = CudaStageHooksV2(worker)
    with pytest.raises(UserKVGraphReplayRejected, match="GRPrefillCudaGraphManager"):
        hooks.prefill_logits(Mock(), scheduler_output)


@pytest.mark.parametrize(  # type: ignore[misc]
    "mode",
    [
        "ready",
        "not_ready",
        "nonzero_bucket",
        "eager",
        "startup_failed",
        "runtime_failed",
        "stale",
        "dynamic",
    ],
)
def test_v2_managed_decode(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.v1.worker import gr_context
    from vllm_gr.v1.worker.cuda.v2 import gpu_beam_stage_runner_v2 as hooks_module

    bucket = 32 if mode == "nonzero_bucket" else 0
    runtime = V2RuntimeState(startup_max_width=8)
    if mode == "startup_failed":
        runtime.startup_shape_failures[1, 8] = CaptureRefusal("failed")
    if mode == "runtime_failed":
        runtime.runtime_failures[1, 8] = CaptureRefusal("failed")
    worker = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=mode == "eager"),
        _gr_v2_runtime=runtime,
    )
    hooks = CudaStageHooksV2(worker)
    graph = Mock()
    graph.ready = mode not in ("not_ready", "nonzero_bucket")
    graph.can_replay.return_value = mode not in ("not_ready", "nonzero_bucket", "stale")
    monkeypatch.setattr(hooks, "decode_graph", lambda *_: graph)
    monkeypatch.setattr(hooks_module, "get_v2_runtime", lambda _: runtime)
    monkeypatch.setattr(gr_context, "_get_gr_config", lambda _: GRConfig(beam_graph_enabled=True))
    monkeypatch.setattr(hooks_module, "_hidden_logits", lambda _, x: x)
    owner = Mock(
        inputs=SimpleNamespace(width=8),
        bindings=[1],
        dynamic=object() if mode == "dynamic" else None,
        prepared=None,
        previous=SimpleNamespace(user_kv_plan=UserKVPrefillPlan("reuse", 16)),
        metadata=SimpleNamespace(prefix_length_bucket=bucket),
        graph=None,
    )
    if mode != "ready":
        with pytest.raises(UserKVGraphReplayRejected):
            hooks.decode_logits(owner)
        graph.replay.assert_not_called()
        graph.capture.assert_not_called()
    else:
        assert hooks.decode_logits(owner) is graph.replay.return_value
        graph.capture.assert_not_called()
        graph.select.assert_not_called()
    owner._forward.assert_not_called()


def test_cuda_user_kv_default_off_and_unmanaged_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.v1.worker import gr_context
    from vllm_gr.v1.worker.cuda.v2 import gpu_beam_stage_runner_v2 as hooks_module

    assert GRConfig().user_kv.enabled is False

    stage = _stage(cached_tokens=None, managed=False)
    scheduler_output = SimpleNamespace(
        gr_stage_metadata={"req": stage},
        num_scheduled_tokens={"req": 19},
    )
    req_states = SimpleNamespace(
        req_id_to_index={"req": 0},
        num_computed_tokens_np=np.array([0], dtype=np.int32),
        prompt_len=SimpleNamespace(np=np.array([19], dtype=np.int32)),
    )
    manager = object.__new__(GRPrefillCudaGraphManager)
    manager.runner = SimpleNamespace(req_states=req_states)
    manager.plan = PrefillCapturePlan(
        buckets=(32,),
        full=True,
        piecewise=True,
        batch_sizes=(1,),
        max_model_len=256,
    )
    manager._require_fresh = False
    manager._prefill_scope = None
    manager._capture_finished = True
    manager.max_num_reqs = 1
    pw_desc = BatchExecutionDescriptor(CUDAGraphMode.PIECEWISE, 32, None)
    manager._successful = {pw_desc}
    manager.graphs = {}
    manager.dispatch_counts = {"FULL": 0, "PIECEWISE": 0, "NONE": 0}

    with manager.prefill_scope(scheduler_output):
        desc = manager.dispatch(num_reqs=1, num_tokens=19, uniform_token_count=None)
    assert desc == pw_desc
    assert manager.dispatch_counts["PIECEWISE"] == 1

    runtime = V2RuntimeState(startup_max_width=8)
    runtime.startup_shape_failures[1, 8] = CaptureRefusal("failed")
    worker = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        _gr_v2_runtime=runtime,
    )
    hooks = CudaStageHooksV2(worker)
    monkeypatch.setattr(hooks_module, "get_v2_runtime", lambda _: runtime)
    monkeypatch.setattr(gr_context, "_get_gr_config", lambda _: GRConfig(beam_graph_enabled=True))
    owner = Mock(
        inputs=SimpleNamespace(width=8),
        bindings=[1],
        dynamic=None,
        prepared=None,
        previous=SimpleNamespace(user_kv_plan=None),
        metadata=SimpleNamespace(prefix_length_bucket=0),
        graph=None,
    )
    assert hooks.decode_logits(owner) is owner._forward.return_value
    owner._forward.assert_called_once_with()


def test_managed_decode_binds_attention_with_prefix_policy_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm_gr.v1.attention.backends.beam_attn_gpu as beam_attn_gpu
    import vllm_gr.v1.attention.backends.cuda.metadata as cuda_meta
    from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import GPUBeamStageRunner

    seen: dict[str, object] = {}

    def fake_build_async(**kwargs: object) -> object:
        seen.update(kwargs)
        return SimpleNamespace(prefix_length_bucket=0)

    monkeypatch.setattr(beam_attn_gpu, "GPUBeamAttentionBatch", lambda *a, **kw: object())
    monkeypatch.setattr(cuda_meta, "build_async", fake_build_async)
    stage = _stage(kind=GRStageKind.DECODE)
    runner = object.__new__(GPUBeamStageRunner)
    runner.prepared = SimpleNamespace(metadata=stage, layout=object())
    runner.inputs = SimpleNamespace(
        upload=lambda _p: {"positions": "pos"},
        block_size=16,
        max_model_len=256,
    )
    runner.worker = SimpleNamespace(
        kv_cache_config=SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=("l0",))]),
        model_config=SimpleNamespace(
            get_num_attention_heads=lambda _p: 8,
            get_num_kv_heads=lambda _p: 2,
        ),
        parallel_config=object(),
    )
    runner.gr_settings = SimpleNamespace(prefix_policy="auto", prefix_min_chain_us=150.0)
    runner.explicit_fa_version = None
    runner.beam = SimpleNamespace(sessions=("sess",))
    runner.execution_mask = "mask"
    runner.slots = "slots"

    runner._bind_attention(stage)
    assert seen["prefix_policy"] == "off"


@pytest.mark.parametrize(  # type: ignore[misc]
    "schedule,dynamic",
    [("dynamic_beam_widths", False), ("per_parent_beam_widths", True)],
)
def test_user_kv_uniform_beam_routing(schedule: str, dynamic: bool) -> None:
    from msgspec import structs

    from tests.helpers.beam_requests import make_batch_request
    from vllm_gr.platforms.cuda.beam_routing import uses_dynamic_beam
    from vllm_gr.platforms.cuda.user_kv import CudaUserKVGraphPolicy
    from vllm_gr.platforms.npu.gr.user_kv import AscendUserKVGraphPolicy
    from vllm_gr.user_kv import USER_KV_EXTRA_ARG
    from vllm_gr.v1.beam.batch_contracts import GRAdmissionError
    from vllm_gr.v1.core.sched.beam_async_scheduler import _prepare_gr_session

    batch = make_batch_request(max_tokens=3)
    params = structs.replace(batch.beam_params, **{schedule: (4, 4, 4)})
    assert uses_dynamic_beam(params) is dynamic
    batch.items[0].request.sampling_params.extra_args = {USER_KV_EXTRA_ARG: {"uid": "u"}}
    request = structs.replace(batch, beam_params=params)

    cuda_cache = Mock(graph_policy=CudaUserKVGraphPolicy((16,), 256, 4))
    cuda_scheduler = SimpleNamespace(
        scheduler_config=SimpleNamespace(async_scheduling=True, max_num_batched_tokens=256),
        vllm_config=None,
        _gr_user_kv_cache=cuda_cache,
    )
    if dynamic:
        with pytest.raises(GRAdmissionError, match="per_parent_beam_widths"):
            _prepare_gr_session(cuda_scheduler, request)
        cuda_cache.admit.assert_not_called()
    else:
        session = _prepare_gr_session(cuda_scheduler, request)
        assert session.user_kv is cuda_cache.admit.return_value

    ascend_cache = Mock(graph_policy=AscendUserKVGraphPolicy({3: 3}, frozenset({4})))
    ascend_cache.admit.side_effect = ValueError("reached_ascend_admit")
    ascend_scheduler = SimpleNamespace(
        scheduler_config=SimpleNamespace(async_scheduling=True),
        vllm_config=None,
        _gr_user_kv_cache=ascend_cache,
    )
    with pytest.raises(GRAdmissionError, match="reached_ascend_admit"):
        _prepare_gr_session(ascend_scheduler, request)
    ascend_cache.admit.assert_called_once()


@pytest.mark.parametrize("capture_ok", [True, False])  # type: ignore[misc]
def test_v2_managed_decode_rebuilds_after_forced_discard(
    capture_ok: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    from vllm_gr.v1.worker import gr_context
    from vllm_gr.v1.worker.cuda.beam_decode_graph import BeamDecodeCaptureUnsupported
    from vllm_gr.v1.worker.cuda.v2 import gpu_beam_stage_runner_v2 as hooks_module

    runtime = V2RuntimeState(startup_max_width=8, graphs_discarded=True)
    worker = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        device="cpu",
        _gr_v2_runtime=runtime,
    )
    hooks = CudaStageHooksV2(worker)
    graph = Mock()
    graph.ready = False
    graph.can_replay.side_effect = lambda: graph.ready

    def fake_capture(*_a: object, **_kw: object) -> None:
        if not capture_ok:
            raise BeamDecodeCaptureUnsupported("unsupported")
        graph.ready = True

    graph.capture.side_effect = fake_capture
    pool = Mock()
    pool.can_retry.return_value = True
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: worker)
    monkeypatch.setattr(hooks_module, "capture_stream_pool", lambda device: pool)
    monkeypatch.setattr(hooks, "decode_graph", lambda *_: graph)
    monkeypatch.setattr(hooks_module, "get_v2_runtime", lambda _: runtime)
    monkeypatch.setattr(gr_context, "_get_gr_config", lambda _: GRConfig(beam_graph_enabled=True))
    monkeypatch.setattr(hooks_module, "_hidden_logits", lambda _, x: x)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda _dev: None)
    owner = Mock(
        inputs=SimpleNamespace(width=8),
        bindings=[1],
        dynamic=None,
        prepared=None,
        previous=SimpleNamespace(user_kv_plan=UserKVPrefillPlan("reuse", 16)),
        metadata=SimpleNamespace(prefix_length_bucket=0),
        graph=None,
    )
    if capture_ok:
        # A full pool must reject managed replay without falling back to eager.
        pool.can_retry.return_value = False
        with pytest.raises(UserKVGraphReplayRejected):
            hooks.decode_logits(owner)
        assert runtime.runtime_failures[1, 8].stream_unavailable
        graph.capture.assert_not_called()
        pool.can_retry.return_value = True
        assert hooks.decode_logits(owner) is graph.replay.return_value
        assert (1, 8) not in runtime.runtime_failures
        assert hooks.decode_logits(owner) is graph.replay.return_value
        graph.capture.assert_called_once()
        assert graph.replay.call_count == 2
    else:
        with pytest.raises(UserKVGraphReplayRejected):
            hooks.decode_logits(owner)
        graph.capture.assert_called_once()
        graph.replay.assert_not_called()
        assert (1, 8) in runtime.runtime_failures
    owner._forward.assert_not_called()


@pytest.fixture  # type: ignore[misc]
def receipt_owner(monkeypatch: pytest.MonkeyPatch) -> Mock:
    from vllm_gr.v1.worker.cuda.beam_final_output import GPUBeamFinalOutput

    # Exercise the real single-delivery guard without allocating CUDA buffers.
    final = GPUBeamFinalOutput.__new__(GPUBeamFinalOutput)
    final._lock = Lock()
    final._delivered = final._aborted = False
    final._done_recorded = True
    monkeypatch.setattr("torch.cuda.current_stream", Mock())
    owner = Mock(final_output=final, control_drained=Condition(), control_busy=[True, True])
    owner.release_terminal_if_drained.return_value = False
    return owner


@pytest.mark.parametrize(  # type: ignore[misc]
    "prefill_error,reject_first",
    [
        pytest.param(True, False, id="prefill_error_before_rejection"),
        pytest.param(True, True, id="prefill_error_after_rejection"),
        pytest.param(False, True, id="prefill_success"),
    ],
)
def test_cuda_rejection_respects_receipt_order(
    receipt_owner: Mock, prefill_error: bool, reject_first: bool
) -> None:
    from vllm_gr.v1.beam.dispatch import GR_WORKER_RESULT_ATTR
    from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import (
        AsyncGPUBeamOutput,
        GPUBeamStageRunner,
    )

    binding = SimpleNamespace(native_request_id="req", item_index=0)
    prefill = SimpleNamespace(entries=[SimpleNamespace(metadata=_stage(), binding=binding)])
    decode = SimpleNamespace(entries=[SimpleNamespace(metadata=_stage(kind=GRStageKind.DECODE))])
    owner = receipt_owner
    owner.configure_mock(
        previous=_stage(),
        bindings=[binding],
        pending=(decode, 1),
        execution_error=None,
        cancelled=False,
        _rejected_stage=None,
        copy_done=[Mock()],
        host_control=np.array([[[0, 1, 1] if prefill_error else [1, 0, 0]]]),
    )
    owner.admit.return_value = decode
    owner.hooks.decode_logits.side_effect = UserKVGraphReplayRejected("missing graph")
    first = AsyncGPUBeamOutput(owner, prefill, 0, False)
    if not reject_first:
        first.get_output()
    GPUBeamStageRunner.execute(owner, Mock(), Mock())
    second = GPUBeamStageRunner.sample(owner)
    assert owner.cancelled
    r1, r2 = [getattr(out.get_output(), GR_WORKER_RESULT_ATTR)["s"] for out in (first, second)]
    if prefill_error:
        assert r1.terminal_result is not None
        assert r1.terminal_result.failure.code == "beam_device_error"
        assert r2.terminal_result is None
    else:
        assert not r1.finished and r1.terminal_result is None
        assert r2.terminal_result.failure.code == "user_kv_replay_rejected"
    assert owner.control_busy == [False, False]


def test_rejected_decode_fences_pending_binding_before_release(
    receipt_owner: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import GPUBeamStageRunner

    owner = receipt_owner
    binding = SimpleNamespace(native_request_id="req")
    decode = SimpleNamespace(entries=[SimpleNamespace(metadata=_stage(kind=GRStageKind.DECODE))])
    owner.configure_mock(
        previous=_stage(),
        bindings=[binding],
        pending=(decode, 1),
        control_busy=[False, True],
        control_lock=Lock(),
        execution_error=None,
        closed=False,
        cancelled=False,
        _rejected_stage=None,
    )
    owner.admit.return_value = decode
    owner.hooks.decode_logits.side_effect = UserKVGraphReplayRejected("missing graph")
    producer, consumer = Mock(), Mock()
    monkeypatch.setattr("torch.cuda.current_stream", lambda device: producer)
    # The previous Prefill is complete. Only a new producer event covers the binding.
    pending: list[GRStageMetadata] = []
    owner._bind_attention.side_effect = pending.append
    owner.last_work.query.return_value = True

    def record(stream: Mock) -> None:
        assert stream is producer and pending
        owner.last_work.query.return_value = False

    def wait_event(event: Mock) -> None:
        assert event is owner.last_work
        pending.clear()

    owner.last_work.record.side_effect = record
    consumer.wait_event.side_effect = wait_event
    GPUBeamStageRunner.execute(owner, Mock(), Mock())
    monkeypatch.setattr("torch.cuda.current_stream", lambda device: consumer)
    GPUBeamStageRunner.sample(owner).get_output()
    GPUBeamStageRunner.cancel(owner, binding)
    assert pending
    GPUBeamStageRunner.release(owner, binding, consumer_done=Mock())
    assert owner.closed and not pending


def test_cuda_rejection_receipt_drains_following_in_flight_stage(receipt_owner: Mock) -> None:
    from vllm_gr.v1.beam.dispatch import GR_WORKER_RESULT_ATTR
    from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import AsyncGPUBeamOutput
    from vllm_gr.v1.worker.outputs import GRModelRunnerOutput

    failed_stage = _stage(kind=GRStageKind.DECODE)
    next_stage = replace(
        failed_stage,
        dispatch_id=2,
        stage_index=2,
        decode_step=1,
        input_device_state=GRDeviceStateRef("s", 1),
        output_device_state=GRDeviceStateRef("s", 2),
    )
    owner = receipt_owner
    rejected = (failed_stage.dispatch_id, "missing graph")

    out1 = AsyncGPUBeamOutput(
        owner,
        SimpleNamespace(entries=[SimpleNamespace(metadata=failed_stage)]),
        0,
        False,
        rejected,
    ).get_output()
    out2 = AsyncGPUBeamOutput(
        owner,
        SimpleNamespace(entries=[SimpleNamespace(metadata=next_stage)]),
        1,
        False,
        rejected,
    ).get_output()

    for out in (out1, out2):
        assert isinstance(out, GRModelRunnerOutput)
        assert out.req_ids == ["req"]
        assert out.sampled_token_ids == [[]]
    r1 = getattr(out1, GR_WORKER_RESULT_ATTR)["s"]
    r2 = getattr(out2, GR_WORKER_RESULT_ATTR)["s"]
    assert r1.dispatch_id == 1 and r1.finished is True
    assert r1.terminal_result.failure.code == "user_kv_replay_rejected"
    assert r1.terminal_result.failure.message == "missing graph"
    assert r2.dispatch_id == 2 and r2.finished is True and r2.terminal_result is None
    assert r1.resources_released is False and r2.resources_released is False
    assert owner.control_busy == [False, False]
