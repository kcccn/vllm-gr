# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""ModelRunner V2 execution hooks for the persistent GR stage runner.

The stage-runner core (``gpu_beam_stage_runner.GPUBeamStageRunner``) is
runner-agnostic; only the native execution surface differs.  This module maps
that surface onto the V2 ModelRunner
(``vllm.v1.worker.gpu.model_runner.GPUModelRunner``):

- forward: ``set_forward_context`` + the torch.compile'd ``runner.model``
  (V2 has no ``_model_forward`` helper; the same route is proven by the V2
  beam-decode graph capture, ``gpu_model_runner_v2_resources``).
- prefill logits: native ``execute_model`` publishes ``ExecuteModelState``
  carrying ``hidden_states``; logits are computed from
  ``hidden_states[logits_indices]`` (the ``patched_sample_v2`` contract).
- CPU input fence: not needed — V2 builds a fresh ``InputBatch`` per step and
  never reuses pinned CPU input buffers across steps.
- native state consumption: the V2 per-step state machine
  (``finish_requests`` → ``free_states`` → ``add_requests`` →
  ``update_requests`` → ``block_tables.apply_staged_writes``), with
  ``add_requests`` called only for new requests. Persistent GR decode and
  retirement need no repeated native sampler buffer refresh.
- decode block ids: read from ``GRStageMetadata.kv_blocks`` (published by the
  scheduler); V2 keeps no host-side request state with block ids.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any, ClassVar

import torch
from vllm.logger import init_logger

from vllm_gr.v1.beam.dispatch import GR_STAGE_OUTPUT_ATTR
from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView
from vllm_gr.v1.worker.cuda.beam_capture_stream import (
    BeamDecodeStreamUnavailable,
    capture_stream_pool,
)
from vllm_gr.v1.worker.cuda.beam_decode_graph import BeamDecodeCaptureUnsupported
from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import (
    BeamRequestBinding,
    GPUBeamStageRunner,
    _active_decode_width,
    _hidden_logits,
    should_replay_decode_graph,
)
from vllm_gr.v1.worker.cuda.gpu_stage_hooks import CudaStageHooks
from vllm_gr.v1.worker.cuda.stage_capture import CaptureRefusal
from vllm_gr.v1.worker.cuda.v2.gpu_model_runner_v2_resources import get_v2_runtime
from vllm_gr.v1.worker.model_runner_contracts import UserKVGraphReplayRejected
from vllm_gr.v1.worker.sliced_logits_patch import gr_vocab_slice

logger = init_logger(__name__)


def _decode_fallback(owner: GPUBeamStageRunner, managed: bool) -> torch.Tensor | None:
    if managed:
        raise UserKVGraphReplayRejected("CUDA user_kv Decode requires a live captured graph")
    return owner._forward()


class CudaStageHooksV2(CudaStageHooks):
    """V2 native operations and graph policy for the shared CUDA stage core."""

    persistent_graph_install: ClassVar[bool] = False
    uses_shared_worker_inputs: ClassVar[bool] = True
    # Both runners allocate and use the transposed head only when slicing is requested.
    supports_transposed_head: ClassVar[bool] = True
    specialize_constraint_steps: ClassVar[bool] = True

    def _ensure_shared_inputs(
        self, owner: GPUBeamStageRunner, *, block_size: int | None = None
    ) -> Any:
        from vllm_gr.v1.worker.cuda.v2.gpu_model_runner_v2_resources import (
            V2InputBuffers,
        )

        worker, beam = self.worker, owner.beam
        if block_size is None:
            groups = worker.kv_cache_config.kv_cache_groups
            if len(groups) != 1:
                raise RuntimeError("Asynchronous scheduling requires one uniform KV cache group")
            block_size = groups[0].block_size
        runtime = get_v2_runtime(worker)
        inputs = runtime.inputs
        if inputs is None:
            inputs = V2InputBuffers(
                beam.state.beam_width,
                worker.model_config.max_model_len,
                block_size,
                beam.state.device,
                max_batch=beam.workspace.max_batch,
            )
            runtime.inputs = inputs
        # Extensible KV can reduce the logical length after graph capture.
        if (
            inputs.width != beam.state.beam_width
            or inputs.max_batch != beam.workspace.max_batch
            or inputs.max_model_len < worker.model_config.max_model_len
            or inputs.block_size != block_size
        ):
            raise RuntimeError("GR fixed input capacity changed during the worker lifetime")
        return inputs

    def _bind_shared_inputs(self, owner: GPUBeamStageRunner, inputs: Any, rows: int) -> None:
        owner.inputs = inputs
        owner.input_ids = inputs.input_ids[:rows]
        owner.positions = inputs.positions[:rows]
        owner.slots = inputs.slots[:rows]
        owner.execution_mask = inputs.execution_mask[:rows]

    def initialize_inputs(self, owner: GPUBeamStageRunner, rows: int) -> None:
        inputs = self._ensure_shared_inputs(owner)
        self._bind_shared_inputs(owner, inputs, rows)

    def activate_dynamic_width(
        self, owner: GPUBeamStageRunner, width: int, block_size: int
    ) -> None:
        inputs = self._ensure_shared_inputs(owner, block_size=block_size)
        if not 1 <= width <= inputs.width:
            raise ValueError("dynamic Decode width exceeds V2 shared input buffer capacity")
        batch_size = len(owner.bindings)
        rows = batch_size * width
        self._bind_shared_inputs(owner, inputs, rows)
        prefixes = owner.beam.workspace.prefix_token_ids[:batch_size]
        owner.prefixes = prefixes.reshape(-1, prefixes.shape[-1])[:rows]

    @staticmethod
    def required_constraint_rows(batch_size: int, beam_width: int) -> int:
        return batch_size * beam_width

    def prepare_new_adapter(self, view: BeamBatchExecutionView) -> None:
        # Every V2 adapter uses the same Worker storage. Keep captured graphs.
        pass

    def decode_graph(self, batch_size: int, beam_width: int) -> Any:
        from vllm_gr.v1.worker.cuda.beam_decode_graph import get_beam_decode_graph
        from vllm_gr.v1.worker.cuda.v2.gpu_model_runner_v2_resources import (
            V2BeamDecodeGraph,
        )

        return get_beam_decode_graph(
            self.worker,
            batch_size=batch_size,
            beam_width=beam_width,
            graph_type=V2BeamDecodeGraph,
        )

    def decode_logits(self, owner: GPUBeamStageRunner) -> torch.Tensor | None:
        assert owner.inputs is not None
        from vllm_gr.config.models import MAX_NPU_BEAM_GRAPH_WIDTHS
        from vllm_gr.v1.worker.gr_context import (
            _get_gr_config,
        )

        worker = self.worker
        runtime = get_v2_runtime(worker)
        batch_size = len(owner.bindings)
        width = _active_decode_width(owner)
        cfg = _get_gr_config(worker)
        stage = getattr(owner, "previous", None)
        managed = stage is not None and stage.user_kv_plan is not None
        bucket = getattr(getattr(owner, "metadata", None), "prefix_length_bucket", 0)
        geometry = (batch_size, width, bucket) if bucket else (batch_size, width)
        startup = runtime.startup_refusal(batch_size, width, bucket)
        refusal = runtime.runtime_failures.get(geometry, startup)
        owner.graph = None
        if (
            (managed and (owner.dynamic is not None or bucket != 0))
            or worker.model_config.enforce_eager
            or not cfg.beam_graph_enabled
            or batch_size not in cfg.deployment.beam_batch_sizes
            or (refusal is not None and not refusal.stream_unavailable)
            or (runtime.capture_failed and not runtime.deferred_widths)
        ):
            return _decode_fallback(owner, managed)

        owner.graph = self.decode_graph(batch_size, width)
        if bucket:
            owner.graph.select(batch_size, width, bucket)
        # A published startup graph must never silently recapture on a miss.
        planned = runtime.startup_max_width is not None and (
            width == runtime.startup_max_width or width in (cfg.beam_graph_widths or ())
        )
        allow_lazy_capture = (
            bool(bucket)
            or refusal is not None
            or runtime.graphs_discarded
            or (owner.dynamic is not None and not planned)
        )
        if not owner.graph.ready and allow_lazy_capture:
            bindings = getattr(owner.graph, "_bindings", None)
            captured_widths = (
                {sig.beam_width for sig in bindings} if isinstance(bindings, dict) else set()
            )
            # Reserve slots for deferred startup widths. A runtime refusal
            # has no graph to retain and must not block a different width.
            captured_widths.update(runtime.deferred_widths)
            if width not in captured_widths and len(captured_widths) >= MAX_NPU_BEAM_GRAPH_WIDTHS:
                owner.graph = None
                return _decode_fallback(owner, managed)
            # Skip a known refusal without a device fence. If capacity changes
            # after this check, the actual acquisition failure still needs one.
            pool = capture_stream_pool(torch.cuda.current_stream(worker.device).device)
            if pool is not None and not pool.can_retry(owner.graph.signature):
                # Only a discarded startup graph needs a new record so startup
                # revalidation can distinguish deferral from a lost graph.
                if planned and not bucket and refusal is None:
                    runtime.runtime_failures[geometry] = CaptureRefusal(
                        "Decode capture stream unavailable", stream_unavailable=True
                    )
                owner.graph = None
                return _decode_fallback(owner, managed)
            try:
                owner.graph.capture(owner._forward_hidden, persistent_install=False)
            except BeamDecodeCaptureUnsupported as error:
                error.prepare_fallback(worker.device, owner.graph.discard_selected)
                unavailable = isinstance(error, BeamDecodeStreamUnavailable)
                if startup is None or not unavailable:
                    runtime.runtime_failures[geometry] = CaptureRefusal(str(error), unavailable)
                owner.graph = None
                if not managed:
                    logger.warning(
                        "GR runtime Decode capture unsupported; using eager for B=%d W=%d: %s",
                        batch_size,
                        width,
                        error,
                    )
                return _decode_fallback(owner, managed)
            runtime.capture_failed = False
            runtime.runtime_failures.pop(geometry, None)
            if not bucket:
                runtime.startup_shape_failures.pop((batch_size, width), None)
        if managed and not owner.graph.can_replay():
            return _decode_fallback(owner, managed)
        if should_replay_decode_graph_v2(
            worker, owner.graph, batch_size=batch_size, beam_width=width, prefix_bucket=bucket
        ):
            return _hidden_logits(owner, owner.graph.replay())
        return _decode_fallback(owner, managed)

    def consume_retirement_state(
        self, scheduler_output: Any, bindings: tuple[BeamRequestBinding, ...]
    ) -> None:
        self.consume_native_state(
            replace(
                scheduler_output,
                finished_req_ids=scheduler_output.finished_req_ids
                | {binding.native_request_id for binding in bindings},
            )
        )

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attention: Any,
        slot_mappings: Any,
        capture: bool,
    ) -> torch.Tensor:
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import BatchDescriptor, set_forward_context

        worker = self.worker
        # The V2 model is torch.compile'd (no _model_forward helper).  Capture
        # runs under the shared BeamDecodeGraph, whose _BeamDecodeModel routes
        # a FULL runtime mode + the fixed-width BatchDescriptor into the graph
        # registration (the descriptor must match the startup capture width —
        # same contract as the V1 hooks); eager decode keeps the
        # metadata-rebuild path (NONE).
        with set_forward_context(
            attention,
            worker.vllm_config,
            num_tokens=input_ids.numel(),
            cudagraph_runtime_mode=CUDAGraphMode.FULL if capture else CUDAGraphMode.NONE,
            batch_descriptor=BatchDescriptor(num_tokens=input_ids.numel(), uniform=True),
            slot_mapping=slot_mappings,
        ):
            return worker.model(
                input_ids=input_ids,
                positions=positions,
            )

    def prefill_logits(
        self, original: Callable[..., Any], scheduler_output: Any, *args: Any, **kwargs: Any
    ) -> torch.Tensor:
        worker = self.worker
        from contextlib import nullcontext

        from vllm_gr.v1.worker.cuda.v2.gpu_prefill_graph_runner_v2 import (
            GRPrefillCudaGraphManager,
            managed_user_kv_prefill_stage,
        )

        manager = getattr(worker, "cudagraph_manager", None)
        if managed_user_kv_prefill_stage(scheduler_output) is not None and not isinstance(
            manager, GRPrefillCudaGraphManager
        ):
            raise UserKVGraphReplayRejected(
                "CUDA user_kv Prefill requires GRPrefillCudaGraphManager"
            )
        scope = (
            manager.prefill_scope(scheduler_output)
            if isinstance(manager, GRPrefillCudaGraphManager)
            else nullcontext()
        )
        with scope:
            out = original(worker, scheduler_output, *args, **kwargs)
        state = getattr(worker, "execute_model_state", None)
        if out is not None or state is None or state.hidden_states is None:
            raise RuntimeError(
                "native GR Prefill must publish hidden states through execute_model_state"
            )
        # GR consumes this forward instead of the native sampler. Release the
        # pending native state so a later sampler cannot consume stale logits.
        worker.execute_model_state = None
        # Same contract as the native V2 sampler
        # (``GPUModelRunner.sample``: ``hidden_states[input_batch.logits_indices]``,
        # unconditional).  A Host-side bounds check on ``logits_indices`` would
        # force a device->host sync right after the Prefill forward — the
        # sampler's own indexing is the authoritative contract and needs none.
        batch = state.input_batch
        stages = getattr(scheduler_output, GR_STAGE_OUTPUT_ATTR, None)
        if not stages or len(stages) != 1:
            raise ValueError("GR Prefill requires one logical batch's metadata")
        request_ids = next(iter(stages.values())).request_ids
        native_ids = batch.req_ids
        if (
            len(set(request_ids)) != len(request_ids)
            or len(set(native_ids)) != len(native_ids)
            or set(request_ids) != set(native_ids)
            or len(batch.cu_num_logits_np) != len(request_ids) + 1
            or any(b - a != 1 for a, b in zip(batch.cu_num_logits_np, batch.cu_num_logits_np[1:]))
        ):
            raise ValueError("GR Prefill requires exactly one logit row per batch member")
        indices = batch.logits_indices
        if tuple(native_ids) != tuple(request_ids):
            from vllm.utils.torch_utils import async_tensor_h2d

            native_rows = {request_id: row for row, request_id in enumerate(native_ids)}
            order = async_tensor_h2d(
                [native_rows[request_id] for request_id in request_ids],
                device=worker.device,
                dtype=torch.long,
            )
            indices = indices[order]
        # Restore only the sampled rows. Native request/KV order remains intact.
        sample_hidden = state.hidden_states[indices]
        with gr_vocab_slice():
            logits = worker.model.compute_logits(sample_hidden)
        # GR bypasses native sample_tokens/postprocess, which normally advances
        # this GPU counter. update_requests only updates its CPU mirror; without
        # the device update a continuation gathers the previous chunk again.
        # Complete GR Prefill consumes its actual query length (not graph
        # padding), including after a Prefix Cache hit. Generated token history
        # remains owned by GR, so use the count-only native update.
        worker.postprocess_num_computed_tokens(batch)
        return logits

    def finish_native_output(self) -> None:
        """Finish output submission without repeating native Prefill updates."""
        self.worker.execute_model_state = None

    def prefill_stage_fence(self) -> None:
        # V2 prepares a fresh InputBatch per execute_model call; there are no
        # reused pinned CPU input buffers to fence against.
        return None

    def consume_native_state(self, scheduler_output: Any) -> None:
        worker = self.worker
        # Preserve native lifecycle and KV updates on every dispatch.
        worker.finish_requests(scheduler_output)
        worker.free_states(scheduler_output)
        if scheduler_output.scheduled_new_reqs:
            worker.add_requests(scheduler_output)
        worker.update_requests(scheduler_output)
        worker.block_tables.apply_staged_writes()

    def decode_block_ids(self, session_id: str) -> list[list[int]]:
        # The scheduler publishes kv_blocks on every dispatch; V2 has no
        # host-side request state to consult.  Reaching here means the
        # metadata path was not used — a protocol error upstream.
        raise RuntimeError(
            "V2 stage execution requires GRStageMetadata.kv_blocks "
            f"(session {session_id} dispatched without scheduler block publication)"
        )


def should_replay_decode_graph_v2(
    worker: Any,
    graph: Any,
    *,
    batch_size: int,
    beam_width: int | None = None,
    prefix_bucket: int = 0,
) -> bool:
    """Unselected/refused shapes fall back; missing selected graphs remain fatal."""
    from vllm_gr.v1.worker.gr_context import (
        _get_gr_config,
    )

    cfg = _get_gr_config(worker)
    requested = not worker.model_config.enforce_eager and cfg.beam_graph_enabled
    if requested and batch_size not in cfg.deployment.beam_batch_sizes:
        if graph is not None:
            raise RuntimeError("Unconfigured Decode shape has a published graph")
        return False
    runtime = get_v2_runtime(worker)
    width = beam_width if beam_width is not None else runtime.startup_max_width
    if (
        requested
        and width is not None
        and runtime.startup_refusal(batch_size, width, prefix_bucket)
    ):
        if graph is not None:
            raise RuntimeError("Decode capture failed but a graph is still published")
        return False
    return should_replay_decode_graph(worker, graph, capture_failed=runtime.capture_failed)
