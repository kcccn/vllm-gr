# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Shared Beam Forward capture and replay for both execution interfaces."""

from __future__ import annotations

import weakref
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

import torch
from vllm.compilation.cuda_graph import CUDAGraphOptions, CUDAGraphWrapper
from vllm.config import CUDAGraphMode
from vllm.forward_context import (
    BatchDescriptor,
    get_forward_context,
    is_forward_context_available,
)
from vllm.model_executor.offloader import get_offloader

from vllm_gr.v1.worker.cuda.beam_capture_stream import (
    BeamDecodeCaptureUnsupported as BeamDecodeCaptureUnsupported,
)
from vllm_gr.v1.worker.cuda.beam_capture_stream import (
    capture_stream_pool,
)
from vllm_gr.v1.worker.cudagraph_capture import is_recoverable_capture_error


@dataclass(frozen=True, slots=True)
class BeamDecodeGraphSignature:
    batch_size: int
    beam_width: int
    num_model_rows: int
    prefix_bucket: int = 0

    def __post_init__(self) -> None:
        if (
            type(self.prefix_bucket) is not int
            or self.prefix_bucket < 0
            or type(self.batch_size) is not int
            or type(self.beam_width) is not int
            or self.batch_size < 1
            or self.beam_width < 1
            or self.num_model_rows != self.batch_size * self.beam_width
        ):
            raise ValueError("invalid Beam Decode graph signature")


class BeamDecodeGraph:
    """One engine's fixed-width graph, with a Beam-only native graph registry.

    Each interface prepares its own stable input/metadata buffers. The graph
    retains their capture-time views and Beam context; replay updates values,
    never addresses. LM head remains with the caller, as in legacy decode.
    """

    def __init__(self, worker: Any, width: int) -> None:
        self.worker = worker
        self.signature = BeamDecodeGraphSignature(1, width, width)
        self.descriptor = BatchDescriptor(num_tokens=width, uniform=True)
        self.context: Any = None
        self.capture_inputs: Any = None
        self.capture_attention: Any = None
        self._bindings: dict[BeamDecodeGraphSignature, tuple[Any, Any, Any]] = {}
        self._streams: dict[BeamDecodeGraphSignature, torch.cuda.Stream] = {}
        self._cleanup: dict[BeamDecodeGraphSignature, weakref.finalize] = {}
        self.capturing = False
        self.original_model = worker.model
        runnable = worker.model
        # Native FULL graphs may already contain the same descriptor for
        # ordinary attention. Beam captures must never replay those entries.
        while isinstance(runnable, CUDAGraphWrapper):
            runnable = runnable.unwrap()
        self.wrapper = _BeamDecodeModel(self, runnable)
        self._registries: dict[BeamDecodeGraphSignature, dict[Any, Any]] = {
            self.signature: self.wrapper.concrete_cudagraph_entries
        }
        # The caller chooses whether this wrapper remains the native model
        # entry (V1) or is installed only for the capture window (V2).
        self.installed = False

    def captured_shapes(self) -> list[list[int]]:
        """Report live captured shapes without selecting or modifying a registry."""
        return sorted(
            [key.batch_size, key.beam_width, key.prefix_bucket]
            for key, entries in self._registries.items()
            if any(entry.cudagraph is not None for entry in entries.values())
        )

    @property
    def ready(self) -> bool:
        entry = self.wrapper.concrete_cudagraph_entries.get(self.descriptor)
        return entry is not None and entry.cudagraph is not None

    def select(self, batch_size: int, beam_width: int, prefix_bucket: int = 0) -> BeamDecodeGraph:
        signature = BeamDecodeGraphSignature(
            batch_size, beam_width, batch_size * beam_width, prefix_bucket
        )
        self.signature = signature
        self.wrapper.concrete_cudagraph_entries = self._registries.setdefault(signature, {})
        self.descriptor = BatchDescriptor(num_tokens=signature.num_model_rows, uniform=True)
        return self

    def discard_geometry(self, batch_size: int, beam_width: int) -> None:
        """New input storage invalidates every length bucket for this geometry."""
        matching = tuple(
            key
            for key in self._registries
            if (key.batch_size, key.beam_width) == (batch_size, beam_width)
        )
        try:
            self._retire(matching)
        finally:
            self.select(batch_size, beam_width)

    def discard_selected(self) -> None:
        """Drop a capture whose fixed input addresses cannot be reused."""
        self._retire((self.signature,))

    def _retire(
        self, signatures: tuple[BeamDecodeGraphSignature, ...], *, warmup_only: bool = False
    ) -> None:
        # Callers serialize dispatch and retire output consumers. Replay may
        # have run on a different stream, so fence once for the whole group.
        # On a failed fence/reset leave the affected stream out of the pool.
        reusable: list[torch.cuda.Stream] = []
        try:
            if any(key in self._streams for key in signatures):
                torch.accelerator.synchronize(self.worker.device)
            for key in signatures:
                side = self._streams.get(key)
                if side is None:
                    continue
                reset = False
                for entry in self._registries[key].values():
                    if entry.cudagraph is not None:
                        entry.cudagraph.reset()
                        reset = True
                # vLLM publishes the graph only after capture. A traceback
                # can keep an unpublished graph alive and its eventual reset
                # would clear a subsequent user's cuBLAS workspace.
                if reset or warmup_only:
                    reusable.append(side)
                else:
                    pool = capture_stream_pool(side.device)
                    assert pool is not None
                    pool.quarantine(key)
        finally:
            for key in signatures:
                cleanup = self._cleanup.pop(key, None)
                if cleanup is not None:
                    cleanup.detach()
                self._streams.pop(key, None)
                self._registries[key].clear()
                self._bindings.pop(key, None)
            self.capture_inputs = self.capture_attention = None
            self.worker._beam_graph_keys = {s.num_model_rows for s in self._bindings}
        for side in reusable:
            pool = capture_stream_pool(side.device)
            assert pool is not None
            pool.release(side)

    def _check_context(self) -> None:
        if self.context is not self.worker._beam_context:
            raise RuntimeError("Beam graph context changed after capture")

    def install(self) -> None:
        """Take over ``worker.model`` so Beam FULL forwards route here."""
        if self.installed:
            return
        if self.worker.model is not self.original_model:
            raise RuntimeError("Beam graph install conflicts with a foreign model owner")
        self.worker.model = self.wrapper
        self.installed = True

    def uninstall(self) -> None:
        """Restore the native model; replay/eager decode no longer need it."""
        if not self.installed:
            return
        if self.worker.model is not self.wrapper:
            raise RuntimeError("Beam graph uninstall found an unexpected model owner")
        self.worker.model = self.original_model
        self.installed = False

    def clear(self) -> None:
        """Retire all Decode captures, including non-selected signatures."""
        self._retire(tuple(self._registries))
        self._registries.clear()
        self._registries[self.signature] = self.wrapper.concrete_cudagraph_entries

    # Torch is external to the checked GR boundary.
    @torch.inference_mode()  # type: ignore[misc]
    def capture(self, forward: Callable[[bool], Any], *, persistent_install: bool) -> None:
        """Run the caller's input adapter twice eager, then capture Forward."""
        if self.ready:
            self._check_context()
            return
        # Keep Beam captures separate from vLLM's shared pool. A pool whose
        # last graph was destroyed can remain in the allocator while captured
        # outputs are still alive; attempting to reuse it then fails. Reuse
        # our pool only while another Beam graph still owns it.
        if not any(
            getattr(entry, "cudagraph", None) is not None
            for entries in self._registries.values()
            for entry in entries.values()
        ):
            self.wrapper.graph_pool = torch.cuda.graph_pool_handle()
        # V1 replays beam FULL graphs through the native execute_model FULL
        # branch calling ``worker.model`` — the wrapper must STAY installed
        # for the engine's lifetime (uninstalled only by shutdown).  V2
        # (beam_search stage path) replays explicitly through
        # ``BeamDecodeGraph.replay()`` and never routes via ``worker.model``,
        # so the wrapper is scoped to the capture window there.
        if persistent_install:
            self.install()
        self.context = self.worker._beam_context
        stream = torch.cuda.current_stream(self.worker.device)
        pool = capture_stream_pool(stream.device)
        if pool is None:
            side = torch.cuda.Stream(device=self.worker.device)
        else:
            side = pool.acquire(stream.device, self.signature)
            self._streams[self.signature] = side
        warmup_only = True
        self.capturing = True
        try:
            side.wait_stream(stream)
            with torch.cuda.stream(side):
                if not persistent_install:
                    self.install()
                try:
                    forward(False)
                    forward(False)
                    warmup_only = False
                    try:
                        forward(True)
                    except RuntimeError as error:
                        # Only the capture call can request V2's optional
                        # fallback. Warmup, synchronization and restoration
                        # failures must propagate, regardless of their text.
                        if not persistent_install and is_recoverable_capture_error(error):
                            raise BeamDecodeCaptureUnsupported(str(error)) from error
                        raise
                finally:
                    if not persistent_install:
                        self.uninstall()
            stream.wait_stream(side)
            stream.synchronize()
            if not self.ready:
                raise RuntimeError("Beam Forward did not register its startup CUDA graph")
            if pool is not None:
                native = self.wrapper.concrete_cudagraph_entries[self.descriptor].cudagraph
                self._cleanup[self.signature] = pool.watch(self, side, native)
            self._bindings[self.signature] = (
                self.context,
                self.capture_inputs,
                self.capture_attention,
            )
            self.worker._beam_graph_keys = {
                signature.num_model_rows for signature in self._bindings
            }
        except BaseException as error:
            self._retire((self.signature,), warmup_only=warmup_only)
            if pool is not None and isinstance(error, BeamDecodeCaptureUnsupported):
                error.retired = True
            raise
        finally:
            self.capturing = False

    def can_replay(self) -> bool:
        """Whether the selected graph is captured against the live Beam context."""
        binding = self._bindings.get(self.signature)
        return binding is not None and binding[0] is self.worker._beam_context and self.ready

    def replay(self) -> torch.Tensor:
        binding = self._bindings.get(self.signature)
        if binding is None:
            raise RuntimeError("Beam graph miss for the exact batch signature")
        self.context, self.capture_inputs, self.capture_attention = binding
        self._check_context()
        if not self.ready:
            raise RuntimeError("Beam graph replay requires successful startup capture")
        entry = self.wrapper.concrete_cudagraph_entries[self.descriptor]
        assert entry.cudagraph is not None
        # Direct replay bypasses CUDAGraphWrapper's wait for weight copies
        # started outside the graph, for example by eager Prefill.
        get_offloader().sync_prev_onload()
        entry.cudagraph.replay()
        return cast(torch.Tensor, entry.output)

    def model_forward(self, *args: Any, **kwargs: Any) -> Any:
        context = get_forward_context()
        if context.batch_descriptor != self.descriptor:
            raise RuntimeError("Beam FULL dispatch does not match the startup graph width")
        if context.batch_descriptor.num_tokens != self.signature.num_model_rows:
            raise RuntimeError("Beam FULL dispatch changed physical row geometry")
        self._check_context()
        if self.capturing:
            self.capture_inputs = (args, kwargs)
            self.capture_attention = context.attn_metadata
        elif not self.ready:
            raise RuntimeError("Beam FULL dispatch requires successful startup capture")
        return CUDAGraphWrapper.__call__(self.wrapper, *args, **kwargs)


# Native vLLM stays outside the checked GR boundary.
class _BeamDecodeModel(CUDAGraphWrapper):  # type: ignore[misc]
    """Route only Beam FULL forwards into the shared component.

    Other forwards keep the original native model wrapper and its registry.
    This also permits Beam graphs when native compilation/cudagraphs are off.
    """

    def __init__(self, graph: BeamDecodeGraph, runnable: Any) -> None:
        self.graph = graph
        # Preserve native get_model()/unwrap() and capability discovery.
        super().__init__(
            runnable,
            graph.worker.vllm_config,
            CUDAGraphMode.FULL,
            CUDAGraphOptions(weak_ref_output=False),
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self.graph.original_model, name)

    def clear_graphs(self) -> None:
        # vLLM's global wrapper cleanup must also retire non-selected captures.
        self.graph.clear()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if is_forward_context_available():
            context = get_forward_context()
            metadata = context.attn_metadata
            if (
                context.cudagraph_runtime_mode is CUDAGraphMode.FULL
                and isinstance(metadata, dict)
                and any(getattr(md, "is_beam_decode", False) for md in metadata.values())
            ):
                return self.graph.model_forward(*args, **kwargs)
        return self.graph.original_model(*args, **kwargs)


def get_beam_decode_graph(
    worker: Any,
    *,
    batch_size: int = 1,
    beam_width: int | None = None,
    graph_type: type[BeamDecodeGraph] = BeamDecodeGraph,
) -> BeamDecodeGraph:
    from vllm_gr.v1.worker.gr_context import (
        _get_gr_config,
    )

    graph = getattr(worker, "_beam_decode_graph", None)
    if graph is None:
        graph = graph_type(worker, int(_get_gr_config(worker).beam_max_width))
        worker._beam_decode_graph = graph
    width = int(_get_gr_config(worker).beam_max_width) if beam_width is None else beam_width
    return graph.select(batch_size, width)
