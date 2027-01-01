# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CUDA Beam routing shared by admission and worker dispatch."""

from typing import Any


def uses_dynamic_beam(params: Any) -> bool:
    """Only search geometry requires dynamic state; output limits do not."""
    widths = params.dynamic_beam_widths
    return getattr(params, "per_parent_beam_widths", None) is not None or (
        widths is not None and any(w != params.beam_width for w in widths)
    )
