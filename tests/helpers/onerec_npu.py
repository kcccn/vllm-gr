# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="no-untyped-call,no-any-return"
"""OneRec prompts, constraint artifacts and public-output checks for NPU E2E tests."""

from __future__ import annotations

import math
from collections.abc import Callable
from itertools import product
from pathlib import Path
from time import sleep
from typing import Any, cast

import pytest

from tests.helpers.paths import TESTS_DIR

BEAM_WIDTH = 8
BEGIN_TOKEN = "<|sid_begin|>"
END_TOKEN = "<|sid_end|>"


def assert_mooncake_generation_cleanup(
    get_generations: Callable[[], set[str]],
    before_v1: set[str],
    v1_generations: set[str],
    lease_ms: int,
) -> None:
    remaining = get_generations()
    v2_generations = remaining - before_v1 - v1_generations
    assert len(v2_generations) == 1, "expected a single retained Mooncake v2 generation"
    if not v1_generations.isdisjoint(remaining):
        # Allow independent cleanup to finish without sending EngineCore work.
        sleep(lease_ms / 1000 + 2)
        remaining = get_generations()
    assert v1_generations.isdisjoint(remaining) and v2_generations <= remaining, (
        "Mooncake must finish deleting v1 while retaining v2"
    )


def prompt_tokens(tokenizer: Any, length: int) -> list[int]:
    source_path = TESTS_DIR / "resources/single_one_rec_prompt.txt"
    source = tokenizer.encode(source_path.read_text(), add_special_tokens=False)
    newline = tokenizer.encode("\n", add_special_tokens=False)
    assert len(newline) == 1
    if len(source) >= length:
        return [int(token) for token in source[-length:]]
    return [int(newline[0])] * (length - len(source)) + [int(token) for token in source]


def build_constraint_artifact(
    model: str,
    artifact: Path,
    *,
    beam_width: int = BEAM_WIDTH,
) -> tuple[Any, str, str, set[tuple[int, int, int]]]:
    from transformers import AutoConfig, AutoTokenizer

    from vllm_gr.constraints.artifact import save_constraint_table_artifact
    from vllm_gr.constraints.artifact_compiler import ConstraintTableArtifactCompiler
    from vllm_gr.constraints.json_compiler import compile_relations_json
    from vllm_gr.constraints.tokenizer_digest import compute_tokenizer_digest

    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    vocab_size = AutoConfig.from_pretrained(model, trust_remote_code=True).vocab_size
    triples = [
        [f"<s_a_{a}>", f"<s_b_{b}>", f"<s_c_{c}>"]
        for a, b, c in product(range(beam_width), range(4), range(4))
    ]
    tokenizer_digest = compute_tokenizer_digest(tokenizer)
    table = ConstraintTableArtifactCompiler(
        tokenizer,
        vocab_size,
        tokenizer_digest=tokenizer_digest,
    ).compile(compile_relations_json(triples))
    digest = save_constraint_table_artifact(table, artifact)
    legal = {
        tuple(int(token) for token in tokenizer.convert_tokens_to_ids(triple)) for triple in triples
    }
    return (
        tokenizer,
        cast(str, digest),
        cast(str, tokenizer_digest),
        cast(set[tuple[int, int, int]], legal),
    )


def assert_public_outputs(
    tokenizer: Any,
    prompts: list[list[int]],
    outputs: list[Any],
    legal: set[tuple[int, int, int]],
    steps: int,
) -> None:
    begin = int(tokenizer.convert_tokens_to_ids(BEGIN_TOKEN))
    end = int(tokenizer.convert_tokens_to_ids(END_TOKEN))
    legal_prefixes = {tokens[:steps] for tokens in legal}

    assert len(outputs) == len(prompts)
    for prompt, output in zip(prompts, outputs, strict=True):
        assert len(output.sequences) == BEAM_WIDTH
        scores = []
        generated = []
        for sequence in output.sequences:
            tokens = [int(token) for token in sequence.tokens]
            assert tokens[: len(prompt)] == prompt
            suffix = tokens[len(prompt) :]
            assert suffix[0] == begin and suffix[-1] == end
            assert len(suffix) == steps + 2
            semantic = tuple(suffix[1:-1])
            assert semantic in legal_prefixes, (
                f"illegal N={steps} prefix ids={semantic}, "
                f"tokens={tokenizer.convert_ids_to_tokens(list(semantic))}"
            )
            assert sequence.finish_reason == "length"
            assert sequence.stop_reason is None
            assert math.isfinite(sequence.cum_logprob)
            scores.append(float(sequence.cum_logprob))
            generated.append(semantic)
        assert all(left >= right for left, right in zip(scores, scores[1:]))
        assert len(set(generated)) == BEAM_WIDTH


def assert_batch_equal(reference: list[Any], candidate: list[Any], label: str) -> None:
    for row, (left, right) in enumerate(zip(reference, candidate, strict=True)):
        assert [list(seq.tokens) for seq in right.sequences] == [
            list(seq.tokens) for seq in left.sequences
        ], f"{label}: ordered tokens differ, request={row}"
        assert [float(seq.cum_logprob) for seq in right.sequences] == pytest.approx(
            [float(seq.cum_logprob) for seq in left.sequences], abs=1e-4, rel=1e-5
        ), f"{label}: scores differ, request={row}"
