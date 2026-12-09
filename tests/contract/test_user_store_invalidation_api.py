# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from typing import cast

import pytest

from vllm_gr.entrypoints.llm import GRLLM
from vllm_gr.v1.distributed.kv_transfer.user_store.protocol import (
    SnapshotKey,
    SnapshotManifest,
)
from vllm_gr.v1.distributed.kv_transfer.user_store.scheduler import UserStoreScheduler
from vllm_gr.v1.engine.core import invalidate_user_kv_snapshot

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.mark.parametrize("inproc", [False, True])  # type: ignore[misc]
def test_offline_invalidation_uses_core_namespace_and_requested_version(inproc: bool) -> None:
    store = UserStoreScheduler()
    key = SnapshotKey("trusted", "salt", "user", "v1", 128, "a" * 64)
    old = SnapshotManifest(key, "old", 128, 128, "layout", (32,), ("b" * 64,))
    newer = replace(old, key=replace(key, history_version="v2"), generation="new")
    foreign = replace(old, key=replace(key, namespace="other"), generation="foreign")
    for manifest in (old, newer, foreign):
        assert store.catalog.commit(manifest, 0)
    core = SimpleNamespace(
        scheduler=SimpleNamespace(
            _gr_user_kv_cache=SimpleNamespace(namespace="trusted"),
            connector=SimpleNamespace(user_store_scheduler=store),
        )
    )
    revoke = partial(invalidate_user_kv_snapshot, core)

    def call_utility(name: str, uid: str, version: str, cache_salt: str | None) -> bool:
        assert name == "invalidate_user_kv_snapshot"
        return cast(bool, revoke(uid, version, cache_salt))

    client = (
        SimpleNamespace(engine_core=SimpleNamespace(invalidate_user_kv_snapshot=revoke))
        if inproc
        else SimpleNamespace(call_utility=call_utility)
    )
    llm = cast(GRLLM, SimpleNamespace(llm_engine=SimpleNamespace(engine_core=client)))
    assert GRLLM.invalidate_user_kv_snapshot(llm, "user", "v1", cache_salt="salt")
    assert not GRLLM.invalidate_user_kv_snapshot(llm, "user", "v1", cache_salt="salt")
    assert store.catalog.lookup(key) is None
    assert store.catalog.lookup(newer.key) is newer
    assert store.catalog.lookup(foreign.key) is foreign


def test_scoped_invalidation_requires_an_enabled_store() -> None:
    core = SimpleNamespace(scheduler=SimpleNamespace())
    with pytest.raises(ValueError, match="requires UserStoreConnector"):
        invalidate_user_kv_snapshot(core, "user", "v1")
