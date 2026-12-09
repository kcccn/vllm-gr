# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from __future__ import annotations

import json
import sys
from dataclasses import replace
from hashlib import sha256
from threading import Event
from types import ModuleType
from typing import TYPE_CHECKING

import pytest

from tests.helpers import onerec_npu
from vllm_gr.v1.distributed.kv_transfer.user_store.backends import mooncake_store
from vllm_gr.v1.distributed.kv_transfer.user_store.backends.local_host import (
    LocalHostSnapshotStore,
)
from vllm_gr.v1.distributed.kv_transfer.user_store.backends.mooncake_store import (
    MooncakeSnapshotStore,
)
from vllm_gr.v1.distributed.kv_transfer.user_store.protocol import (
    SnapshotKey,
    SnapshotManifest,
)
from vllm_gr.v1.distributed.kv_transfer.user_store.store import (
    SnapshotCatalog,
    SnapshotStoreError,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def _manifest(generation: str) -> SnapshotManifest:
    digest = sha256(b"history").hexdigest()
    return SnapshotManifest(
        key=SnapshotKey("test", None, "user", "v1", 4, digest),
        generation=generation,
        num_tokens=4,
        block_size=2,
        layout_id="layout",
        sizes=(7,),
        digests=(digest,),
    )


def test_catalog_unknown_invalidation_does_not_allocate_fences() -> None:
    catalog = SnapshotCatalog()
    version = _manifest("first").key.version_key
    for index in range(32):
        unknown = replace(version, history_version=f"unknown-{index}")
        assert catalog.invalidate(unknown) is None
    assert not catalog._epochs


def test_catalog_invalidation_rejects_unpublished_generation() -> None:
    catalog = SnapshotCatalog()
    first = _manifest("first")
    version = first.key.version_key
    initial_epoch = catalog.epoch(version)
    assert catalog.invalidate(version, fence_pending_save=True) is None
    assert not catalog.commit(first, initial_epoch)
    assert catalog.lookup(first.key) is None

    second = replace(first, generation="second")
    assert catalog.commit(second, catalog.epoch(version))
    assert catalog.lookup(second.key) is second
    assert not catalog.commit(first, initial_epoch)
    assert catalog.invalidate(version) is second
    assert catalog.lookup(second.key) is None


def test_catalog_revokes_one_version_and_keeps_its_history_binding() -> None:
    catalog = SnapshotCatalog()
    first = _manifest("first")
    version = first.key.version_key
    second = replace(first, key=replace(first.key, history_version="v2"), generation="second")
    other_salt = replace(first, key=replace(first.key, cache_salt="other"), generation="salted")
    conflicting = replace(
        first,
        key=replace(first.key, history_digest=sha256(b"different").hexdigest()),
        generation="conflict",
    )
    for manifest in (first, second, other_salt):
        assert catalog.commit(manifest, catalog.epoch(manifest.key.version_key))
    assert conflicting.key.version_key == version
    assert not catalog.matches_history(conflicting.key)
    assert not catalog.commit(conflicting, catalog.epoch(version))
    assert catalog.lookup(conflicting.key) is None

    assert catalog.invalidate(version) is first
    assert catalog.lookup(first.key) is None
    assert catalog.lookup(second.key) is second
    assert catalog.lookup(other_salt.key) is other_salt
    assert not catalog.commit(conflicting, catalog.epoch(version))
    assert catalog.commit(replace(first, generation="refilled"), catalog.epoch(version))


def test_catalog_reset_clears_fences_and_preserves_history_binding() -> None:
    catalog = SnapshotCatalog()
    published = _manifest("published")
    version = published.key.version_key
    pending = replace(
        published, key=replace(published.key, history_version="pending"), generation="pending"
    )
    pending_epoch = catalog.epoch(pending.key.version_key)
    assert catalog.commit(published, catalog.epoch(version))
    assert catalog.invalidate(pending.key.version_key, fence_pending_save=True) is None

    assert catalog.clear() == ("published",)
    assert not catalog._epochs
    assert not catalog.commit(pending, pending_epoch)
    assert catalog.lookup(published.key) is None
    conflicting = replace(published.key, history_digest=sha256(b"different").hexdigest())
    assert not catalog.matches_history(conflicting)
    assert catalog.commit(replace(published, generation="refilled"), catalog.epoch(version))


def test_local_store_capacity_preserves_committed_payloads() -> None:
    store = LocalHostSnapshotStore(4)
    store.batch_put("first", (b"a", b"bc"))
    with pytest.raises(SnapshotStoreError, match="capacity"):
        store.batch_put("second", (b"de",))
    assert store.batch_get("first", (1, 2)) == (b"a", b"bc")
    with pytest.raises(SnapshotStoreError, match="missing"):
        store.batch_get("second", (2,))
    with pytest.raises(SnapshotStoreError, match="sizes"):
        store.batch_get("first", (2, 1))

    store.discard("first")
    store.batch_put("second", (b"de",))
    assert store.batch_get("second", (2,)) == (b"de",)
    store.close()
    with pytest.raises(SnapshotStoreError, match="missing"):
        store.batch_get("second", (2,))


class _FakeMooncakeClient:
    def __init__(self) -> None:
        self.setup_args: tuple[object, ...] = ()
        self.objects: dict[str, bytes] = {}
        self.remove_statuses: dict[str, int] = {}
        self.remove_calls: list[str] = []
        self.remove_attempted = Event()
        self.fail_put = False
        self.closed = False

    def setup(self, *args: object, **kwargs: object) -> int:
        self.setup_args = args
        return 0

    def put(self, key: str, payload: bytes) -> int:
        if self.fail_put and payload == b"fail":
            return -1
        self.objects[key] = payload
        return 0

    def get(self, key: str) -> bytes:
        return self.objects.get(key, b"")

    def remove(self, key: str, force: bool) -> int:
        assert not force
        self.remove_calls.append(key)
        status = self.remove_statuses.get(key)
        if status is None:
            status = 0 if self.objects.pop(key, None) is not None else -704
        self.remove_attempted.set()
        return status

    def close(self) -> int:
        self.closed = True
        return 0


@pytest.fixture  # type: ignore[misc]
def mooncake_client(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[_FakeMooncakeClient, Path]:
    client = _FakeMooncakeClient()
    sdk = ModuleType("mooncake.store")
    sdk.MooncakeDistributedStore = lambda: client  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mooncake", ModuleType("mooncake"))
    monkeypatch.setitem(sys.modules, "mooncake.store", sdk)
    config = tmp_path / "store.json"
    config.write_text(
        json.dumps(
            {
                "local_hostname": "127.0.0.1",
                "metadata_server": "P2PHANDSHAKE",
                "master_server_address": "127.0.0.1:50051",
                "global_segment_size": "2MB",
                "local_buffer_size": "1MB",
                "protocol": "tcp",
                "kv_lease_ttl_ms": 11000,
            }
        ),
        encoding="utf-8",
    )
    return client, config


def test_mooncake_short_read_and_partial_put_are_rejected(
    mooncake_client: tuple[_FakeMooncakeClient, Path],
) -> None:
    client, config = mooncake_client
    store = MooncakeSnapshotStore(str(config))
    assert client.setup_args[2:4] == (2 * 1024**2, 1024**2)
    store.batch_put("ready", (b"abc", b"def"))
    previous = client.objects.copy()
    assert store.batch_get("ready", (3, 3)) == (b"abc", b"def")
    with pytest.raises(SnapshotStoreError, match="wrong size"):
        store.batch_get("ready", (3, 4))

    client.fail_put = True
    with pytest.raises(SnapshotStoreError, match="object 1"):
        store.batch_put("partial", (b"wrote", b"fail"))
    assert client.objects == previous
    store.close()
    assert client.closed
    assert not client.objects


def test_mooncake_discard_waits_for_lease_without_another_step(
    mooncake_client: tuple[_FakeMooncakeClient, Path],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    client, config = mooncake_client
    now = [100.0]
    monkeypatch.setattr(mooncake_store, "monotonic", lambda: now[0])
    caplog.set_level("INFO", logger=mooncake_store.logger.name)

    store = MooncakeSnapshotStore(str(config))
    try:
        store.batch_put("lease", (b"abc", b"def"))
        leased_key, other_key = client.objects
        client.remove_statuses[leased_key] = -706
        assert not store.discard("lease")
        assert client.remove_calls == [leased_key, other_key]
        assert client.objects == {leased_key: b"abc"}
        assert "status=-706 retry_in_ms=11100" in caplog.text

        now[0] = 111.0
        assert not store.discard("lease")
        assert client.remove_calls == [leased_key, other_key]
        with store._retry_condition:
            now[0] = 111.2
            del client.remove_statuses[leased_key]
            client.remove_attempted.clear()
            store._retry_condition.notify()
        assert client.remove_attempted.wait(timeout=2)
        with store._lock:
            assert not client.objects
            assert "lease" not in store._objects
        assert client.remove_calls == [leased_key, other_key, leased_key]
        assert "discard completed generation=lease" in caplog.text
    finally:
        store.close()


@pytest.mark.parametrize(  # type: ignore[misc]
    ("after_wait", "passes"),
    [
        (None, True),
        ({"older", "v2"}, True),
        ({"older", "v1", "v2"}, False),
        ({"older"}, False),
    ],
    ids=["already-absent", "lease-expires", "v1-remains", "v2-disappears"],
)
def test_mooncake_e2e_generation_cleanup(
    after_wait: set[str] | None, passes: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    observations = [{"older", "v2"}]
    if after_wait is not None:
        observations[0].add("v1")
        observations.append(after_wait)
    generations = iter(observations)
    sleeps: list[float] = []
    monkeypatch.setattr(onerec_npu, "sleep", sleeps.append)

    def assert_cleanup() -> None:
        onerec_npu.assert_mooncake_generation_cleanup(
            lambda: next(generations), {"older"}, {"v1"}, 100
        )

    if passes:
        assert_cleanup()
    else:
        with pytest.raises(AssertionError, match="deleting v1 while retaining v2"):
            assert_cleanup()
    assert sleeps == ([] if after_wait is None else [2.1])
    assert next(generations, None) is None


def test_mooncake_discard_reports_error_code_and_accepts_missing_object(
    mooncake_client: tuple[_FakeMooncakeClient, Path],
) -> None:
    client, config = mooncake_client
    store = MooncakeSnapshotStore(str(config))
    try:
        store.batch_put("rpc", (b"abc",))
        (key,) = client.objects
        client.remove_statuses[key] = -901
        with pytest.raises(SnapshotStoreError, match="-901"):
            store.discard("rpc")
        assert store._objects["rpc"] == (key,)
        del client.remove_statuses[key]
        del client.objects[key]
        assert store.discard("rpc")
        assert not store._objects
        assert store._retry_thread is None
    finally:
        store.close()


def test_mooncake_discard_stops_after_two_delayed_attempts(
    mooncake_client: tuple[_FakeMooncakeClient, Path],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    client, config = mooncake_client
    now = [100.0]
    monkeypatch.setattr(mooncake_store, "monotonic", lambda: now[0])
    store = MooncakeSnapshotStore(str(config))
    try:
        store.batch_put("renewed-lease", (b"abc",))
        (key,) = client.objects
        client.remove_statuses[key] = -706
        assert not store.discard("renewed-lease")
        worker = store._retry_thread
        assert worker is not None

        for step in (111.2, 122.4):
            with store._retry_condition:
                now[0] = step
                client.remove_attempted.clear()
                store._retry_condition.notify()
            assert client.remove_attempted.wait(timeout=2)
        worker.join(timeout=2)
        assert not worker.is_alive()
        assert client.remove_calls == [key] * 3
        assert "delayed discard failed" in caplog.text
        assert "-706" in caplog.text
        # An exhausted generation must retain its handle for shutdown cleanup.
        assert store._objects["renewed-lease"] == (key,)
        del client.remove_statuses[key]
    finally:
        store.close()


def test_mooncake_close_cancels_pending_timer_before_sdk_close(
    mooncake_client: tuple[_FakeMooncakeClient, Path],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    client, config = mooncake_client
    monkeypatch.setattr(mooncake_store, "monotonic", lambda: 100.0)
    store = MooncakeSnapshotStore(str(config))
    store.batch_put("lease", (b"abc",))
    (key,) = client.objects
    client.remove_statuses[key] = -706
    assert not store.discard("lease")
    worker = store._retry_thread
    assert worker is not None

    store.close()
    worker.join(timeout=2)
    assert not worker.is_alive()
    assert client.closed
    assert client.remove_calls == [key]
    assert "discard still pending at shutdown generation=lease" in caplog.text
