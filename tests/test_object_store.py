from concurrent.futures import ThreadPoolExecutor
import gzip
import os

import pytest

from carina import common as sec
from carina.object_store import ObjectStoreError, SharedObjectStore


def test_store_writes_one_deterministic_object_for_repeated_payload(tmp_path):
    store = SharedObjectStore(tmp_path / "shared")
    raw = b"exact source payload"

    first = store.put(raw)
    second = store.put(raw)

    assert first == second
    assert store.read(first.source_sha256) == raw
    assert store.verify(first)["bytes"] == len(raw)
    assert len(list((tmp_path / "shared" / "objects").rglob("*.gz"))) == 1
    assert store.path(first.source_sha256).stat().st_nlink == 1


def test_concurrent_writers_cannot_create_conflicting_objects(tmp_path):
    store = SharedObjectStore(tmp_path / "shared")
    raw = b"one immutable payload" * 100

    with ThreadPoolExecutor(max_workers=8) as pool:
        references = list(pool.map(store.put, [raw] * 32))

    assert len({item.source_sha256 for item in references}) == 1
    assert len(list((tmp_path / "shared" / "objects").rglob("*.gz"))) == 1
    store.verify(references[0])


def test_import_legacy_preserves_source_and_deduplicates(tmp_path):
    raw = b"retained historical source"
    legacy = tmp_path / "run" / "objects" / "payload.json.gz"
    legacy.parent.mkdir(parents=True)
    legacy.write_bytes(gzip.compress(raw, mtime=0))
    before = legacy.read_bytes()
    store = SharedObjectStore(tmp_path / "shared")

    reference = store.import_legacy(legacy, sec.digest(raw))

    assert legacy.read_bytes() == before
    assert os.stat(legacy).st_ino != os.stat(store.path(reference.source_sha256)).st_ino
    assert store.read(reference.source_sha256) == raw


def test_tampering_and_wrong_legacy_identity_fail_closed(tmp_path):
    store = SharedObjectStore(tmp_path / "shared")
    reference = store.put(b"original")
    store.path(reference.source_sha256).write_bytes(gzip.compress(b"changed", mtime=0))
    with pytest.raises(ObjectStoreError, match="hash mismatch"):
        store.read(reference.source_sha256)

    legacy = tmp_path / "legacy.gz"
    legacy.write_bytes(gzip.compress(b"payload", mtime=0))
    with pytest.raises(ObjectStoreError, match="hash mismatch"):
        store.import_legacy(legacy, "0" * 64)


def test_symlink_store_and_legacy_paths_are_rejected(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    linked = tmp_path / "linked"
    linked.symlink_to(real, target_is_directory=True)
    with pytest.raises(ObjectStoreError, match="symlink"):
        SharedObjectStore(linked).put(b"payload")

    legacy = tmp_path / "legacy.gz"
    legacy.write_bytes(gzip.compress(b"payload", mtime=0))
    alias = tmp_path / "alias.gz"
    alias.symlink_to(legacy)
    with pytest.raises(ObjectStoreError, match="symlink"):
        SharedObjectStore(tmp_path / "shared").import_legacy(
            alias, sec.digest(b"payload")
        )
