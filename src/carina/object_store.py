"""Immutable shared content-addressed storage for captured source payloads.

The caller owns the store root and all receipt, vintage, and lineage metadata.
This module stores one deterministic-gzip object for each exact uncompressed
payload. It deliberately does not create hard links or symbolic links, and it
does not remove legacy run-local objects.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import fcntl
import gzip
import os
from pathlib import Path
import tempfile

from carina import common as sec


SCHEMA = "carina-shared-object-reference-1.0"
OBJECT_PREFIX = Path("objects/sha256")


class ObjectStoreError(ValueError):
    """An object path, payload, or integrity check failed."""


@dataclass(frozen=True)
class ObjectReference:
    schema: str
    source_sha256: str
    object_path: str
    bytes: int
    compressed_bytes: int
    compression: str = "gzip-mtime-0-level-6"

    def to_dict(self) -> dict[str, str | int]:
        return asdict(self)


def object_relative(sha256: str) -> Path:
    sec.identity(sha256)
    return OBJECT_PREFIX / sha256[:2] / f"{sha256}.gz"


def _reject_symlinks(path: Path, boundary: Path) -> None:
    absolute = path.absolute()
    root = boundary.absolute()
    if not absolute.is_relative_to(root):
        raise ObjectStoreError("Object path escapes the shared store")
    current = root
    if current.is_symlink():
        raise ObjectStoreError("Shared object store root is a symlink")
    for part in absolute.relative_to(root).parts:
        current /= part
        if current.is_symlink():
            raise ObjectStoreError("Shared object path contains a symlink")


class SharedObjectStore:
    """Write and verify exact source payloads under one caller-provided root."""

    def __init__(
        self, root: Path, *, legacy_objects: Mapping[str, Path] | None = None
    ):
        self.root = Path(root).absolute()
        self.legacy_objects = {}
        for digest, path in (legacy_objects or {}).items():
            sec.identity(digest)
            legacy_path = Path(path)
            if not legacy_path.is_absolute():
                raise ObjectStoreError("Legacy object path must be absolute")
            self._reject_symlink_path(legacy_path)
            self.legacy_objects[digest] = legacy_path

    @staticmethod
    def _reject_symlink_path(path: Path) -> None:
        current = Path(path.anchor)
        for part in path.parts[1:]:
            current /= part
            if current.is_symlink():
                raise ObjectStoreError("Object path contains a symlink")

    def _legacy_path(self, sha256: str) -> Path | None:
        path = self.legacy_objects.get(sha256)
        if path is None:
            return None
        self._reject_symlink_path(path)
        if not path.is_file():
            raise ObjectStoreError("Mapped legacy object is missing")
        return path

    def path(self, sha256: str) -> Path:
        target = self.root / object_relative(sha256)
        _reject_symlinks(target, self.root)
        return target

    def _lock(self):
        self.root.mkdir(parents=True, exist_ok=True)
        _reject_symlinks(self.root, self.root)
        lock = self.root / ".object-store.lock"
        _reject_symlinks(lock, self.root)
        stream = lock.open("a+b")
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        return stream

    def put(self, raw: bytes) -> ObjectReference:
        if not isinstance(raw, bytes):
            raise ObjectStoreError("Shared objects must be exact bytes")
        sha256 = sec.digest(raw)
        target = self.path(sha256)
        compressed = gzip.compress(raw, compresslevel=6, mtime=0)
        if not target.exists() and self._legacy_path(sha256) is not None:
            legacy_compressed = self.read_compressed(sha256)
            if gzip.decompress(legacy_compressed) != raw:
                raise ObjectStoreError("Legacy content-addressed object mismatch")
            return ObjectReference(
                schema=SCHEMA,
                source_sha256=sha256,
                object_path=object_relative(sha256).as_posix(),
                bytes=len(raw),
                compressed_bytes=len(legacy_compressed),
            )
        lock = self._lock()
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            _reject_symlinks(target, self.root)
            if target.exists():
                try:
                    existing = gzip.decompress(target.read_bytes())
                except (gzip.BadGzipFile, EOFError, OSError) as exc:
                    raise ObjectStoreError("Shared object is not valid gzip") from exc
                if sec.digest(existing) != sha256 or existing != raw:
                    raise ObjectStoreError("Shared content-addressed object collision")
            else:
                with tempfile.NamedTemporaryFile(
                    dir=target.parent, prefix=".object-", delete=False
                ) as stream:
                    temporary = Path(stream.name)
                    stream.write(compressed)
                try:
                    os.replace(temporary, target)
                finally:
                    temporary.unlink(missing_ok=True)
            stored_bytes = target.stat().st_size
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()
        return ObjectReference(
            schema=SCHEMA,
            source_sha256=sha256,
            object_path=object_relative(sha256).as_posix(),
            bytes=len(raw),
            compressed_bytes=stored_bytes,
        )

    def read(self, sha256: str) -> bytes:
        compressed = self.read_compressed(sha256)
        try:
            raw = gzip.decompress(compressed)
        except (gzip.BadGzipFile, EOFError, OSError) as exc:
            raise ObjectStoreError("Shared object is not valid gzip") from exc
        if sec.digest(raw) != sha256:
            raise ObjectStoreError("Shared object hash mismatch")
        return raw

    def read_compressed(self, sha256: str) -> bytes:
        canonical = self.path(sha256)
        if canonical.exists():
            return canonical.read_bytes()
        legacy = self._legacy_path(sha256)
        if legacy is None:
            raise ObjectStoreError("Shared object is missing")
        try:
            compressed = legacy.read_bytes()
            raw = gzip.decompress(compressed)
        except (gzip.BadGzipFile, EOFError, OSError) as exc:
            raise ObjectStoreError("Mapped legacy object is unavailable or invalid") from exc
        if sec.digest(raw) != sha256:
            raise ObjectStoreError("Mapped legacy object hash mismatch")
        return compressed

    def verify(self, reference: ObjectReference | dict) -> dict[str, int | str]:
        value = reference.to_dict() if isinstance(reference, ObjectReference) else reference
        if value.get("schema") != SCHEMA:
            raise ObjectStoreError("Unexpected shared object reference schema")
        sha256 = str(value.get("source_sha256", ""))
        expected_path = object_relative(sha256).as_posix()
        if value.get("object_path") != expected_path:
            raise ObjectStoreError("Shared object path does not match its hash")
        raw = self.read(sha256)
        stored = len(self.read_compressed(sha256))
        if len(raw) != int(value.get("bytes", -1)) or stored != int(
            value.get("compressed_bytes", -1)
        ):
            raise ObjectStoreError("Shared object size mismatch")
        return {
            "source_sha256": sha256,
            "bytes": len(raw),
            "compressed_bytes": stored,
        }

    def import_legacy(self, path: Path, expected_sha256: str) -> ObjectReference:
        """Copy verified legacy gzip bytes into the store; never alter the source."""
        legacy = Path(path)
        if legacy.is_symlink():
            raise ObjectStoreError("Legacy object must not be a symlink")
        try:
            raw = gzip.decompress(legacy.read_bytes())
        except (FileNotFoundError, gzip.BadGzipFile, EOFError, OSError) as exc:
            raise ObjectStoreError("Legacy object is unavailable or invalid") from exc
        if sec.digest(raw) != expected_sha256:
            raise ObjectStoreError("Legacy object hash mismatch")
        return self.put(raw)
