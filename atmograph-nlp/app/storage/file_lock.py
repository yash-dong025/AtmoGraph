"""Shared reentrant path locks plus POSIX process locks for local JSON stores.

The lock file is separate from the atomically replaced JSON inode. All store
instances resolving to the same path share a thread lock, and separate local
processes coordinate through ``flock``. This is not a distributed/NFS lock.
"""
from __future__ import annotations

import os
from pathlib import Path
import threading
from types import TracebackType


class _PathLockState:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.local = threading.local()


_REGISTRY_LOCK = threading.Lock()
_PATH_LOCKS: dict[str, _PathLockState] = {}


class PathFileLock:
    """Lock one local storage path across threads, instances, and processes."""

    def __init__(self, path: str | Path, *, error_type: type[Exception] = RuntimeError) -> None:
        self.path = Path(path).resolve()
        self.error_type = error_type
        key = str(self.path)
        with _REGISTRY_LOCK:
            self._state = _PATH_LOCKS.setdefault(key, _PathLockState())

    def __enter__(self) -> PathFileLock:
        state = self._state
        state.lock.acquire()
        depth = getattr(state.local, "depth", 0)
        if depth:
            state.local.depth = depth + 1
            return self
        descriptor = None
        try:
            import fcntl

            self.path.parent.mkdir(parents=True, exist_ok=True)
            lock_path = self.path.with_name(f".{self.path.name}.lock")
            descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            state.local.descriptor = descriptor
            state.local.depth = 1
            return self
        except (OSError, ImportError) as exc:
            if descriptor is not None:
                os.close(descriptor)
            state.lock.release()
            raise self.error_type(
                f"Cannot lock local store '{self.path.name}'; POSIX file locking is required."
            ) from exc

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        state = self._state
        try:
            state.local.depth -= 1
            if not state.local.depth:
                import fcntl

                descriptor = state.local.descriptor
                try:
                    fcntl.flock(descriptor, fcntl.LOCK_UN)
                finally:
                    os.close(descriptor)
                    del state.local.descriptor
        finally:
            state.lock.release()
