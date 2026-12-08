from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import time
from collections.abc import Iterator


# Bound how long a process waits to acquire an instance file lock.
FILE_LOCK_TIMEOUT_SECONDS = 10.0
# Avoid busy-spinning while another process owns the file lock.
FILE_LOCK_RETRY_INTERVAL_SECONDS = 0.05


@contextmanager
def file_lock(path: Path, timeout: float = FILE_LOCK_TIMEOUT_SECONDS) -> Iterator[None]:
    if path.is_symlink():
        raise ValueError("Refusing a symlinked instance lock")
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(descriptor, "r+b", buffering=0) as stream:
        if os.fstat(stream.fileno()).st_size == 0:
            stream.write(b"\0")
        deadline = time.monotonic() + timeout
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except (BlockingIOError, OSError):
                if time.monotonic() >= deadline:
                    raise TimeoutError("Another process is changing this instance") from None
                time.sleep(FILE_LOCK_RETRY_INTERVAL_SECONDS)
        try:
            yield
        finally:
            if os.name == "nt":
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_UN)
