"""Cancellation-safe host locks shared by VM provisioning, IO and maintenance."""

import asyncio
from contextlib import asynccontextmanager
import os
import stat

from src.local_runtime.files import file_lock


# Bound acquisition while a host VM operation owns its coordination lock.
HOST_VM_LOCK_TIMEOUT_SECONDS = 10


async def _journal(method, *args, **kwargs):
    worker = asyncio.create_task(asyncio.to_thread(method, *args, **kwargs))  # noqa: TID251  # _journal shields and drains the thread work on cancellation
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        while not worker.done():
            try:
                await asyncio.shield(worker)
            except asyncio.CancelledError:
                continue
        worker.result()
        raise


@asynccontextmanager
async def host_lock(path, *, timeout=HOST_VM_LOCK_TIMEOUT_SECONDS):  # noqa: ASYNC109  # file-lock acquisition is timed and cancellation-drained
    # The parent is private to the runtime. Reject special files before opening.
    try:
        info = path.lstat()
    except FileNotFoundError:
        pass
    else:
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                or info.st_nlink != 1 or info.st_mode & 0o077):
            raise ValueError("Unsafe VM operation lock")
    context = file_lock(path, timeout=timeout)
    entering = asyncio.create_task(asyncio.to_thread(context.__enter__))  # noqa: TID251  # _locked awaits the shielded lock acquisition before releasing ownership
    try:
        await asyncio.shield(entering)
    except asyncio.CancelledError:
        while not entering.done():
            try:
                await asyncio.shield(entering)
            except asyncio.CancelledError:
                continue
        if entering.exception() is None:
            await _journal(context.__exit__, None, None, None)
        raise
    try:
        yield
    finally:
        await _journal(context.__exit__, None, None, None)
