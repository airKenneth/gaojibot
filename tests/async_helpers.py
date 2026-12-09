"""Small bounded helpers for waiting on external test state without busy loops."""

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from typing import Any


async def wait_until[T](
    condition: Callable[[], T | Awaitable[T]], *, timeout: float, interval: float = 0.01
) -> T:
    """Return the first truthy condition result or raise TimeoutError."""
    async with asyncio.timeout(timeout):
        while True:
            result: Any = condition()
            if inspect.isawaitable(result):
                result = await result
            if result:
                return result
            await asyncio.sleep(interval)
