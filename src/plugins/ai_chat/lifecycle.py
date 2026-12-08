from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Coroutine
from typing import Any, Protocol, TypeVar


class LifecycleLogger(Protocol):
    def error(self, message: object, *args: object, **kwargs: object) -> object: ...


TaskFactory = Callable[[], Awaitable[None]]
_TaskResult = TypeVar("_TaskResult")

# Restart a failed worker after a short delay.
_BACKGROUND_RESTART_DELAY_SECONDS = 1.0
# Cap exponential worker restart backoff at one minute.
_MAX_BACKGROUND_RESTART_DELAY_SECONDS = 60.0
# Keep configured restart delay positive to avoid a busy retry loop.
_MIN_BACKGROUND_RESTART_DELAY_SECONDS = 0.01


class BackgroundTaskSupervisor:
    """Owns long-running plugin tasks and gives shutdown one drain point."""

    def __init__(
        self,
        logger: LifecycleLogger,
        *,
        restart_delay_seconds: float = _BACKGROUND_RESTART_DELAY_SECONDS,
        max_restart_delay_seconds: float = _MAX_BACKGROUND_RESTART_DELAY_SECONDS,
    ) -> None:
        self._logger = logger
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._spawned: set[asyncio.Task[object]] = set()
        self._failures: dict[str, str] = {}
        self._retrying: set[str] = set()
        self._stopping = False
        self._restart_delay = max(restart_delay_seconds, _MIN_BACKGROUND_RESTART_DELAY_SECONDS)
        self._max_restart_delay = max(max_restart_delay_seconds, self._restart_delay)

    def start(self, name: str, factory: TaskFactory) -> bool:
        if self._stopping:
            return False
        current = self._tasks.get(name)
        if current is not None and not current.done():
            return False

        self._failures.pop(name, None)
        task = self._create_task(self._run(name, factory), name=f"ai-chat:{name}")
        self._tasks[name] = task
        task.add_done_callback(
            lambda completed, task_name=name: self._on_done(
                task_name,
                completed,
            )
        )
        return True

    def spawn(
        self, name: str, awaitable: Coroutine[Any, Any, object]
    ) -> asyncio.Task[object]:
        """Own a one-shot task until completion and report its failure."""
        if self._stopping:
            awaitable.close()
            raise RuntimeError("Background task supervisor is stopped")
        task = self._create_task(awaitable, name=f"ai-chat:{name}")
        self._spawned.add(task)
        task.add_done_callback(lambda completed: self._on_spawn_done(name, completed))
        return task

    @staticmethod
    def _create_task(coro: Coroutine[Any, Any, _TaskResult], *, name: str) -> asyncio.Task[_TaskResult]:
        return asyncio.create_task(coro, name=name)  # noqa: TID251  # sole approved asyncio task-creation entry: the lifecycle supervisor

    def running(self) -> tuple[str, ...]:
        return tuple(
            name
            for name, task in self._tasks.items()
            if not task.done() and name not in self._retrying
        )

    def failures(self) -> dict[str, str]:
        return dict(self._failures)

    async def stop_all(self) -> int:
        self._stopping = True
        active: list[asyncio.Task[Any]] = [
            task for task in self._tasks.values() if not task.done()
        ]
        active.extend(task for task in self._spawned if not task.done())
        for task in active:
            task.cancel()
        if active:
            await asyncio.gather(*active, return_exceptions=True)
        self._tasks.clear()
        self._spawned.clear()
        self._retrying.clear()
        return len(active)

    async def _run(self, name: str, factory: TaskFactory) -> None:
        delay = self._restart_delay
        loop = asyncio.get_running_loop()
        try:
            while not self._stopping:
                started_at = loop.time()
                try:
                    await factory()
                    raise RuntimeError("long-running worker returned unexpectedly")
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001  # report worker failure and restart the supervised long-running loop
                    if loop.time() - started_at >= self._max_restart_delay:
                        delay = self._restart_delay
                    self._failures[name] = str(exc)
                    self._retrying.add(name)
                    self._logger.error(
                        f"Background task {name!r} stopped unexpectedly: {exc}; "
                        f"restarting in {delay:g}s."
                    )
                    await asyncio.sleep(delay)
                    self._retrying.discard(name)
                    delay = min(delay * 2, self._max_restart_delay)
        finally:
            self._retrying.discard(name)

    def _on_spawn_done(self, name: str, task: asyncio.Task[object]) -> None:
        self._spawned.discard(task)
        if task.cancelled():
            return
        failure = task.exception()
        if failure is not None:
            self._logger.error(f"Background task {name!r} failed: {failure}")

    def _on_done(self, name: str, task: asyncio.Task[None]) -> None:
        owns_slot = self._tasks.get(name) is task
        if owns_slot:
            self._tasks.pop(name, None)
        if task.cancelled():
            return
        try:
            failure = task.exception()
        except asyncio.CancelledError:
            return
        if failure is not None and owns_slot:
            self._failures[name] = str(failure)
            self._logger.error(
                f"Background task {name!r} stopped unexpectedly: {failure}"
            )
