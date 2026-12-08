from __future__ import annotations

import asyncio
import inspect
import os
import socket
import uuid
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Protocol, TypeAlias

from ..storage.jobs import DurableJob, DurableJobStore
from ..execution_control import RouteAuthorityLost
from ..llm_gateway import LLMError, classify_llm_failure


DurableJobHandler: TypeAlias = Callable[
    [DurableJob],
    Awaitable[Mapping[str, Any] | None] | Mapping[str, Any] | None,
]
DurableJobCompensator: TypeAlias = Callable[
    [DurableJob, str],
    Awaitable[None] | None,
]


# Delay a deferred job before its next claim when a handler supplies no override.
_DEFAULT_JOB_DEFERRED_RETRY_DELAY_SECONDS = 15
# Keep lease heartbeats frequent enough to notice fencing loss quickly.
_DURABLE_JOB_MIN_HEARTBEAT_INTERVAL_SECONDS = 1.0
# Avoid unnecessary database writes from excessively frequent lease heartbeats.
_DURABLE_JOB_MAX_HEARTBEAT_INTERVAL_SECONDS = 2.0


class JobDeferred(Exception):
    def __init__(self, reason: str, delay_seconds: int = _DEFAULT_JOB_DEFERRED_RETRY_DELAY_SECONDS):
        super().__init__(reason)
        self.delay_seconds = delay_seconds


# Check the durable store periodically for newly claimable work.
_DURABLE_JOB_POLL_INTERVAL_SECONDS = 2.0
# Cap retry backoff after durable-queue claim failures.
_DURABLE_JOB_MAX_RETRY_DELAY_SECONDS = 60.0
# Keep the idle wait positive when the next claim is due immediately.
_DURABLE_JOB_MIN_IDLE_SLEEP_SECONDS = 0.1
# Requeue immediately when cancellation releases a durable-job lease.
_IMMEDIATE_WORKER_STOP_DEFER_DELAY_SECONDS = 0


class WorkerLogger(Protocol):
    def error(self, message: object, *args: object, **kwargs: object) -> object: ...

    def warning(self, message: object, *args: object, **kwargs: object) -> object: ...

    def info(self, message: object, *args: object, **kwargs: object) -> object: ...


class DurableJobWorker:
    def __init__(
        self,
        store: DurableJobStore,
        *,
        logger: WorkerLogger,
        poll_seconds: float = _DURABLE_JOB_POLL_INTERVAL_SECONDS,
        concurrency: int = 2,
        worker_id: str | None = None,
        per_scope_limit: int | None = None,
        database_calls: Callable[..., Awaitable[Any]] | None = None,
        source_context: Callable[..., Any] | None = None,
    ) -> None:
        self.store = store
        self.logger = logger
        self.poll_seconds = max(float(poll_seconds), 0.1)
        self.concurrency = min(max(int(concurrency), 1), 32)
        self.per_scope_limit = per_scope_limit
        # Account-scoped runtimes may need to drain non-cancellable database
        # threads before releasing their outer lease. Existing workers retain
        # their original scheduling unless they explicitly supply that boundary.
        self._database_calls = database_calls or asyncio.to_thread
        self.source_context = source_context
        self.worker_id = worker_id or (
            f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"
        )
        self._handlers: dict[str, DurableJobHandler] = {}
        self._timeouts: dict[str, float] = {}
        self._compensators: dict[str, DurableJobCompensator] = {}
        self._running: dict[int, asyncio.Task[Mapping[str, Any] | None]] = {}

    def register(
        self,
        kind: str,
        handler: DurableJobHandler,
        *,
        timeout_seconds: float | None = None,
        compensator: DurableJobCompensator | None = None,
    ) -> None:
        clean_kind = " ".join(str(kind).split())
        if not clean_kind:
            raise ValueError("job handler kind must not be empty")
        if clean_kind in self._handlers:
            raise ValueError(f"job handler already registered: {clean_kind}")
        self._handlers[clean_kind] = handler
        if timeout_seconds is not None:
            self._timeouts[clean_kind] = max(float(timeout_seconds), 0.1)
        if compensator is not None:
            self._compensators[clean_kind] = compensator

    @property
    def registered_kinds(self) -> tuple[str, ...]:
        return tuple(sorted(self._handlers))

    async def run_once(self) -> int:
        jobs = await self._database_calls(
            self.store.claim_due,
            self.worker_id,
            limit=self.concurrency,
            kinds=self.registered_kinds,
            per_scope_limit=self.per_scope_limit,
        )
        if not jobs:
            return 0
        await asyncio.gather(*(self._execute(job) for job in jobs))
        return len(jobs)

    async def run_forever(self) -> None:
        pending: set[asyncio.Task[None]] = set()
        loop = asyncio.get_running_loop()
        next_claim = 0.0
        retry_delay = self.poll_seconds
        try:
            while True:
                if len(pending) < self.concurrency and loop.time() >= next_claim:
                    try:
                        jobs = await self._database_calls(
                            self.store.claim_due,
                            self.worker_id,
                            limit=self.concurrency - len(pending),
                            kinds=self.registered_kinds,
                            per_scope_limit=self.per_scope_limit,
                        )
                    except Exception as exc:  # noqa: BLE001  # report claim failure and retry the durable queue with backoff
                        self.logger.error(
                            f"Durable queue claim failed: {type(exc).__name__}; "
                            f"retrying in {retry_delay:g}s."
                        )
                        next_claim = loop.time() + retry_delay
                        retry_delay = min(retry_delay * 2, _DURABLE_JOB_MAX_RETRY_DELAY_SECONDS)
                    else:
                        retry_delay = self.poll_seconds
                        next_claim = loop.time() + (0 if jobs else self.poll_seconds)
                        pending.update(
                            asyncio.create_task(self._execute(job), name=f"durable-job:{job.job_id}")  # noqa: TID251  # run_forever retains, observes, and cancels/gathers pending jobs
                            for job in jobs
                        )
                if pending:
                    done, pending = await asyncio.wait(
                        pending, timeout=self.poll_seconds,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for task in done:
                        if task.cancelled():
                            continue
                        try:
                            task.result()
                        except Exception as exc:  # noqa: BLE001  # report settlement failure and defer recovery to the durable lease
                            # The durable lease/checkpoint, not a blind replay, owns recovery.
                            self.logger.error(
                                f"{task.get_name()} settlement failed: {type(exc).__name__}; "
                                "retained for lease recovery."
                            )
                else:
                    await asyncio.sleep(max(next_claim - loop.time(), _DURABLE_JOB_MIN_IDLE_SLEEP_SECONDS))
        finally:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    def cancel(self, job_id: int) -> bool:
        changed = self.store.cancel(job_id)
        task = self._running.get(int(job_id))
        if task is not None and not task.done():
            task.cancel()
        return changed

    async def _execute(self, job: DurableJob) -> None:
        handler = self._handlers.get(job.kind)
        if handler is None:
            await self._database_calls(
                self.store.mark_failed,
                job.job_id,
                self.worker_id,
                f"no handler registered for {job.kind}",
                retryable=False,
                lease_generation=job.lease_generation,
            )
            self.logger.error(f"Durable job {job.handle} has no handler: {job.kind}")
            return
        handler_task = asyncio.create_task(  # noqa: TID251  # _execute awaits the handler so cancellation and its result/errors propagate here
            self._invoke(handler, job),
            name=f"durable-job-handler:{job.job_id}",
        )
        self._running[job.job_id] = handler_task
        heartbeat = asyncio.create_task(  # noqa: TID251  # _execute cancels and awaits the lease heartbeat in finally
            self._heartbeat(job, handler_task),
            name=f"durable-job-heartbeat:{job.job_id}",
        )
        timeout = self._timeouts.get(job.kind)
        deadline = asyncio.timeout(timeout)
        try:
            async with deadline:
                result = await handler_task
            safe_result = dict(result or {})
        except JobDeferred as exc:
            await self._database_calls(self.store.defer, job, delay_seconds=exc.delay_seconds, reason=str(exc))
        except RouteAuthorityLost:
            # The source's original route is immutable. Reclaiming this job
            # must never upgrade its epoch or repeat an uncertain model/effect.
            await self._database_calls(
                self.store.mark_failed, job.job_id, self.worker_id,
                "source_route_needs_attention", retryable=False,
                lease_generation=job.lease_generation,
            )
        except TimeoutError:
            await self._compensate(job, "timeout")
            changed = await self._database_calls(
                self.store.mark_failed,
                job.job_id,
                self.worker_id,
                f"job exceeded {timeout:g} seconds" if deadline.expired() else "external call timed out; outcome unknown",
                retryable=False,
                lease_generation=job.lease_generation,
            )
            if changed:
                self.logger.warning(f"Durable job {job.handle} timed out.")
        except asyncio.CancelledError:
            try:
                current = await self._database_calls(self.store.get, job.job_id)
                if current is not None and current.status == "cancelled":
                    await self._compensate(job, "cancelled")
                    self.logger.info(f"Durable job {job.handle} was cancelled.")
                    return
                await self._database_calls(
                    self.store.defer, job, delay_seconds=_IMMEDIATE_WORKER_STOP_DEFER_DELAY_SECONDS,
                    reason="worker stopped or could not confirm its lease",
                )
            except Exception as exc:  # noqa: BLE001  # report release failure and allow the durable lease to expire
                self.logger.warning(
                    f"Durable job {job.handle} could not release its lease: "
                    f"{type(exc).__name__}; waiting for lease expiry."
                )
            raise
        except Exception as exc:  # noqa: BLE001  # persist and report arbitrary handler failure through durable job state
            retryable = job.attempts < job.max_attempts and (
                not isinstance(exc, LLMError) or classify_llm_failure(exc).retryable
            )
            if not retryable:
                await self._compensate(job, "failed")
            changed = await self._database_calls(
                self.store.mark_failed,
                job.job_id,
                self.worker_id,
                str(exc),
                retryable=retryable,
                retry_delay_seconds=min(10 * (2 ** max(job.attempts - 1, 0)), 300),
                lease_generation=job.lease_generation,
            )
            if changed:
                self.logger.warning(
                    f"Durable job {job.handle} failed on attempt {job.attempts}: {exc}"
                )
        else:
            # A lost success acknowledgement is not proof that the handler failed.
            changed = await self._database_calls(
                self.store.mark_succeeded, job.job_id, self.worker_id,
                result=safe_result,
                lease_generation=job.lease_generation,
            )
            if not changed:
                current = await self._database_calls(self.store.get, job.job_id)
                if not (current is not None and current.status == "succeeded"
                        and current.lease_generation == job.lease_generation
                        and current.result == safe_result):
                    self.logger.warning(
                        f"Durable job {job.handle} finished after losing its lease."
                    )
        finally:
            self._running.pop(job.job_id, None)
            heartbeat.cancel()
            try:
                await heartbeat
            except asyncio.CancelledError:
                pass

    async def _invoke(
        self,
        handler: DurableJobHandler,
        job: DurableJob,
    ) -> Mapping[str, Any] | None:
        if self.source_context is not None:
            async with self.source_context(job):
                result = handler(job)
                if inspect.isawaitable(result):
                    result = await result
                return result
        result = handler(job)
        if inspect.isawaitable(result):
            result = await result
        return result

    async def _compensate(self, job: DurableJob, reason: str) -> None:
        compensator = self._compensators.get(job.kind)
        if compensator is None:
            return
        try:
            result = compensator(job, reason)
            if inspect.isawaitable(result):
                await asyncio.shield(result)
        except Exception as exc:  # noqa: BLE001  # report compensation failure while preserving the job's primary outcome
            self.logger.error(
                f"Durable job {job.handle} compensation failed: {exc}"
            )

    async def _heartbeat(
        self,
        job: DurableJob,
        handler_task: asyncio.Task[Mapping[str, Any] | None],
    ) -> None:
        interval = min(
            max(self.store.lease_seconds / 3, _DURABLE_JOB_MIN_HEARTBEAT_INTERVAL_SECONDS),
            _DURABLE_JOB_MAX_HEARTBEAT_INTERVAL_SECONDS,
        )
        while True:
            await asyncio.sleep(interval)
            try:
                renewed = await self._database_calls(
                    self.store.renew_lease, job.job_id, self.worker_id,
                    lease_generation=job.lease_generation,
                )
            except Exception as exc:  # noqa: BLE001  # report lease renewal failure and stop the handler safely
                self.logger.warning(
                    f"Durable job {job.handle} lease renewal failed: "
                    f"{type(exc).__name__}; stopping the handler."
                )
                renewed = False
            if not renewed:
                # Some handlers atomically settle the queue alongside their
                # domain state. That commit is not a lost lease.
                try:
                    current = await self._database_calls(self.store.get, job.job_id)
                    if (current is not None and current.status == "succeeded"
                            and current.lease_generation == job.lease_generation):
                        return
                except Exception as error:  # noqa: BLE001  # report inability to verify settlement before canceling the handler
                    self.logger.warning(
                        f"Durable job {job.handle} settlement lookup failed: {type(error).__name__}."
                    )
                if not handler_task.done():
                    handler_task.cancel()
                return
