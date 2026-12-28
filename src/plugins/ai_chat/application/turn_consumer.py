"""Shared claim/run/finish loop; adapters bind evidence, commands and rendering."""
from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import replace
import logging
import time
import traceback
from typing import Any, Protocol, cast

from ..agent_loop import FinalStreamState, TurnInterrupt
from ..background_tools import workspace_owner
from ..execution_control import LeaseLost as ToolLeaseLost, guarded_wait
from ..ledger import MessageLedger
from ..message_ir import EmoteNode, MediaNode, MentionNode
from ..platform_delivery import executions
from ..platform_delivery.executions import ExecutionError, ExecutionFenceLost
from ..platform_delivery.lease import LeaseLost
from ..reply_paragraphs import ReplyStream
from ..scope_lease import ScopeLeaseBusy
from ..timeline import render_line
from .platform_chat import PlatformChatService


class TurnSource(Protocol):
    payload: dict[str, object]


class _MidTurnPending(Protocol):
    pending: list[TurnSource]
    interrupt: TurnInterrupt
from .platform_conversation import build_platform_chat_orchestrator

logger = logging.getLogger(__name__)


# Model execution defaults to a bounded ten-minute foreground deadline.
DEFAULT_MODEL_TIMEOUT_SECONDS = 600
# Reject configured deadlines shorter than one second.
MIN_MODEL_TIMEOUT_SECONDS = 1
# Keep configured model execution deadlines within one hour.
MAX_MODEL_TIMEOUT_SECONDS = 3600
# Lease contention retries after a short pause before preparing again.
SCOPE_LEASE_RETRY_DELAY_SECONDS = 1
# Check lease ownership once per third of the lease duration.
_TURN_LEASE_CHECK_INTERVAL_DIVISOR = 3


class TurnConsumer:
    def __init__(self, *, token, store, outbox, journal, database_calls, lease_calls,
                 orchestrator, usage=None, sender_wake=None, clock=time.time,
                 model_timeout_seconds=DEFAULT_MODEL_TIMEOUT_SECONDS, operations_owners=frozenset()):
        if type(model_timeout_seconds) is not int or not MIN_MODEL_TIMEOUT_SECONDS <= model_timeout_seconds <= MAX_MODEL_TIMEOUT_SECONDS:
            raise ValueError("invalid_model_timeout")
        self.token, self.store, self.outbox = token, store, outbox
        self.journal, self._calls, self.orchestrator = journal, database_calls, orchestrator
        self._lease_calls = lease_calls
        self.usage, self.sender_wake, self.clock = usage, sender_wake, clock
        self.model_timeout_seconds = model_timeout_seconds
        self.operations_owners = operations_owners

    def _load_input(self, cursor, **kwargs):
        raise NotImplementedError

    def _lifecycle(self, decision, inbound):
        raise NotImplementedError

    def _drain_mid_turn_lines(self, handle, items):
        raise NotImplementedError

    async def _execute_command(self, life, inbound, text):
        raise NotImplementedError

    def _turn_failed_notice(self, cursor, row, now):
        raise NotImplementedError

    def _observe_abort(self, outcome):
        raise NotImplementedError

    async def __call__(self, source):
        return await self._run(source)

    @staticmethod
    def _unpack(source: str | TurnSource) -> tuple[str, tuple[int, ...], str, _MidTurnPending | None, str | None]:
        if isinstance(source, str):
            return source, (), "", None, None
        payload = source.payload
        inbox_id = str(payload.get("inbox_id") or "")
        batch_ids = tuple(cast(tuple[int, ...], payload.get("batch_message_ids", ())))
        proactive_reason = str(payload.get("proactive_reason") or "").strip()
        mid_turn = cast(_MidTurnPending | None, payload.get("mid_turn_pending"))
        resume = payload.get("resuming_execution_id")
        return inbox_id, batch_ids, proactive_reason, mid_turn, str(resume) if resume else None

    def _prepare(self, inbox_id: str, batch_ids: tuple[int, ...], proactive_reason: str, resuming_execution_id):
        now = int(self.clock())
        with self.outbox.deliveries.transaction() as cursor:
            return executions.prepare_execution(cursor, token=self.token, inbox_id=inbox_id,
                batch_ids=batch_ids, proactive_reason=proactive_reason, resuming_execution_id=resuming_execution_id,
                now=now, max_wait_seconds=self.outbox.max_wait_seconds, admission=self.store.admitted,
                journal=self.journal, load_input=self._load_input,
                checkpointable=lambda endpoint: workspace_owner(endpoint) not in self.operations_owners,
                prepare_input=self._prepare_input)

    def _prepare_input(self, cursor, handle, inbound, text, kind, batch_ids, proactive_reason):
        # QQ sends a mentioned member or a face as a bare ID; only the ledger's line names them.
        named = EmoteNode, MediaNode, MentionNode
        if kind == "chat" and (batch_ids or any(isinstance(n, named) for n in inbound.body.nodes)):
            lines = []
            for canonical in batch_ids or (handle.canonical_message_id,):
                message_row = MessageLedger._message_row(cursor, canonical)
                if message_row is None:
                    raise ExecutionError("batch_source_unavailable")
                message = MessageLedger._row_to_message(message_row)
                if (message.scope_key != inbound.scope.key or message.source_endpoint_key != inbound.endpoint.key
                        or message.sender_actor_key != inbound.actor.key or message.direction != "inbound"):
                    raise ExecutionError("batch_source_mismatch")
                lines.append(render_line(message))
            text = ("[连续消息，请合起来回答一次]\n" if batch_ids else "") + "\n".join(lines)
            inbound = replace(inbound, batch_message_ids=batch_ids)
        if kind == "chat" and proactive_reason:
            text = f"[判定：{proactive_reason}]\n{text}"
        return inbound, text

    async def _run(self, source):
        inbox_id, batch_ids, proactive_reason, mid_turn, resume = self._unpack(source)
        previous = None
        while True:
            try:
                decision, inbound, text, checkpoint = await self._calls(self._prepare, inbox_id, batch_ids, proactive_reason, resume)
            except ScopeLeaseBusy:
                await asyncio.sleep(SCOPE_LEASE_RETRY_DELAY_SECONDS)
                continue
            except (Exception, ToolLeaseLost) as exc:
                if previous is None:
                    raise
                logger.warning('Turn retry preparation failed: %s', type(exc).__name__)
                return await self._lease_abort(previous)
            if decision.handle is None:
                if previous is not None:
                    return await self._lease_abort(previous)
                return {'status': decision.state, 'reason': decision.reason}
            life = self._lifecycle(decision, inbound)
            result = await self._attempt(life, inbound, text, checkpoint, mid_turn)
            if result['status'] != 'retried':
                return result
            previous, resume = life, life.handle.execution_id

    async def _attempt(self, life, inbound, text, checkpoint, mid_turn):
        handle = life.handle
        try:
            args = life, inbound, text, checkpoint, mid_turn
            if handle.execution_kind != 'chat':
                return await self._execute(*args)
            result = await guarded_wait(self._execute(*args), lambda: self._lease_calls(self._renew, handle),
                                        timeout=None, interval=executions.TURN_LEASE_SECONDS / _TURN_LEASE_CHECK_INTERVAL_DIVISOR)
            if result['status'] == 'scope_retry_failed':
                return await self._lease_abort(life, 'scope_retry_failed')
            return result
        except asyncio.CancelledError:
            with suppress(LeaseLost, ExecutionFenceLost):
                await life.close_interrupted('turn_cancelled_or_owner_lost')
            raise
        except (ScopeLeaseBusy, ToolLeaseLost, LeaseLost):
            return await self._lease_abort(life)
        except Exception as error:  # noqa: BLE001  # fail the durable execution and report a safe error summary
            logger.warning("Turn error=%s frames=%s", type(error).__name__,
                           [(frame.name, frame.lineno) for frame in traceback.extract_tb(error.__traceback__)[-4:]])

            if life.scope_retry:
                return await self._lease_abort(life, 'scope_retry_failed')
            await life.close_interrupted()

            def report():
                now = int(self.clock())
                with self.outbox.deliveries.transaction() as cursor:
                    executions.fail_execution(cursor, token=self.token, handle=handle, now=now,
                        journal=self.journal, notice=self._turn_failed_notice)

            await self._calls(report)
            if self.sender_wake:
                self.sender_wake()
            return {"status": "failed"}

        finally:
            if handle.execution_kind == 'chat':
                await self._calls(self._release, handle)

    async def _lease_abort(self, life, reason='scope_lease_lost'):
        try:
            outcome = await life.close_interrupted(reason, scope_abort=life.handle.execution_kind == 'chat')
        except (ExecutionFenceLost, LeaseLost):
            outcome = 'abandoned'
        if outcome not in {'retried', 'notified'}:
            outcome = 'abandoned'
        self._observe_abort(outcome)
        logger.warning('Turn lease lost: %s', outcome)
        if outcome == 'notified':
            life.platform.wake()
        return {'status': 'retried' if outcome == 'retried' else 'cancelled'}

    def _renew(self, handle):
        now = int(self.clock())
        with self.outbox.deliveries.transaction() as cursor:
            executions.renew_execution(cursor, token=self.token, handle=handle, now=now)

    def _release(self, handle):
        with self.outbox.deliveries.transaction() as cursor:
            executions.release_execution(cursor, token=self.token, handle=handle)

    async def _execute(self, life, inbound, text, checkpoint, mid_turn):
        platform, handle = life.platform, life.handle
        if await platform.ready(inbound.endpoint) is not None:
            await life.assert_current()
            raise RuntimeError("official_turn_platform_not_ready")
        if handle.execution_kind == "command":
            result = await self._execute_command(life, inbound, text)
            if result is not None:
                return result
        else:
            extra_kwargs: dict[str, Any]
            if workspace_owner(handle.endpoint) in self.operations_owners:
                extra_kwargs = dict(final_stream_sink=ReplyStream(platform), final_stream_state=FinalStreamState())
            else:
                # A streamed fragment cannot be taken back if the model dies before its final checkpoint.
                extra_kwargs = dict(checkpoint_state=checkpoint['loop'], checkpoint_sink=lambda state: life.save_checkpoint(state, checkpoint['source']),
                                    idempotency_key_prefix=f'turn:{handle.execution_id}')
            if mid_turn is not None:
                extra_kwargs["mid_turn_ids"] = mid_turn_ids = set[int]()

                async def feedback_provider():
                    notes: list[str] = []
                    for info in self.orchestrator.running_tasks.list_for_endpoint(handle.endpoint):
                        notes.extend(self.orchestrator.running_tasks.drain_feedback(info.task_id))
                    end = next((i for i, item in enumerate(mid_turn.pending)
                                if item.payload.get('resuming_execution_id')), len(mid_turn.pending))
                    queued = mid_turn.pending[:end]
                    del mid_turn.pending[:end]
                    mid_turn.interrupt.pending = False
                    if queued:
                        merged = await self._calls(self._drain_mid_turn_lines, handle, queued)
                        if merged:
                            mid_turn_ids.update(message_id for message_id, _ in merged)
                            notes.append("[新消息]\n" + "\n".join(line for _, line in merged))
                    return notes
                extra_kwargs["feedback_provider"] = feedback_provider
                extra_kwargs["interrupt"] = mid_turn.interrupt
            seconds = min(self.model_timeout_seconds, max(0, handle.deadline_at - self.clock()))
            async with asyncio.timeout(seconds):
                await self.orchestrator.run(
                    inbound, platform, text, durable_lifecycle=life, deadline=time.monotonic() + seconds,
                    **extra_kwargs,
                )
        return {"status": life.delivery_outcome}


def build_turn_orchestrator(app, *, scope_enabled, billing_factory, notes, media_factory=None, generation_factory=None):
    service = PlatformChatService(app, scope_enabled=scope_enabled, billing_factory=billing_factory,
        notes=notes, media_factory=media_factory, generation_factory=generation_factory)
    return build_platform_chat_orchestrator(app, service=service)
