"""Default-off official ingress, shared turns and sender."""
from __future__ import annotations

import asyncio
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
import inspect
import hashlib
import logging
from pathlib import Path
import re
import traceback
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from ...execution_control import ConversationTasks

from src.bot_storage import DatabaseCalls, DatabaseError
from src.plugins.ai_chat.delivery import DeliveryStore
from src.plugins.ai_chat.ledger import MessageLedger
from src.plugins.ai_chat.lifecycle import BackgroundTaskSupervisor
from src.plugins.ai_chat.storage.jobs import DurableJobStore
from src.plugins.ai_chat.turn_journal import TurnJournal
from src.plugins.ai_chat.workers.durable_jobs import DurableJobWorker
from src.qq_official.gateway import GatewayConnection
from src.qq_official.http import RestClient
from src.qq_official.errors import QQAPIError
from src.qq_official.token import TokenManager

from ...agent_loop import TurnInterrupt
from ...application.accounts import AccountServices
from ...application.attachment_cache import AttachmentCache
from .authority import OwnerAuthority
from .binding import BindingReducer
from .config import OfficialConfig
from .inbox import OfficialInboxStore
from ...conversation_keys import account_job_kind
from ...platform_delivery.lease import (
    DedicatedAccountLease, LeaseLost, LeaseRetryable, LeaseUnavailable,
    assert_epoch, transient_database_error,
)
from .identity_store import observe_ready, observe_self_api
from ...platform_delivery.identity_store import snapshot
from .send_store import OfficialSendStore
from .official_metrics import observe


# Bound the authenticated fallback read used to verify the bot's own identity.
QQ_SELF_IDENTITY_REQUEST_TIMEOUT_SECONDS = 5
# Retry a lost QQ account lease at this base delay before exponential backoff.
_OFFICIAL_RUNTIME_RETRY_INTERVAL_SECONDS = 2
# Poll lease ownership and maintenance work at this existing interval.
_OFFICIAL_RUNTIME_PROBE_INTERVAL_SECONDS = 1
# Avoid an immediate retry loop for misconfigured interval values.
_MIN_OFFICIAL_RUNTIME_INTERVAL_SECONDS = 0.01
# Cap the lease probe cadence to keep ownership checks responsive.
_MAX_OFFICIAL_RUNTIME_PROBE_INTERVAL_SECONDS = 5
# Cap retry backoff after a runtime failure.
_MAX_OFFICIAL_RUNTIME_RETRY_INTERVAL_SECONDS = 60
# Reset retry backoff after a stable serving session of one minute.
_OFFICIAL_RUNTIME_STABLE_SESSION_RESET_SECONDS = 60
# Bound binding sends by the remaining single-use code lifetime.
_BINDING_SEND_MAX_TIMEOUT_SECONDS = 30
# Avoid scheduling a binding-send timeout that is already expired at entry.
_MIN_BINDING_SEND_TIMEOUT_SECONDS = 0.01
# Keep the official durable queue responsive while the account lease is active.
_OFFICIAL_DURABLE_JOB_POLL_INTERVAL_SECONDS = 1
# Check terminal job payload cleanup once per minute.
_OFFICIAL_CLEANUP_INTERVAL_SECONDS = 60
# Reconcile background-agent results every five seconds.
_OFFICIAL_AGENT_RESULT_SCAN_INTERVAL_SECONDS = 5
# Maintain file services every thirty seconds.
_OFFICIAL_FILE_SCAN_INTERVAL_SECONDS = 30


@dataclass
class _ServeState:
    session_id: str | None
    work: ConversationTasks
    active_turns: set[asyncio.Task[None]]
    active_by_endpoint: dict[str, SimpleNamespace]
    interrupted: list[SimpleNamespace]
    self_identity_attempted: bool = False


class _FencedToken:
    def __init__(self, manager, fence):
        self._manager, self._fence = manager, fence
        self.credentials, self.base_url = manager.credentials, manager.base_url

    async def get(self):
        await self._fence()
        value = await self._manager.get()
        await self._fence()
        return value

    async def prepare(self):
        await self._fence()
        value = await self._manager.prepare()
        await self._fence()
        return value

    def invalidate(self, token=None):
        self._manager.invalidate(token)


class _FencedSocket:
    def __init__(self, socket, fence):
        self._socket, self._fence = socket, fence

    async def send(self, payload):
        await self._fence()
        await self._socket.send(payload)

    async def receive(self):
        return await self._socket.receive()

    async def close(self):
        await self._socket.close()


@asynccontextmanager
async def open_official_protocol(loaded, *, checkpoint, on_checkpoint, ensure_current):
    """Construct transport only after acquisition; fence Identify/Resume and I/O."""
    tokens = TokenManager(loaded.credentials, loaded.api_base, allow_test_server=loaded.allow_test_server)
    rest = RestClient(_FencedToken(tokens, ensure_current), allow_test_server=loaded.allow_test_server)
    gateway = GatewayConnection(rest, checkpoint=checkpoint, on_checkpoint=on_checkpoint)
    native_connector = gateway.connector

    @asynccontextmanager
    async def connector(url):
        await ensure_current()
        async with native_connector(url) as socket:
            yield _FencedSocket(socket, ensure_current)

    gateway.connector = connector
    try:
        await ensure_current()
        yield gateway
    finally:
        try:
            await gateway.stop()
        finally:
            try:
                await rest.aclose()
            finally:
                await tokens.aclose()


class OfficialRuntime:
    def __init__(self, config: OfficialConfig, database, *, logger, ledger=None, journal=None,
                 protocol_factory: Callable[..., AbstractAsyncContextManager[GatewayConnection]] = open_official_protocol,
                 binding_sender=None,
                 lease_factory=DedicatedAccountLease, probe_seconds: float = _OFFICIAL_RUNTIME_PROBE_INTERVAL_SECONDS,
                 retry_seconds: float = _OFFICIAL_RUNTIME_RETRY_INTERVAL_SECONDS, allow_test_server: bool = False,
                 application=None, turn_consumer_factory=None, file_services_factory=None,
                 migration_factory=None, media_factory=None, background_factory=None, services=None,
                 on_initialized=None):
        self.config, self.database, self.logger = config, database, logger
        self.observer = None
        if config.enabled:
            from ...observability import telemetry
            from .official_metrics import official_metrics
            self.observer = official_metrics(telemetry.registry)
        self.protocol_factory, self.binding_sender = protocol_factory, binding_sender
        self.lease_factory = lease_factory
        self.probe_seconds = min(max(probe_seconds, _MIN_OFFICIAL_RUNTIME_INTERVAL_SECONDS), _MAX_OFFICIAL_RUNTIME_PROBE_INTERVAL_SECONDS)
        self.retry_seconds = min(max(retry_seconds, _MIN_OFFICIAL_RUNTIME_INTERVAL_SECONDS), _MAX_OFFICIAL_RUNTIME_RETRY_INTERVAL_SECONDS)
        self.allow_test_server = allow_test_server
        self.application, self.turn_consumer_factory = application, turn_consumer_factory
        self.services = services or AccountServices()
        self.on_initialized = on_initialized
        self.migration_factory = migration_factory
        self.background_factory = background_factory
        self.media_factory = media_factory
        self.file_services_factory = file_services_factory
        self.turn_consumer = None
        self.ledger = ledger
        self._owns_ledger = ledger is None
        self.journal = journal
        self._owns_journal = journal is None
        self.deliveries = None
        self.outbox = None
        self.sender = None
        self.loaded = None
        self.store = None
        self.jobs = None
        self.cache = self.cache_worker = None
        self._calls = DatabaseCalls()
        self._lease_calls = DatabaseCalls(concurrency=1)
        self._lifecycle_lock = asyncio.Lock()
        self._supervisor = BackgroundTaskSupervisor(logger)
        self._resume = asyncio.Event()
        self._idle = asyncio.Event()
        self._idle.set()
        self._stopping = False
        self._started = False
        self._token = None
        self._gateway = None
        self.conversation_tasks = None
        self.active_conversation_turns = {}
        self.wake_proactive_turn = None
        self.control_changed = None
        self._message_gap_at = None
        self.state = "disabled"
        self.reason = "not_started"

    async def start(self) -> bool:
        async with self._lifecycle_lock:
            # Constructor calls may acquire database resources in a thread.
            # Finish assigning their results before cancellation can close them.
            initialization = asyncio.create_task(self._initialize())  # noqa: TID251  # start shields initialization and drains it before stopping resources on cancellation
            try:
                return await asyncio.shield(initialization)
            except asyncio.CancelledError:
                self._stopping = True
                while not initialization.done():
                    try:
                        await asyncio.shield(initialization)
                    except asyncio.CancelledError:
                        continue
                    except Exception as error:  # noqa: BLE001  # report initialization failure while preserving caller cancellation
                        self.logger.warning('Initialization failed while draining cancelled start: %s', type(error).__name__)
                        break
                if not initialization.cancelled():
                    initialization.exception()
                await self._stop_locked()
                raise

    async def _initialize(self) -> bool:
        if self._started or self._stopping or not self.config.enabled:
            return False
        try:
            self.loaded = await self._calls(self.config.load, allow_test_server=self.allow_test_server)
            # HTTP dependency INFO/DEBUG messages include opaque endpoint URLs.
            # Do not allow application log settings to expose official IDs.
            for namespace in ("httpx", "httpcore"):
                dependency_logger = logging.getLogger(namespace)
                dependency_logger.setLevel(max(logging.WARNING, dependency_logger.level))
            self.jobs = await self._calls(DurableJobStore, self.database)
            if self.ledger is None:
                self.ledger = await self._calls(MessageLedger, self.database)
            self.deliveries = await self._calls(DeliveryStore, self.database, recover_interrupted=False)
            if self.journal is None:
                self.journal = await self._calls(TurnJournal, self.database)
            authority = OwnerAuthority(account=self.loaded.account, owner_c2c_ids=self.loaded.owner_openids)
            if self.application is not None:
                self.cache = AttachmentCache(self.jobs, Path(self.application.state_dir) / 'qq-attachments', self._calls)
                self.cache_worker = DurableJobWorker(self.jobs, logger=self.logger, concurrency=4,
                    database_calls=self._calls, poll_seconds=_OFFICIAL_DURABLE_JOB_POLL_INTERVAL_SECONDS)
                self.cache_worker.register(account_job_kind('attachment', authority.account.key), self.cache.execute)
            binding = BindingReducer(self.loaded.binding_pepper, epoch_guard=assert_epoch, authority=authority)
            self.store = await self._calls(OfficialInboxStore, self.database, binding=binding,
                private_policy=self.loaded.private_policy, private_allowed_openids=self.loaded.private_allowed_openids,
                payload_retention_hours=self.loaded.payload_retention_hours, ledger=self.ledger, cache=self.cache)
            await self._calls(self.store.ensure_account, self.loaded.account)
            from .tool_authority import host_owner, group_login_allowed
            self.services.host_owner = partial(host_owner, self.store)
            self.services.group_login_allowed = partial(group_login_allowed, self.store)
            from .mentions import endpoint_mention_authority
            self.outbox = OfficialSendStore(self.deliveries, admission=self.store.admitted,
                mention_authority=endpoint_mention_authority,
                max_wait_seconds=self.loaded.delivery.max_wait_seconds)
        except Exception:  # noqa: BLE001  # roll back partial initialization and expose a fixed startup error
            await self._close_stores()
            self.state, self.reason = "failed", "configuration_or_storage_unavailable"
            raise RuntimeError("Official ingress could not initialize") from None
        if self._stopping:
            return False
        self._started = True
        self.state, self.reason = "starting", "waiting_for_lease"
        if self.on_initialized is not None:
            self.on_initialized(self)
        self._supervisor.start(account_job_kind("ingest", self.loaded.account.key), self._run)
        return True

    def register_diagnostics(self, app, account):
        from .observability import register_official_http
        return register_official_http(app, account)

    def status(self) -> dict:
        # No raw account, session, URL, credential, binding effect or DB exception.
        return {"state": self.state, "reason": self.reason, "started": self._started,
                "turn_execution_connected": self.turn_consumer is not None,
                "background_agent_connected": self.services.agent_service is not None,
                "binding_transport_connected": self.binding_sender is not None or self.sender is not None,
                "durable_sender_connected": self.sender is not None}

    async def _ensure_current(self, token):
        if self._stopping or self._token is not token:
            raise LeaseLost("Official runtime is not the current account owner")

        def check():
            with self.store.transaction() as cursor:
                self.store.epoch_guard(cursor, token)

        await self._calls(check)

    async def _run(self):
        delay = self.retry_seconds
        loop = asyncio.get_running_loop()
        try:
            while not self._stopping:
                self._resume.clear()
                self._idle.clear()
                lease = self.lease_factory(self.database.dsn, self.loaded.account, schema=self.database.schema)
                token = None
                retry = False
                serving_since = None
                try:
                    token = await self._calls(lease.acquire)
                    if token is None:
                        retry = True
                        self.state, self.reason = "waiting", "account_owned_by_another_instance"
                    else:
                        self._token = token
                        await self._calls(self.store.apply_configuration, token)
                        checkpoint = await self._calls(self.store.checkpoint, token)
                        serving_since = loop.time()
                        await self._serve(lease, token, checkpoint)
                except asyncio.CancelledError:
                    raise
                except LeaseLost:
                    retry = True
                    self.state, self.reason = "waiting", "account_lease_lost"
                except LeaseRetryable:
                    retry = True
                    self.state, self.reason = "waiting", "database_unavailable"
                except LeaseUnavailable:
                    # Never clear a disabled/paused account or bypass admission.
                    self.state, self.reason = "paused", "lease_or_account_unavailable"
                except Exception as error:  # noqa: BLE001  # classify arbitrary failures at the long-lived account supervisor boundary
                    if transient_database_error(error):
                        retry = True
                        self.state, self.reason = "waiting", "database_unavailable"
                    else:
                        frames = ' > '.join(f'{x.name}:{x.lineno}' for x in traceback.extract_tb(error.__traceback__)[-6:])
                        self.logger.warning(f'Official ingress paused: {type(error).__name__} at {frames}')
                        self.state, self.reason = "paused", "ingress_unavailable"
                        if token is not None:
                            try:
                                await self._calls(self.store.pause, token, "ingress_unavailable")
                            except Exception as error:  # noqa: BLE001  # report failed pause persistence without replacing ingress failure
                                self.logger.warning('Could not persist paused ingress state: %s', type(error).__name__)
                finally:
                    self._token = None
                    self._gateway = None
                    self.sender = None
                    self.turn_consumer = None
                    self.services.agent_service = None
                    self.conversation_tasks = None
                    self.active_conversation_turns = {}
                    self.wake_proactive_turn = None
                    self.control_changed = None
                    # DatabaseCalls drains non-cancellable transaction threads
                    # before this close or any later account acquisition.
                    try:
                        await self._calls(lease.close)
                    finally:
                        self._idle.set()
                if not self._stopping:
                    if retry:
                        # Close/drain above must finish before backoff or any new
                        # acquisition. A stable session resets the capped delay.
                        if serving_since is not None and loop.time() - serving_since >= _OFFICIAL_RUNTIME_STABLE_SESSION_RESET_SECONDS:
                            delay = self.retry_seconds
                        self.logger.warning(f'Official ingress retry: reason={self.reason} delay={delay:.2f}s')
                        await asyncio.sleep(delay)
                        delay = min(delay * 2, _MAX_OFFICIAL_RUNTIME_RETRY_INTERVAL_SECONDS)
                    else:
                        await self._resume.wait()
                        delay = self.retry_seconds
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001  # supervisor reports the original while callers receive a fixed safe diagnostic
            # Supervisor logs its exception; only a fixed safe diagnostic leaves.
            raise RuntimeError("Official ingress lifecycle failed") from None

    async def _dispatch_serve_frame(self, frame, token, state, gateway):
        if frame.get("t") == "READY":
            data = frame.get("d")
            state.session_id = data.get("session_id") if isinstance(data, dict) else None
        await self._ensure_current(token)
        accepted = await self._calls(self.store.accept, frame, token=token,
                                     session_id=state.session_id, ledger=self.ledger)
        observe(self.observer, 'inbox', accepted.disposition)
        if accepted.inbox_id:
            data = frame.get('d') if isinstance(frame.get('d'), dict) else {}
            group = data.get('group_openid')
            author = data.get('author') if isinstance(data.get('author'), dict) else {}
            native = group or author.get('user_openid', '')
            self.logger.info(f"QQ receive kind={'group' if group else 'private'} "
                f"endpoint={hashlib.sha256(str(native).encode()).hexdigest()[:12]} "
                f"type={frame.get('t')} at={frame.get('t')=='GROUP_AT_MESSAGE_CREATE'} result={accepted.disposition}")
        if frame.get("t") == "READY":
            def record_ready():
                with self.store.transaction() as cursor:
                    return observe_ready(cursor, token, frame, int(self.store.clock()))
            identity_result = await self._calls(record_ready)
            if identity_result.status == "unknown" and not state.self_identity_attempted and self.sender is not None:
                state.self_identity_attempted = True
                # This authenticated account self-read is a fallback for a
                # READY without complete identity evidence. A rejection or
                # unsupported response leaves sending disabled, never guessed.
                try:
                    async with asyncio.timeout(QQ_SELF_IDENTITY_REQUEST_TIMEOUT_SECONDS):
                        own = await self.sender.rest.request("GET", "/users/@me")
                except (QQAPIError, TimeoutError):
                    pass
                else:
                    def record_self():
                        with self.store.transaction() as cursor:
                            return observe_self_api(cursor, token, own, int(self.store.clock()))
                    await self._calls(record_self)
        if accepted.ingested is not None:
            await self._run_accepted_inbox(accepted.inbox_id, accepted.ingested, token, state, gateway)
        if self.sender is not None:
            self.sender.wake()
        if accepted.binding is not None and accepted.binding.effect is None and self.sender is not None:
            from ...message_ir import MessageBody, TextNode
            from ...platform_types import EndpointKey, ActorKey
            from .renderer import render_plan
            def reply_binding():
                with self.store.transaction() as cursor:
                    source = cursor.execute('SELECT * FROM platform_inbound_events WHERE inbox_id=%s',
                                            (accepted.inbox_id,)).fetchone()
                    endpoint = EndpointKey.parse(source['endpoint_key'])
                    self.outbox.enqueue(token,
                        rendered=render_plan(MessageBody((TextNode(0, accepted.binding.message),)), endpoint,
                                             markdown=True),
                        requester=ActorKey.parse(source['control_actor_key']),
                        logical_key='binding-reply:' + accepted.inbox_id,
                        source_scope_key=endpoint.scope.key, expires_at=int(self.store.clock()) + 300,
                        source_native_message_id=source['native_message_id'],
                        control_reply_id=accepted.inbox_id, transaction_cursor=cursor)
            await self._calls(reply_binding)
            self.sender.wake()
        if accepted.binding is not None and accepted.binding.effect is not None:
            await self._deliver_binding(token, accepted.binding.effect)
        if accepted.binding is not None and accepted.binding.status == 'confirmed' and self.sender is not None:
            await self.sender.refresh_bound_groups()

    async def _resume_serve_turns(self, state, token, gateway):
        if not state.interrupted or gateway.state != 'ready':
            return
        def verified():
            with self.store.transaction() as cursor:
                return snapshot(cursor, self.loaded.account) is not None
        if await self._calls(verified):
            while state.interrupted:
                await self._dispatch_serve_turn(state.interrupted.pop(0), state)

    async def _run_accepted_inbox(self, inbox_id, result, token, state, gateway):
        await self._resume_serve_turns(state, token, gateway)
        observe(self.observer, 'ingest', result.status)
        if result.status != 'processed' or result.echo_state != 'not_echo':
            return
        if result.conversation_control:
            self._serve_control_changed(state, result.endpoint_key, result.conversation_control)
        if not result.reply_requested:
            return
        source = SimpleNamespace(
            inbox_id=inbox_id, batch_message_ids=(), job_id=None,
            payload={'inbox_id': inbox_id, 'proactive_reason': ''}, lease_owner=token.holder_id,
            lease_generation=1, attempts=1, endpoint=result.endpoint_key,
            conversation_generation=result.conversation_generation,
            canonical_message_id=result.canonical_message_id,
            proactive_reason="",
            command=result.turn_text.lstrip().startswith(('/', '!')),
        )
        await self._dispatch_serve_turn(source, state, asked=True)

    async def _dispatch_serve_turn(self, source, state, *, asked=False):
        """Start a turn, or hand the message to the running one; a direct question may stop its silent model call."""
        if not source.command:
            running_state = state.active_by_endpoint.get(source.endpoint)
            if running_state is not None and running_state.conversation_generation == source.conversation_generation:
                running_state.pending.append(source)
                if asked:
                    running_state.interrupt.message_arrived()
                return

            active_state = SimpleNamespace(
                endpoint=source.endpoint,
                conversation_generation=source.conversation_generation,
                pending=[],
                interrupt=TurnInterrupt(),
            )
            state.active_by_endpoint[source.endpoint] = active_state

            async def run_chat_actor():
                current = source
                try:
                    while current is not None:
                        current.payload = {**current.payload, 'mid_turn_pending': active_state}
                        with state.work.track(current.endpoint, current.conversation_generation):
                            try:
                                if self.turn_consumer is not None:
                                    await self.turn_consumer(current)
                            except asyncio.CancelledError:
                                raise
                            except Exception as error:  # noqa: BLE001  # report this turn failure and continue the account actor
                                frames = [(frame.name, frame.lineno) for frame in traceback.extract_tb(error.__traceback__)[-4:]]
                                self.logger.warning(f'QQ turn error={type(error).__name__} frames={frames}')
                        if active_state.pending:
                            current = active_state.pending.pop(0)
                        else:
                            current = None
                finally:
                    if state.active_by_endpoint.get(source.endpoint) is active_state:
                        state.active_by_endpoint.pop(source.endpoint, None)

            task = asyncio.create_task(run_chat_actor())  # noqa: TID251  # active_turns owns this actor; _run cancels and gathers all active turns
            state.active_turns.add(task)
            task.add_done_callback(state.active_turns.discard)
            return

        async def run_control_turn():
            # Control and inspection commands never queue behind a model.
            try:
                if self.turn_consumer is not None:
                    await self.turn_consumer(source)
            except asyncio.CancelledError:
                raise
            except Exception as error:  # noqa: BLE001  # report this control-turn failure and preserve account service
                frames = [(frame.name, frame.lineno) for frame in traceback.extract_tb(error.__traceback__)[-4:]]
                self.logger.warning(f'QQ turn error={type(error).__name__} frames={frames}')
        task = asyncio.create_task(run_control_turn())  # noqa: TID251  # active_turns owns this turn; _run cancels and gathers all active turns
        state.active_turns.add(task)
        task.add_done_callback(state.active_turns.discard)

    async def _wake_serve_proactive_turn(self, state, token, *, inbox_id: str, endpoint: str,
                                         conversation_generation: int, canonical_message_id: int | None = None,
                                         reason: str = ""):
        from ...execution_control import active_job_fence
        source = SimpleNamespace(
            inbox_id=inbox_id, batch_message_ids=(), job_id=None,
            payload={'inbox_id': inbox_id, 'proactive_reason': reason}, lease_owner=token.holder_id,
            lease_generation=1, attempts=1, endpoint=endpoint,
            conversation_generation=conversation_generation,
            canonical_message_id=canonical_message_id,
            proactive_reason=reason,
            command=False,
        )
        fence_reset = active_job_fence.set(None)
        try:
            await self._dispatch_serve_turn(source, state)
        finally:
            active_job_fence.reset(fence_reset)

    def _forget_serve_pending(self, state, endpoint, *, before_generation=None):
        current = state.active_by_endpoint.get(endpoint)
        if current is not None and (before_generation is None or current.conversation_generation < before_generation):
            current.pending.clear()

    def _serve_control_changed(self, state, endpoint, receipt):
        if receipt['status'] != 'ok':
            return
        state.work.cancel_jobs(receipt.get('cancelled_job_ids', ()))
        if receipt['action'] == 'stop':
            generation = receipt['generation']
            state.work.interrupt(endpoint, before_generation=generation)
            self._forget_serve_pending(state, endpoint, before_generation=generation)

    async def _reconcile_serve_controls(self, state, token):
        # Also observes changes made through another host's admin process.
        endpoints = {item.endpoint for item in state.work.active.values()} | set(state.active_by_endpoint)
        jobs = tuple({item.job_id for item in state.work.active.values() if item.job_id is not None})
        if not endpoints:
            return
        def read():
            from ...platform_types import EndpointKey
            from ...platform_delivery.conversation_control import state as conversation_state
            with self.store.transaction() as cursor:
                generations = {key: conversation_state(cursor, EndpointKey.parse(key))['stop_generation']
                               for key in endpoints}
                cancelled = cursor.execute(
                    'SELECT job_id FROM background_jobs WHERE state=\'cancelled\' AND job_id IN (' +
                    ','.join('%s' for _ in jobs) + ')', jobs).fetchall() if jobs else ()
                return generations, {row['job_id'] for row in cancelled}
        generations, cancelled = await self._calls(read)
        state.work.cancel_jobs(cancelled)
        for endpoint, generation in generations.items():
            state.work.interrupt(endpoint, before_generation=generation)
            self._forget_serve_pending(state, endpoint, before_generation=generation)

    async def _probe_serve_account(self, lease, token):
        while not self._stopping:
            if not await self._lease_calls(lease.probe):
                raise LeaseLost("Official account lease was lost")
            await asyncio.sleep(self.probe_seconds)

    async def _monitor_serve(self, state, token, gateway):
        loop = asyncio.get_running_loop()
        next_purge = 0.0
        next_result_scan = 0.0
        next_file_scan = 0.0
        while not self._stopping:
            await self._resume_serve_turns(state, token, gateway)
            await self._reconcile_serve_controls(state, token)
            if loop.time() >= next_purge:
                try:
                    deleted = await self._calls(self.store.purge_terminal_payloads, token)
                except Exception:
                    observe(self.observer, 'cleanup', 'failed')
                    raise
                observe(self.observer, 'cleanup', 'completed', count=deleted)
                next_purge = loop.time() + _OFFICIAL_CLEANUP_INTERVAL_SECONDS
            if self.services.agent_service is not None and loop.time() >= next_result_scan:
                await self.services.agent_service.reconcile()
                next_result_scan = loop.time() + _OFFICIAL_AGENT_RESULT_SCAN_INTERVAL_SECONDS
            if self.services.vm_session is not None:
                await self.services.vm_session.maintain()
            if self.services.file_service is not None and loop.time() >= next_file_scan:
                await self.services.file_service.maintain()
                next_file_scan = loop.time() + _OFFICIAL_FILE_SCAN_INTERVAL_SECONDS
            await asyncio.sleep(self.probe_seconds)

    async def _attention_serve_worker(self, background, gateway):
        while not self._stopping:
            if gateway.state == 'ready':
                await background.proactive.glance()
            await asyncio.sleep(self.probe_seconds)

    async def _setup_serve_services(self, gateway, resources, token, state):
        if self.migration_factory is not None:
            from .host_services import OfficialHostSession
            migration = await self._optional_feature('projects', self.migration_factory, self, token)
            if migration is not None:
                if not isinstance(migration, OfficialHostSession):
                    raise RuntimeError('official_migration_service_invalid')
                async def close_migration():
                    try:
                        await migration.close()
                    finally:
                        self.services.vm_session = None
                resources.push_async_callback(close_migration)
                await self._calls(migration.attach)
                self.services.vm_session = migration
        rest = gateway.rest_client
        if isinstance(rest, RestClient):
            from .sender import OfficialSender
            self.sender = OfficialSender(self.loaded.account, token, self.outbox, rest, self.ledger,
                journal=self.journal, database_calls=self._calls, observer=self.observer,
                ensure_current=lambda: self._ensure_current(token))
            await self.sender.recover()
            await self.sender.refresh_bound_groups()
        if self.file_services_factory is not None and isinstance(rest, RestClient):
            service = await self._optional_feature('files', self.file_services_factory, self, token, rest)
            if service is not None:
                self.services.file_service = service

                async def close_files():
                    try:
                        await service.close()
                    finally:
                        self.services.file_service = None

                resources.push_async_callback(close_files)
        if self.media_factory is not None:
            media = await self._optional_feature('media', self.media_factory, self, token)
            self.services.media_service = media
            if media is not None:
                async def close_media():
                    try:
                        await media.close()
                    finally:
                        self.services.media_service = None
                resources.push_async_callback(close_media)
        background = (await self._optional_feature('background', self.background_factory, self, token)
            if self.background_factory is not None else None)
        if background is None:
            from .native_background import NativeBackgroundService
            background = NativeBackgroundService(runtime=self, token=token)
            background.attach()
        self.services.background_service = background

        async def close_background():
            try:
                await background.close()
            finally:
                self.services.background_service = None
        resources.push_async_callback(close_background)
        agent_worker = None
        if self.application is not None:
            from .background_factory import background_agents
            self.services.agent_service = background_agents(self, token, self.application)
            resources.push_async_callback(self.services.agent_service.close)
            await self._calls(self.services.agent_service.store.recover, token.account_key)
            await self.services.agent_service.start()
            agent_worker = DurableJobWorker(self.jobs, logger=self.logger,
                poll_seconds=_OFFICIAL_DURABLE_JOB_POLL_INTERVAL_SECONDS,
                concurrency=3, per_scope_limit=3, database_calls=self._calls)
            agent_worker.register(account_job_kind("agent", self.loaded.account.key),
                                  self.services.agent_service.execute)
        factory = self.turn_consumer_factory
        if factory is None and self.application is not None:
            from .turns import build_turn_consumer
            factory = lambda current, lease_token: build_turn_consumer(current, lease_token, self.application)
        if factory is not None:
            self.turn_consumer = factory(self, token)
        from ...message_vector_worker import build_worker as build_vector_worker
        vector_worker = await self._optional_feature('semantic', build_vector_worker, self, token)
        return background, agent_worker, vector_worker

    async def _serve(self, lease, token, checkpoint):
        from ...execution_control import ConversationTasks
        state = _ServeState(
            session_id=checkpoint.session_id if checkpoint is not None else None,
            work=ConversationTasks(), active_turns=set(), active_by_endpoint={},
            interrupted=[],
        )
        self.conversation_tasks = state.work
        self.active_conversation_turns = state.active_by_endpoint

        async def on_checkpoint(value):
            await self._calls(self.store.checkpoint_callback, token, value)

        async def on_dispatch(frame):
            await self._dispatch_serve_frame(frame, token, state, gateway)

        async def wake_proactive_turn(*, inbox_id: str, endpoint: str,
                                      conversation_generation: int,
                                      canonical_message_id: int | None = None,
                                      reason: str = ""):
            await self._wake_serve_proactive_turn(
                state, token, inbox_id=inbox_id, endpoint=endpoint,
                conversation_generation=conversation_generation,
                canonical_message_id=canonical_message_id, reason=reason,
            )

        self.wake_proactive_turn = wake_proactive_turn
        loop = asyncio.get_running_loop()
        self.control_changed = lambda endpoint, receipt: loop.call_soon_threadsafe(
            self._serve_control_changed, state, endpoint, receipt)

        async with self.protocol_factory(self.loaded, checkpoint=checkpoint, on_checkpoint=on_checkpoint,
                                         ensure_current=lambda: self._ensure_current(token)) as gateway, AsyncExitStack() as resources:
            self._gateway = gateway
            gateway.observer = self.observer
            gateway.message_gap_at = self._message_gap_at
            background, agent_worker, vector_worker = await self._setup_serve_services(
                gateway, resources, token, state)
            self.state, self.reason = "running", "receiving_events"
            state.interrupted = await self._calls(self._recover_interrupted_turns, token)
            tasks = [asyncio.create_task(gateway.run(on_dispatch)),  # noqa: TID251  # _run races account loops and cancels/gathers every task in finally
                     asyncio.create_task(self._probe_serve_account(lease, token)),  # noqa: TID251  # _run races account loops and cancels/gathers every task in finally
                     asyncio.create_task(self._monitor_serve(state, token, gateway))]  # noqa: TID251  # _run cancels and gathers the complete account-loop group in finally
            if background.proactive is not None:
                tasks.append(asyncio.create_task(self._attention_serve_worker(background, gateway)))  # noqa: TID251  # _run cancels and gathers the complete account-loop group in finally
            if self.sender is not None:
                tasks.append(asyncio.create_task(self.sender.run()))  # noqa: TID251  # _run cancels and gathers the complete account-loop group in finally
            if agent_worker is not None:
                tasks.append(asyncio.create_task(agent_worker.run_forever()))  # noqa: TID251  # _run cancels and gathers the complete account-loop group in finally
            if self.cache_worker is not None:
                tasks.append(asyncio.create_task(self.cache_worker.run_forever()))  # noqa: TID251  # _run cancels and gathers the complete account-loop group in finally
            if vector_worker is not None:
                tasks.append(asyncio.create_task(vector_worker.run()))  # noqa: TID251  # _run cancels and gathers the complete account-loop group in finally
            try:
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for finished in done:
                    await finished
                if not self._stopping:
                    candidate = gateway.reason
                    reason = candidate if isinstance(candidate, str) and re.fullmatch(r"[a-z0-9_]{1,80}", candidate) else "gateway_stopped"
                    await self._calls(self.store.pause, token, reason)
                    self.state, self.reason = "paused", reason
            finally:
                self._gateway = None
                state.active_by_endpoint.clear()
                for turn in tuple(state.active_turns):
                    turn.cancel()
                await asyncio.gather(*tuple(state.active_turns), return_exceptions=True)
                self._token = None
                try:
                    await gateway.stop()
                finally:
                    for task in tasks:
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                    self._message_gap_at = gateway.message_gap_at
                    self.sender = None
                    self.turn_consumer = None
                    self.services.agent_service = None

    def _recover_interrupted_turns(self, token):
        from src.plugins.ai_chat.platform_types import ActorKey, EndpointKey
        from .turns import enqueue_turn_notice
        from ...platform_delivery.conversation_control import permitted

        from ...background_tools import workspace_owner
        ops = self.application.settings.sandbox_operations_owners if self.application is not None else ()
        resumable = []
        now = int(self.store.clock())
        notice = '刚才重启了，这条没处理完，麻烦再说一次'
        with self.store.transaction() as cursor:
            self.store.epoch_guard(cursor, token)
            cursor.execute("UPDATE platform_inbound_events SET status='skipped',reason_code='restart_interrupted',processed_at=%s,updated_at=%s WHERE account_key=%s AND status='pending'",
                (now, now, token.account_key))
            rows = cursor.execute('''SELECT x.*, i.conversation_generation, e.generation AS current_generation,
                e.route_epoch AS current_route FROM platform_turn_executions x
                JOIN platform_inbound_events i USING (inbox_id)
                JOIN platform_endpoints e ON e.endpoint_key=x.endpoint_key
                LEFT JOIN agent_turns t ON t.turn_id=x.journal_turn_id
                WHERE x.account_key=%s AND x.account_fencing_epoch<%s
                AND (t.status='running' OR x.state IN ('prepared','executing','needs_attention','result_ready'))
                ORDER BY x.created_at, x.execution_id FOR UPDATE OF x''', (token.account_key, token.epoch)).fetchall()
            notified = set()
            for row in rows:
                endpoint = EndpointKey.parse(row['endpoint_key'])
                actor = ActorKey.parse(row['requester_actor_key'])
                if not permitted(cursor, endpoint, canonical=row['canonical_message_id'], commands=row['execution_kind'] == 'command'):
                    if row['journal_turn_id'] is not None:
                        self.journal.finish_turn(row['journal_turn_id'], status='aborted', finished_at=now,
                            trace_payload={'failure': {'code': 'conversation_stopped_or_replaced'}, 'usage_incomplete': True},
                            transaction_cursor=cursor)
                    cursor.execute('''UPDATE platform_turn_executions SET checkpoint_json=NULL,state='cancelled',
                        reason_code='conversation_stopped_or_replaced',updated_at=%s WHERE execution_id=%s''', (now, row['execution_id']))
                    continue
                admitted = self.store.admitted(cursor, endpoint, actor)
                if (admitted and self.turn_consumer is not None and row['checkpoint_json'] is not None
                        and workspace_owner(endpoint) not in ops and row['execution_kind'] == 'chat'
                        and row['state'] in {'prepared', 'executing'} and now < row['deadline_at']
                        and (row['endpoint_generation'], row['route_epoch']) == (row['current_generation'], row['current_route'])):
                    resumable.append(SimpleNamespace(inbox_id=row['inbox_id'], endpoint=endpoint.key, command=False,
                        payload={'inbox_id': row['inbox_id'], 'resuming_execution_id': row['execution_id']},
                        conversation_generation=row['conversation_generation'], resuming_execution_id=row['execution_id']))
                    continue
                if endpoint.key not in notified and admitted:
                    enqueue_turn_notice(cursor, self.outbox, token, row, now, 'restart:', notice)
                    notified.add(endpoint.key)
                if row['journal_turn_id'] is not None:
                    self.journal.finish_turn(row['journal_turn_id'], status='crashed',
                        final_text=notice, finished_at=now, transaction_cursor=cursor)
                cursor.execute('''UPDATE platform_turn_executions SET checkpoint_json=NULL,state=CASE WHEN plan_id IS NULL THEN 'cancelled' ELSE 'handed_off' END,
                    reason_code='restart_notified',updated_at=%s WHERE execution_id=%s''', (now, row['execution_id']))
            if rows:
                self.logger.info('QQ restart recovery: resumable=%d closed=%d', len(resumable), len(rows)-len(resumable))
        return resumable

    async def _optional_feature(self, name, factory, *args):
        try:
            result = factory(*args)
            return await result if inspect.isawaitable(result) else result
        except (LeaseLost, DatabaseError):
            raise
        except Exception as error:  # noqa: BLE001  # report the optional feature failure and leave other services running
            frames = [(f.name,f.lineno) for f in traceback.extract_tb(error.__traceback__)[-4:]]
            self.logger.warning(f'QQ feature disabled feature={name} error={type(error).__name__} frames={frames}')
            return None

    async def _deliver_binding(self, token, effect):
        outcome = "failed"
        def cancel_code():
            with self.store.transaction() as cursor:
                self.store.binding.cancel_owner_code(cursor, account=self.loaded.account,
                    code_hmac=effect.code_hmac, lease_token=token)
        try:
            await self._ensure_current(token)
            if effect.expires_at and effect.expires_at <= int(self.store.clock()):
                outcome = "failed"
            elif self.binding_sender is not None or self.sender is not None:
                # Only an explicit caller-supplied transport receives the secret
                # effect. The runtime never logs, serializes or retries this call.
                clock = cast(OfficialInboxStore, self.store).clock
                timeout = min(_BINDING_SEND_MAX_TIMEOUT_SECONDS, max(_MIN_BINDING_SEND_TIMEOUT_SECONDS, effect.expires_at - clock())) if effect.expires_at else _BINDING_SEND_MAX_TIMEOUT_SECONDS
                async with asyncio.timeout(timeout):
                    target = self.binding_sender if self.binding_sender is not None else self.sender.emit_binding
                    outcome = await target(effect)
                if outcome not in {"success", "failed", "unknown"}:
                    outcome = "unknown"
        except (asyncio.CancelledError, LeaseLost):
            raise
        except Exception as error:  # noqa: BLE001  # report safe send diagnostics and mark one-time binding outcome unknown
            frames = [(f.name,f.lineno) for f in traceback.extract_tb(error.__traceback__)[-4:]]
            self.logger.warning(f'QQ binding send error={type(error).__name__} frames={frames}')
            outcome = "unknown"
        finally:
            if outcome != 'success':
                await asyncio.shield(self._calls(cancel_code))

    async def resume(self):
        """Explicit trusted local control action; never exposed as a chat tool."""
        if self._stopping or not self._started or self.state != "paused":
            return False
        await self._idle.wait()
        if self._stopping:
            return False

        if not await self._calls(self.store.unpause, self.loaded.account):
            return False
        self._resume.set()
        return True

    async def stop(self):
        self._stopping = True
        async with self._lifecycle_lock:
            await self._stop_locked()

    async def _stop_locked(self):
        self._resume.set()
        if self._gateway is not None:
            try:
                await self._gateway.stop()
            except Exception as error:  # noqa: BLE001  # report close failure while continuing account cleanup
                # Closing a broken socket must not bypass worker cancellation,
                # database-thread draining, lease release or store cleanup.
                self.logger.warning(
                    "Official gateway close failed error=%s; draining account runtime.",
                    type(error).__name__,
                )
        await self._supervisor.stop_all()
        await self._lease_calls.close()
        await self._calls.close()
        await self._close_stores()
        self.state, self.reason = "stopped", "stopped"

    async def _close_stores(self):
        stores = [self.store, self.jobs, self.deliveries, self.ledger if self._owns_ledger else None,
                  self.journal if self._owns_journal else None]
        for store in stores:
            if store is not None:
                await asyncio.to_thread(store.close)
        self.store = self.jobs = None
        self.deliveries = self.outbox = self.sender = None
        if self._owns_ledger:
            self.ledger = None
        if self._owns_journal:
            self.journal = None
