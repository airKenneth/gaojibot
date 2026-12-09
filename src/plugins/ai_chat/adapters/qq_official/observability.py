"""SDK-free application health and protected aggregate diagnostics.

No credentials or IDs are returned. Read-only database checks are evidence of
health at a point in time, never authority to execute or send.
"""
from __future__ import annotations

import asyncio
import logging
from copy import deepcopy
import time
from typing import Any
from fastapi.responses import JSONResponse

from src.plugins.ai_chat.observability import telemetry
from src.plugins.ai_chat.platform_delivery.lease import _locally_current, _lock_parts
from .official_metrics import SAFE_STATES, finite, official_metrics

RUNTIME_STATES=frozenset(('disabled','starting','waiting','active','paused','failed','stopped'))
GATEWAY_STATES=frozenset(('closed','connecting','identifying','resuming','ready'))
# Keep each aggregate diagnostic query bounded and non-blocking for runtime work.
HEALTH_QUERY_TIMEOUT_MILLISECONDS = 1000
# Sample account health every three seconds by default.
_DEFAULT_OFFICIAL_HEALTH_INTERVAL_SECONDS = 3
# Keep health polling frequent enough to update observability responsively.
_MIN_OFFICIAL_HEALTH_INTERVAL_SECONDS = 0.1
# Cap health polling to avoid excessive database work from configuration.
_MAX_OFFICIAL_HEALTH_INTERVAL_SECONDS = 60



def _count(value):
    return max(0,min(value,2**63-1)) if type(value) is int else 0


def _disabled(now,enabled=False,reason='disabled') -> dict[str, Any]:
    return dict(enabled=enabled,state='disabled' if not enabled else 'degraded',healthy=False,
        reason=reason,observed_at=now,lease={'current':False,'checked_at':None},
        gateway={'state':'closed','message_gap':False,'queue_depth':0,'queue_limit':0},
        sender={'running':False,'active':0,'unrecorded':0},
        execution={},delivery={},inbox={},migration={},capabilities=[],
        cleanup={'scope':'process_cleanup_items','last_at':None,'deleted':0,'failed':0})


class OfficialObservability:
    def __init__(self,account,*,registry=None,clock=time.time,interval=_DEFAULT_OFFICIAL_HEALTH_INTERVAL_SECONDS):
        if type(interval) not in (int,float) or not _MIN_OFFICIAL_HEALTH_INTERVAL_SECONDS <= interval <= _MAX_OFFICIAL_HEALTH_INTERVAL_SECONDS:
            raise ValueError('invalid_health_interval')
        self.account,self.clock,self.interval=account,clock,interval
        self.metrics=official_metrics(registry or telemetry.registry)
        self._value=_disabled(int(clock()),reason='not_sampled')
        self._task=None;self._closed=False;self._runtime=None
        self._observed_monotonic=None

    @staticmethod
    def _download(account):
        keys=('configured','listening','proxy_reachable','evidence_configured')
        try:
            host=account.services.host
            raw=host.download_status() if host is not None else {}
            if type(raw) is not dict:raw={}
        except Exception as error:  # noqa: BLE001  # report unavailable host status and retain the degraded snapshot
            logging.getLogger(__name__).warning('Official host status download failed error=%s', type(error).__name__)
            raw={}
        return {key:raw.get(key) is True for key in keys}

    async def details(self,*,section,limit=20,cursor=None):
        from .official_details import OfficialDetails,DetailsUnavailable
        runtime=self.account.adapter
        if self._closed or runtime is None:raise DetailsUnavailable()
        try:
            reader=OfficialDetails(runtime,clock=self.clock)
            result=await runtime._calls(reader.read,section=section,limit=limit,cursor=cursor)
        except DetailsUnavailable:raise
        except Exception:  # noqa: BLE001  # hide arbitrary store failures behind the fixed diagnostics error
            raise DetailsUnavailable() from None
        if runtime is not self.account.adapter or self._closed:raise DetailsUnavailable()
        return result

    def snapshot(self) -> dict[str, Any]:
        value=deepcopy(self._value)
        value['download']=self._download(self.account)
        if self._closed or self._observed_monotonic is None or time.monotonic()-self._observed_monotonic>self.interval*3:
            value['healthy']=False
            value['lease']['current']=False
            value['gateway']['state']='closed'
            value['sender']['running']=False
            if value['enabled']:value['state']='degraded';value['reason']='health_sample_stale'
        return value

    async def start(self):
        if self._closed:raise RuntimeError('official_observability_closed')
        if self._task is None:
            await self.sample()
            self._task=asyncio.create_task(self._run())  # noqa: TID251  # close cancels and gathers the owned observer loop

    async def close(self):
        self._closed=True
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task,return_exceptions=True)
            self._task=None
        self.metrics.health.set(0)
        if self._runtime is not None and self._runtime.observer is self.metrics:
            self._runtime.observer=None

    async def _run(self):
        while True:
            await asyncio.sleep(self.interval)
            await self.sample()

    async def sample(self):
        now=int(self.clock());runtime=self.account.adapter
        enabled=runtime is not None and runtime.config.enabled is True
        value=_disabled(now,enabled,reason='runtime_unavailable' if enabled else 'disabled')
        if runtime is not None and enabled:
            # This observer contains only counters; it is not an authority port.
            runtime.observer=self.metrics;self._runtime=runtime
            token=runtime._token
            if token is not None:
                try:value=await runtime._calls(self._read,runtime,token,now)
                except Exception as error:  # noqa: BLE001  # report failed health sampling and publish a degraded snapshot
                    logging.getLogger(__name__).warning('Official health sample failed error=%s', type(error).__name__)
                    value=_disabled(now,True,'diagnostics_unavailable')
            else:value['reason']='lease_unavailable';value['state']='degraded'
            # Replacement/stop during the query cannot produce a healthy result.
            if runtime is not self.account.adapter or token is not runtime._token:
                value['healthy']=False;value['state']='degraded';value['reason']='runtime_changed'
        self._value=value;self._observed_monotonic=time.monotonic();self.metrics.snapshot(value)
        return self.snapshot()

    def _read(self,runtime,token,now):
        value=_disabled(now,True,'lease_unavailable');value['state']='degraded'
        high,low=_lock_parts(token.advisory_key)
        with runtime.store.transaction() as c:
            c.execute(f"SET LOCAL statement_timeout = '{HEALTH_QUERY_TIMEOUT_MILLISECONDS}ms'")
            # No FOR UPDATE: diagnostics do not acquire an account authority lock.
            lease=c.execute('''SELECT a.enabled,a.gateway_state,a.bot_identity_verified_at,
                (a.fencing_epoch=%s AND a.holder_id=%s AND a.lock_backend_pid=%s AND EXISTS (
                  SELECT 1 FROM pg_catalog.pg_locks l WHERE l.locktype='advisory' AND l.granted
                    AND l.pid=a.lock_backend_pid AND l.classid::bigint=%s AND l.objid::bigint=%s AND l.objsubid=1
                    AND l.database=(SELECT oid FROM pg_catalog.pg_database WHERE datname=current_database()))) AS current
                FROM platform_accounts a WHERE a.account_key=%s''',
                (token.epoch,token.holder_id,token.backend_pid,high,low,token.account_key)).fetchone()
            current=(lease is not None and lease['current'] is True and lease['enabled'] is True
                and lease['gateway_state']!='paused' and _locally_current(token))
            value['lease']={'current':current,'checked_at':now}
            for domain,table,column in (('inbox','platform_inbound_events','status'),
                    ('execution','platform_turn_executions','state'), ('delivery','deliveries','status')):
                rows=c.execute(f'SELECT {column} AS state,COUNT(*) AS n FROM {table} WHERE account_key=%s GROUP BY {column}',
                               (token.account_key,)).fetchall()
                value[domain]={r['state']:_count(r['n']) for r in rows if r['state'] in SAFE_STATES[domain]}
            value['cleanup']={'scope':'process_cleanup_items',**deepcopy(self.metrics.cleanup)}
            verified=lease['bot_identity_verified_at'] if lease else None
            value['capabilities']=[{'kind':'bot_identity','status':'verified' if verified is not None else 'unknown',
                'verified_at':verified,'expires_at':None}]
            files=self.account.services.file_service
            value['capabilities'] += [{'kind':kind,'status':'available' if files is not None else 'disabled',
                'verified_at':None,'expires_at':None,'max_bytes':files.config.max_file_bytes if files is not None else 0}
                for kind in ('native_image','native_file')]
            # No verified physical contracts for these capabilities are implied.
            value['capabilities'] += [{'kind':kind,'status':'unknown','verified_at':None,'expires_at':None}
                for kind in ('recall','moderation','member_events','reactions','voice_output')]
        health=runtime._gateway.health if runtime._gateway is not None else {}
        if type(health) is not dict:health={}
        value['gateway']={'state':finite(health.get('state'),GATEWAY_STATES,'closed'),
            'message_gap':health.get('message_gap') is True,
            'queue_depth':_count(health.get('dispatch_queue_depth')),
            'queue_limit':_count(health.get('dispatch_queue_limit'))}
        sender=runtime.sender
        value['sender']={'running':sender is not None and sender._running is True,
            'active':len(sender._tasks) if sender is not None else 0,
            'unrecorded':len(sender._unrecorded) if sender is not None else 0}
        # A recent gap is a warning, not a claim that a new
        # READY session is offline (nor that missing messages were replayed).
        healthy=(current and health.get('state')=='ready' and value['sender']['running']
            and not runtime._stopping)
        value['healthy']=bool(healthy);value['state']='ready' if healthy else 'degraded'
        value['reason']=(('ready_with_message_gap' if value['gateway']['message_gap'] else 'ready')
            if healthy else 'lease_unavailable' if not current else 'gateway_unavailable'
            if health.get('state')!='ready' else 'sender_unavailable')
        return value


def register_official_http(app,account):
    service=OfficialObservability(account)
    # Aggregate readiness is safe publicly; no identities, credentials or counts.
    @app.get('/health/qq-official',include_in_schema=False)
    async def official_health():
        value=service.snapshot()
        public={k:value[k] for k in ('enabled','healthy','state','reason','observed_at')}
        public['message_gap']=value['gateway']['message_gap']
        return JSONResponse(public,
            status_code=200 if not value['enabled'] or value['healthy'] else 503,
            headers={'Cache-Control':'no-store'})
    return service
