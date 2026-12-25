import asyncio
from dataclasses import replace
from contextlib import nullcontext
from datetime import datetime
import logging
from pathlib import Path
from types import SimpleNamespace
from src.plugins.ai_chat.application.accounts import AccountServices
from src.plugins.ai_chat.application.schedules import ScheduleRuntime
import unittest
from unittest.mock import patch

from src.plugins.ai_chat.adapters.qq_official.background_factory import background_agents as OfficialBackgroundAgents
from src.plugins.ai_chat.adapters.qq_official.identity_store import observe_ready
from src.plugins.ai_chat.adapters.qq_official.authority import OwnerAuthority
from src.plugins.ai_chat.adapters.qq_official.send_store import OfficialSendStore
from src.plugins.ai_chat.delivery_types import SendReservation
from src.plugins.ai_chat.config import settings
from src.plugins.ai_chat.delivery import DeliveryStore
from src.plugins.ai_chat.model_catalog import ModelCatalog
from src.plugins.ai_chat.model_preferences import ModelPreferenceStore
from src.plugins.ai_chat.quota import UsageStore
from src.plugins.ai_chat.schedules import Schedules, next_time, ZONE
from tests.qq_official_turn_fixture import ExecutionFixture
from tests.test_qq_official_turn_endtoend import model_response
from tests.shared_gateway_fixture import fake_gateway


class ScheduleTests(unittest.TestCase):
    def test_shanghai_time_and_hourly_floor(self):
        now = int(datetime(2026, 1, 1, 8, tzinfo=ZONE).timestamp())
        expected = int(datetime(2026, 1, 1, 9, tzinfo=ZONE).timestamp())
        self.assertEqual(next_time(at='2026-01-01T09:00:00', now=now), expected)
        self.assertEqual(next_time(cron='0 9 * * *', now=now), expected)
        with self.assertRaises(ValueError):
            next_time(cron='*/30 * * * *', now=now)

    def test_checks_may_run_every_five_minutes_but_no_closer(self):
        now = int(datetime(2026, 1, 1, 8, tzinfo=ZONE).timestamp())
        self.assertEqual(next_time(cron='*/5 * * * *', now=now, minutes_apart=5), now + 300)
        for cron in ('* * * * *', '*/4 * * * *', '2,58 * * * *'):
            with self.subTest(cron=cron), self.assertRaisesRegex(ValueError, '5 分钟'):
                next_time(cron=cron, now=now, minutes_apart=5)
        for extra in ({'kind': 'routine', 'cron': '0 * * * *'}, {'kind': 'turn', 'at': '2030-01-01T09:00:00'}):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, 'kind=turn'):
                Schedules(None).create(None, {}, text='TEST', check='true', **extra)

    def test_due_reminder_is_atomic_and_routine_creates_one_background_job(self):
        f = ExecutionFixture('runTest')
        f.setUp()
        self.addCleanup(f.doCleanups)
        handle = f.claim().handle
        deliveries, usage = DeliveryStore(f.database), UsageStore(f.database)
        self.addCleanup(deliveries.close)
        self.addCleanup(usage.close)
        runtime = SimpleNamespace(jobs=f.jobs, _calls=None, conversation_tasks=None,
            store=SimpleNamespace(transaction=f.tx, admitted=f.admission,
                authority=OwnerAuthority(account=f.account), clock=lambda: f.now),
            outbox=OfficialSendStore(deliveries, admission=f.admission, clock=lambda: f.now))
        app = SimpleNamespace(logger=logging.getLogger(__name__), usage_store=usage, model_catalog=None,
            sandbox_manager=None,
            model_preferences=SimpleNamespace(get_explicit=lambda _: None,
                get_conversation_default=lambda _: None, get_scope_persona=lambda _: None),
            model_billing=None, self_files=None,
            settings=SimpleNamespace(background_model='TEST_MODEL', background_effort='high',
                                     background_upstream_profile='', background_gateway_port=0,
                                     background_context_window=32000, sandbox_backend='container'))
        fake_gateway(app)
        service = OfficialBackgroundAgents(runtime, f.token, app)
        store = Schedules(f.tx, clock=lambda: f.now)
        source = dict(account_key=f.account.key, endpoint_key=f.endpoint.key, actor_key=f.actor.key,
            scope_key=f.endpoint.scope.key, source_execution_id=handle.execution_id, profile='TEST_MODEL',
            canonical_message_id=f.message.canonical_message_id, native_message_id='TEST_INPUT', endpoint_generation=1, route_epoch=1)
        with f.tx() as cursor:
            observe_ready(cursor, f.token, {'d': {'user': {'id': 'TEST_BOT'}}}, f.now)
            service.store.submit(cursor, kind=service.kind, key='TEST_ONGOING_USER_JOB', source=source,
                task='TEST ongoing user task', title='TEST', profile='TEST_MODEL')
            one = store.create(cursor, source, text='TEST meeting', at=datetime.fromtimestamp(f.now+60, ZONE).isoformat())
            two = store.create(cursor, source, kind='routine', text='TEST digest', cron='0 * * * *')
            self.assertFalse(store.cancel(cursor, f.endpoint.key, 'TEST_OTHER_ACTOR', one['id']))
        f.query('INSERT INTO conversation_settings(scope_key,agent_timeout_hours) VALUES (%s,3)',(f.endpoint.scope.key,))
        for row in (one, two):
            f.now = row['next_at']
            service.schedules.fire(row['id'], row['next_at'])
            service.schedules.fire(row['id'], row['next_at'])
            if row['kind'] == 'reminder':
                delivery = f.query('SELECT delivery_id FROM deliveries WHERE account_key=%s', (f.account.key,))[0]
                prepared = runtime.outbox.prepare(f.token, delivery['delivery_id'], send_mode='proactive')
                self.assertIsInstance(prepared, SendReservation)
                self.assertIn('<qqbot-at-user id="TEST_MEMBER" />', prepared.payload()['markdown']['content'])
        self.assertEqual(len(f.query('SELECT * FROM delivery_plans WHERE account_key=%s', (f.account.key,))), 1)
        self.assertEqual(len(service.store.list(f.endpoint.key, f.actor.key)), 2)
        with f.tx() as cursor:
            self.assertEqual([row['id'] for row in store.list(cursor, f.endpoint.key, f.actor.key)], [two['id']])
        from src.plugins.ai_chat.application.conversation_control import change
        with f.tx() as cursor:
            change(cursor,f.endpoint,'stop',now=f.now,actor='TEST_ADMIN',authorized=True)
        due = f.query('SELECT next_at FROM schedules WHERE id=%s',(two['id'],))[0]['next_at']
        f.now = due
        service.schedules.fire(two['id'],due)
        paused = f.query('SELECT * FROM schedules WHERE id=%s',(two['id'],))[0]
        self.assertIsNone(paused['cancelled_at'])
        self.assertIn('不会补发',paused['last_error'])
        self.assertEqual(len(service.store.list(f.endpoint.key,f.actor.key)),2)
        with f.tx() as cursor:
            change(cursor,f.endpoint,'start',now=f.now,actor='TEST_ADMIN',authorized=True)
        f.now = paused['next_at']
        service.schedules.fire(two['id'],f.now)
        future = service.store.list(f.endpoint.key,f.actor.key)[0]
        self.assertEqual(future['state'],'queued')
        self.assertEqual(future['deadline_at'],f.now+3*3600)
        self.assertEqual(future['conversation_generation'],1)
        with f.tx() as cursor:
            service.check(cursor,future)  # Future occurrences are not old-turn replays.


class ScheduledTurnTests(unittest.IsolatedAsyncioTestCase):
    async def test_due_turn_schedule_wakes_full_main_model_turn_and_advances_cron(self):
        f = ExecutionFixture('runTest')
        f.setUp()
        self.addCleanup(f.doCleanups)
        handle = f.claim().handle
        deliveries, usage = DeliveryStore(f.database), UsageStore(f.database)
        self.addCleanup(deliveries.close)
        self.addCleanup(usage.close)

        async def db_calls(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        runtime = SimpleNamespace(
            jobs=f.jobs,
            _calls=db_calls,
            conversation_tasks=None,
            sender=None,
            services=AccountServices(),
            store=SimpleNamespace(transaction=f.tx, admitted=f.admission,
                authority=OwnerAuthority(account=f.account), clock=lambda: f.now),
            outbox=OfficialSendStore(deliveries, admission=f.admission, clock=lambda: f.now),
        )
        woken_calls = []

        async def fake_wake(endpoint, text, *, unit=''):
            woken_calls.append((endpoint, text, unit))
            await wake(endpoint, text, unit=unit)

        app = SimpleNamespace(
            logger=logging.getLogger(__name__),
            sandbox_manager=None,
            usage_store=usage,
            model_catalog=None,
            model_preferences=SimpleNamespace(get_explicit=lambda _: None,
                get_conversation_default=lambda _: None, get_scope_persona=lambda _: None),
            settings=SimpleNamespace(
                background_model='TEST_MODEL',
                background_effort='high',
                background_upstream_profile='',
                background_gateway_port=0,
            ),
        )
        app.settings = replace(settings, search_enabled=False, system_prompt='', style_examples='')
        app.model_catalog = ModelCatalog.from_json(
            '{"default":"TEST_MODEL","profiles":{"TEST_MODEL":{"provider":"openai",'
            '"model":"TEST_MODEL","api_key_required":false}}}', default_profile='TEST_MODEL', environ={})
        app.model_preferences = ModelPreferenceStore(None)
        app.self_files = None
        app.model_billing = None
        app.message_ledger, app.conversations = f.ledger, None
        app.skill_registry = SimpleNamespace(get=lambda _: None)
        fake_gateway(app)
        service = OfficialBackgroundAgents(runtime, f.token, app)
        wake = service.container_wake
        service.container_wake = fake_wake
        store = Schedules(f.tx, clock=lambda: f.now)
        source = dict(
            account_key=f.account.key,
            endpoint_key=f.endpoint.key,
            actor_key=f.actor.key,
            scope_key=f.endpoint.scope.key,
            source_execution_id=handle.execution_id,
            profile='TEST_MODEL',
            canonical_message_id=f.message.canonical_message_id,
            native_message_id='TEST_INPUT',
            endpoint_generation=1,
            route_epoch=1,
        )
        with f.tx() as cursor:
            observe_ready(cursor, f.token, {'d': {'user': {'id': 'TEST_BOT'}}}, f.now)
            daily = store.create(cursor, source, kind='turn', text='用 history 总结昨晚群聊发群日报', cron='0 9 * * *')

        due = daily['next_at']
        f.now = due
        service.schedules.next_scan = 0
        requests = []
        async def completion(**kwargs):
            requests.append(kwargs)
            return model_response('TEST scheduled answer', [], kwargs)

        with patch('src.plugins.ai_chat.agent_loop._create_completion', new=completion):
            await service.schedules.tick()
            await asyncio.gather(*service.schedules.turns.values())
        self.assertEqual(len(requests), 1)
        expected = (Path(__file__).parent / 'fixtures/qq_official/system_prompt.txt').read_text('utf-8')
        self.assertEqual([m for m in requests[0]['messages'] if m['role'] == 'system'],
                         [{'role': 'system', 'content': expected}])
        self.assertEqual(len(woken_calls), 1)
        self.assertEqual(woken_calls[0][0], f.endpoint)
        self.assertIn('用 history 总结昨晚群聊发群日报', woken_calls[0][1])
        updated = f.query('SELECT next_at, last_error FROM schedules WHERE id=%s', (daily['id'],))[0]
        self.assertGreater(updated['next_at'], due)
        self.assertEqual(updated['last_error'], '')

    async def test_running_turn_holds_up_neither_the_scan_nor_reminders(self):
        now, scans = 1_000_000, []
        fired = {1: ('TEST_ENDPOINT', 1, 'TEST patrol', ''), 2: None}
        release, finished = asyncio.Event(), []

        async def slow_wake(endpoint, text, *, unit=''):
            await release.wait()
            finished.append(unit)

        async def calls(fn, *args):
            return fn(*args)

        cursor = SimpleNamespace(execute=lambda *_: SimpleNamespace(fetchall=lambda: [{'id': 1}, {'id': 2}]))
        agents = SimpleNamespace(clock=lambda: now, calls=calls, container_wake=slow_wake,
            token=SimpleNamespace(account_key='TEST_ACCOUNT'), app=SimpleNamespace(logger=logging.getLogger(__name__)),
            runtime=SimpleNamespace(sender=None, store=SimpleNamespace(transaction=lambda: nullcontext(cursor))))
        schedules = ScheduleRuntime(agents)

        def fire(identifier, _):
            scans.append(identifier)
            return fired[identifier]
        schedules.fire = fire
        for _ in range(2):
            schedules.next_scan = 0
            await asyncio.wait_for(schedules.tick(), 1)
        self.assertEqual(scans, [1, 2, 2])  # The patrol is not started twice; the reminder still goes out.
        release.set()
        await asyncio.gather(*schedules.turns.values())
        self.assertEqual((finished, schedules.turns), (['schedule-1'], {}))

        release.clear()
        schedules.next_scan = 0
        await schedules.tick()
        await schedules.close()
        self.assertEqual((finished, schedules.turns), (['schedule-1'], {}))
