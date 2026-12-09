"""Production agent/gateway composition; real DB, files and HTTP, fake guest hop."""
from dataclasses import replace
import logging
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock

import httpx

from src.bot_storage.async_calls import DatabaseCalls
from src.plugins.ai_chat.adapters.qq_official.background_factory import background_agents as OfficialBackgroundAgents
from src.plugins.ai_chat.adapters.qq_official.host_config import HostConfiguration
from src.plugins.ai_chat.application.accounts import AccountServices
from src.plugins.ai_chat.application.gateway_router import build_gateway
from src.plugins.ai_chat.application.vm_lifecycle import VMLifecycle
from src.plugins.ai_chat.background_tools import workspace_owner
from src.plugins.ai_chat.config import settings
from src.plugins.ai_chat.model_catalog import ModelCatalog,ModelProfile
from src.plugins.ai_chat.storage.jobs import DurableJobStore
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from src.plugins.ai_chat.container_sandbox import ContainerSandboxManager
from tests import test_vm_credentials as credential_fixture
from tests.qq_official_outbox_fixture import OutboxFixture
from tests.test_job_gateway import free_port


class VMLifecycleTests(OutboxFixture,unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        await credential_fixture.VMCredentialTests.asyncSetUp(self)
        self.owner = workspace_owner(self.endpoint)
        self.manager.backend = 'vm'
        self.manager._all_metadata = AsyncMock(wraps=self.manager._all_metadata)
        jobs = DurableJobStore(self.database); self.addCleanup(jobs.close)
        calls = DatabaseCalls(); self.addAsyncCleanup(calls.close)
        runtime = SimpleNamespace(store=SimpleNamespace(transaction=self.tx,admitted=lambda *_:True,clock=lambda:self.now),
            jobs=jobs,_calls=calls,turn_locks={},
            services=AccountServices(host=SimpleNamespace(config=HostConfiguration(self.account))))
        profile = ModelProfile('TEST_MODEL','test','openai-chat','TEST_MODEL','https://example.invalid',api_key_required=False)
        app = SimpleNamespace(database=self.database,settings=replace(settings,background_gateway_port=free_port()),
            sandbox_manager=self.manager,logger=logging.getLogger(__name__),
            model_preferences=SimpleNamespace(get_explicit=lambda _:None, get_conversation_default=lambda _:None,
                get_scope_persona=lambda _:None),model_catalog=ModelCatalog({'TEST_MODEL':profile},default_profile='TEST_MODEL'),
            model_billing=None)
        app.db_call = calls
        app.job_gateway, app.gateway_router = build_gateway(app)
        self.manager.conversation_lifecycle = app.gateway_router
        self.addAsyncCleanup(app.job_gateway.close)
        await app.job_gateway.start()
        self.service = OfficialBackgroundAgents(runtime,self.token,app)
        self.addAsyncCleanup(self.service.close)
        await self.service.start()
        self.lifecycle = self.service.vm_lifecycle
        self.manager.conversation_lifecycle = self.lifecycle
        await self.lifecycle.restoring
        self.token_value = (self.guest/'token').read_text()
        self.client = httpx.AsyncClient(trust_env=False,headers={'Authorization':'Bearer '+self.token_value})
        self.addAsyncCleanup(self.client.aclose)
        self.url = f'http://127.0.0.1:{self.service.gateway.port}/vm/actions?request_id=TEST_STATUS'

    async def test_restart_restores_running_vm_and_api_works_without_any_job(self):
        self.assertIs(self.manager.conversation_lifecycle,self.lifecycle)
        self.assertEqual(self.service.gateway.channels,{})
        self.assertNotEqual((await self.client.get(self.url)).status_code,401)
        self.query('INSERT INTO conversation_settings(scope_key,stopped,stop_generation) VALUES (%s,TRUE,1)',
            (self.endpoint.scope.key,))
        self.assertNotEqual((await self.client.get(self.url)).status_code,401)

    async def test_stopping_revokes_persisted_and_inflight_authority(self):
        scope = await self.lifecycle.api.authorize(self.token_value)
        await self.lifecycle.stopping(self.owner,'s123456')
        self.assertTrue(scope.revoked)
        self.assertEqual((await self.client.get(self.url)).status_code,401)
        # An unregistered/removed VM must still be stoppable.
        await self.lifecycle.stopping('qqo:conversation:TEST_RETIRED','s654321')

    async def test_idle_stop_keeps_scopes_until_background_jobs_are_finished(self):
        guest_exec = self.manager._guest_exec.side_effect

        async def guest_exec_with_no_jobs(*args, **kwargs):
            if args[1] == '/run/current-system/sw/bin/systemctl':
                return 0, b'', b''
            return await guest_exec(*args, **kwargs)

        self.manager._guest_exec.side_effect = guest_exec_with_no_jobs
        from src.plugins.ai_chat.background_jobs import BackgroundJobs
        from src.plugins.ai_chat.ledger import MessageLedger
        from src.plugins.ai_chat.message_ir import MessageBody, TextNode
        ledger = MessageLedger(self.database); self.addCleanup(ledger.close)
        message = ledger.record_message(self.endpoint.scope,native_message_id='TEST_SOURCE',sender_native_user_id=self.actor.native_user_id,
            sender_display='TEST_OWNER',body=MessageBody((TextNode(0,'TEST'),)),occurred_at=self.now,actor=self.actor,source_endpoint=self.endpoint)
        jobs = BackgroundJobs(self.service.runtime.jobs,clock=lambda:self.now)
        source = dict(account_key=self.account.key,endpoint_key=self.endpoint.key,actor_key=self.actor.key,
            scope_key=self.endpoint.scope.key,source_execution_id=None,canonical_message_id=message.canonical_message_id,
            native_message_id='TEST_SOURCE',endpoint_generation=1,route_epoch=1)
        with self.tx() as cursor:
            row = jobs.submit(cursor,kind='TEST_AGENT',key='TEST_JOB',source=source,task='TEST',title='TEST',profile='TEST_MODEL')
        scope = await self.lifecycle.api.authorize(self.token_value)
        self.assertFalse(await self.lifecycle.stopping(self.owner,'s123456',automatic=True))
        self.assertFalse(scope.revoked)
        self.query("UPDATE background_jobs SET state='cancelled',finished_at=%s WHERE job_id=%s",(self.now,row['job_id']))
        self.assertTrue(await self.lifecycle.stopping(self.owner,'s123456',automatic=True))
        self.assertTrue(scope.revoked)

    async def test_boot_rotation_closes_old_scope_without_revalidating_old_token(self):
        scope = await self.lifecycle.api.authorize(self.token_value)
        self.boot.write_text('00000000-0000-4000-8000-000000000002')
        current = await self.lifecycle.ready(self.owner,'s123456')
        self.assertTrue(scope.revoked)
        self.assertEqual(current.token_generation,2)
        self.assertEqual((await self.client.get(self.url)).status_code,401)
        self.client.headers['Authorization'] = 'Bearer '+(self.guest/'token').read_text()
        self.assertNotEqual((await self.client.get(self.url)).status_code,401)

    async def test_stale_stop_cannot_revoke_replacement_vm(self):
        current = await self.calls(self.lifecycle.store.issue,self.endpoint,'s654321',credential_fixture.BOOT,expected_route=(1,1))
        await self.lifecycle.stopping(self.owner,'s123456')
        self.assertEqual(self.lifecycle.store.authenticate(current.token),current.source)

    async def test_close_detaches_only_its_own_hook_and_does_not_erase_boot_hash(self):
        replacement = object()
        self.manager.conversation_lifecycle = replacement
        await self.lifecycle.close()
        self.assertIs(self.manager.conversation_lifecycle,replacement)
        self.assertIsNone(self.query('SELECT revoked_at FROM platform_vm_sessions')[0]['revoked_at'])
        self.assertEqual((await self.client.get(self.url)).status_code,401)


class VMLifecycleFailureReportingTests(unittest.IsolatedAsyncioTestCase):
    def lifecycle(self):
        manager = SimpleNamespace(
            _metadata=AsyncMock(side_effect=RuntimeError('TEST_METADATA_FAILURE')),
            _save_metadata=Mock(),
            _guest_exec=AsyncMock(side_effect=RuntimeError('TEST_GUEST_QUERY_FAILURE')),
        )
        instance = object.__new__(VMLifecycle)
        instance.manager = manager
        instance.app = SimpleNamespace(logger=logging.getLogger('tests.test_vm_lifecycle'))
        instance.logger = instance.app.logger
        instance.closed = False
        instance.resident_sandboxes = set()
        instance.route = lambda owner: (object(), (1, 1))

        async def calls(function, *args):
            return function(*args)

        instance.calls = calls
        instance.credentials = SimpleNamespace(prepare=AsyncMock(return_value=object()))
        instance.api = SimpleNamespace(rotated=Mock())
        instance._disk_systemd_unit_count = Mock(return_value=0)
        instance.lease = SimpleNamespace(account_key='TEST_ACCOUNT')
        instance.app.gateway_router = SimpleNamespace(owns=AsyncMock())
        return instance

    async def test_metadata_guest_and_restore_failures_are_reported_and_safe(self):
        instance = self.lifecycle()
        with self.assertLogs('tests.test_vm_lifecycle', level='WARNING') as captured:
            await instance._set_resident_metadata('TEST_OWNER', 's123456', 1)
            await instance.ready('TEST_OWNER', 's123456')
        self.assertIn('VM resident metadata update failed', captured.output[0])
        self.assertTrue(any('VM resident metadata read failed' in line for line in captured.output))

        instance.manager._all_metadata = AsyncMock(return_value=[
            {'id': 's123456', 'owner_ref': 'qqo:conversation:TEST_ONE', 'resident_units': 0},
            {'id': 's654321', 'owner_ref': 'qqo:conversation:TEST_TWO', 'resident_units': 1},
        ])
        instance.manager._running = AsyncMock(return_value=False)
        instance.manager.start_owned = AsyncMock(side_effect=RuntimeError('TEST_BOOT_FAILURE'))
        instance.app.gateway_router.owns.side_effect = [RuntimeError('TEST_OWNERSHIP_FAILURE'), True]
        with self.assertLogs('tests.test_vm_lifecycle', level='WARNING') as captured:
            await instance.restore()
        self.assertTrue(any('VM credential restore failed' in line for line in captured.output))
        self.assertTrue(any('Resident container boot failed' in line for line in captured.output))

        instance.manager._all_metadata.side_effect = RuntimeError('TEST_SCAN_FAILURE')
        with self.assertLogs('tests.test_vm_lifecycle', level='WARNING') as captured:
            await instance.restore()
        self.assertIn('VM credential scan failed', captured.output[0])


class VMManagerLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = TemporaryDirectory(); self.addCleanup(directory.cleanup)
        self.manager = ContainerSandboxManager(root=directory.name,broker='/nonexistent')
        self.manager._metadata = AsyncMock(return_value={'id':'s123456'})
        self.manager._all_metadata = AsyncMock(return_value=[])
        self.manager._running = AsyncMock(return_value=False)
        self.manager._start,self.manager._stop,self.manager._remove = AsyncMock(),AsyncMock(),AsyncMock()
        self.manager._wait_guest = AsyncMock()
        self.manager._save_metadata = Mock()
        self.manager._guest_exec = AsyncMock(return_value=(0,b'',b''))
        self.hook = self.manager.conversation_lifecycle = SimpleNamespace(ready=AsyncMock(),stopping=AsyncMock(),starting=AsyncMock(),failed=AsyncMock(),stopped=AsyncMock())
        self.owner = 'qqo:conversation:TEST_GROUP'

    async def test_boot_and_already_running_call_ready_but_template_does_not(self):
        for running in (False,True):
            self.manager._running.return_value = running
            self.hook.ready.reset_mock()
            await self.manager.start_owned(self.owner,'s123456')
            self.hook.ready.assert_awaited_once_with(self.owner,'s123456')
        self.hook.ready.reset_mock()
        await self.manager.start_owned('qqo:template','s123456')
        self.hook.ready.assert_not_awaited()

    async def test_cleanup_honors_atomic_command_hold_before_guest_or_disk_io(self):
        self.hook.stopping.return_value = False
        self.manager._guest_exec.reset_mock(); self.manager._stop.reset_mock(); self.manager._remove.reset_mock()
        await self.manager.stop_owned(self.owner,'s123456',if_idle=True)
        await self.manager.destroy(self.owner,'s123456',if_unused=True)
        self.assertEqual(self.hook.stopping.await_count,2)
        self.manager._guest_exec.assert_not_awaited(); self.manager._stop.assert_not_awaited(); self.manager._remove.assert_not_awaited()

    async def test_create_failure_revokes_before_destroying_failed_vm(self):
        self.hook.ready.side_effect = PermissionError('TEST_DENIED')
        with self.assertRaises(PermissionError):
            await self.manager.create(self.owner)
        self.hook.stopping.assert_awaited_once()
        self.manager._stop.assert_awaited_once()
        self.manager._remove.assert_awaited_once()
        self.assertEqual(list(self.manager.root.glob('s??????')),[])

    async def test_stop_revokes_before_hypervisor_and_keeps_io_lock(self):
        self.manager._running.return_value = True
        seen = []
        async def stopping(owner,sid):
            self.assertTrue(self.manager._exec_locks[sid].locked())
            seen.append('revoke')
        async def stop(sid):
            seen.append('stop')
        self.hook.stopping.side_effect = stopping
        self.manager._stop.side_effect = stop
        await self.manager.stop_owned(self.owner,'s123456')
        self.assertEqual(seen,['revoke','stop'])
