from __future__ import annotations

import asyncio
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock

from src.plugins.ai_chat.application.chat_orchestrator import ChatOrchestrator, ChatPorts
from src.plugins.ai_chat.conversation_keys import conversation_key
from src.plugins.ai_chat.conversation_scope import ConversationScope
from src.plugins.ai_chat.platform_types import AccountKey, PlatformFeatures
from src.plugins.ai_chat.tasks import RunningTaskRegistry
from tests.test_platform_types import inbound


class PlatformChatOrchestratorTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.message = inbound()
        self.platform = SimpleNamespace(account=self.message.endpoint.account, features=PlatformFeatures())
        self.tasks = RunningTaskRegistry()
        self.profile = SimpleNamespace(provider_identity="TEST_PROVIDER", model="TEST_MODEL", name="TEST_PROFILE")
        self.agent = AsyncMock(return_value="测试回复")
        self.preferences = Mock(get_explicit=Mock(return_value=None))
        self.catalog = Mock(resolve_preference=Mock(return_value=self.profile))
        self.ledger = Mock(canonical_id_for_native=Mock(return_value=17))
        self.journal = Mock(start_turn=Mock(return_value=SimpleNamespace(turn_id=23)))
        self.ports = ChatPorts(
            conversation_id=conversation_key,
            endpoint_enabled=Mock(return_value=True),
            group_default_profile=Mock(return_value=None),
            reply_target_turn=Mock(return_value=None),
            record_trigger=Mock(return_value=17),
            current_turn_context=Mock(return_value="已核实的上下文"),
            drain_feedback=AsyncMock(return_value=[]),
            ask_agent=self.agent,
            is_silence_reply=lambda reply: False,
            journal_reply_text=str,
        )
        self.orchestrator = ChatOrchestrator(
            ports=self.ports, running_tasks=self.tasks, model_preferences=self.preferences,
            model_catalog=self.catalog, message_ledger=self.ledger, turn_journal=self.journal,
            logger=Mock(), prompt_version="TEST_PROMPT",
        )

    async def test_nonnumeric_turn_passes_structured_identity_to_the_agent(self):
        async def ask(message, platform, user_text, **kwargs):
            self.assertIs(message, self.message)
            self.assertIs(platform, self.platform)
            self.assertEqual(user_text, "问题")
            active = self.tasks.list_for_endpoint(message.endpoint, message.actor)
            self.assertEqual(len(active), 1)
            self.assertEqual(active[0].endpoint, message.endpoint)
            self.assertEqual(active[0].native_message_id, "TEST_MESSAGE")
            self.assertNotIn("event", kwargs)
            return "测试回复"
        self.agent.side_effect = ask
        result = await self.orchestrator.run(self.message, self.platform, "问题")
        self.assertEqual(result.reply, "测试回复")
        self.assertEqual(result.turn_id, 23)
        self.ledger.canonical_id_for_native.assert_called_once_with(
            self.message.scope, "TEST_MESSAGE", endpoint=self.message.endpoint,
        )
        self.assertEqual(self.tasks.list_all(), [])

    async def test_history_route_does_not_change_actual_endpoint_or_actor(self):
        canonical = ConversationScope("test-platform", "group", "TEST_GROUP")
        message = replace(self.message, canonical_scope=canonical)
        await self.orchestrator.run(message, self.platform, "问题")
        self.ports.endpoint_enabled.assert_called_once_with(message.endpoint)
        self.ledger.canonical_id_for_native.assert_called_once_with(
            canonical, "TEST_MESSAGE", endpoint=message.endpoint,
        )
        self.assertEqual(self.agent.await_args.args[:2], (message, self.platform))

    async def test_reply_target_model_is_inherited_without_simple_chat_rerouting(self):
        previous = SimpleNamespace(profile="TEST_OLD_PROFILE", provider="TEST_OLD_PROVIDER", model="TEST_OLD_MODEL")
        inherited = SimpleNamespace(provider_identity="TEST_INHERITED_PROVIDER", model="TEST_INHERITED_MODEL",
                                    name="TEST_INHERITED_PROFILE")
        self.ports.reply_target_turn.return_value = previous
        self.catalog.find_runtime.return_value = inherited
        self.orchestrator.simple_chat_profile = "TEST_SIMPLE_PROFILE"

        await self.orchestrator.run(self.message, self.platform, "问题")

        self.assertIs(self.agent.await_args.kwargs["selected_profile_override"], inherited)
        self.assertEqual(self.agent.await_args.kwargs["simple_chat_profile"], "")
        self.catalog.find_runtime.assert_called_once_with(
            profile=previous.profile, provider=previous.provider, model=previous.model,
        )

    async def test_group_default_prevents_inheriting_a_reply_target_model(self):
        previous = SimpleNamespace(profile="TEST_OLD_PROFILE", provider="TEST_OLD_PROVIDER", model="TEST_OLD_MODEL")
        selected = SimpleNamespace(provider_identity="TEST_GROUP_PROVIDER", model="TEST_GROUP_MODEL",
                                   name="TEST_GROUP_PROFILE")
        self.ports.group_default_profile.return_value = "TEST_GROUP_PROFILE"
        self.ports.reply_target_turn.return_value = previous
        self.catalog.resolve_preference.return_value = selected
        self.orchestrator.simple_chat_profile = "TEST_SIMPLE_PROFILE"

        await self.orchestrator.run(self.message, self.platform, "问题")

        self.ports.reply_target_turn.assert_not_called()
        self.assertIs(self.agent.await_args.kwargs["selected_profile_override"], selected)
        self.assertEqual(self.agent.await_args.kwargs["simple_chat_profile"], "")

    async def test_legacy_quota_rejection_does_not_register_or_call_the_agent(self):
        self.orchestrator.usage_store = SimpleNamespace(
            status=Mock(return_value=SimpleNamespace(allowed=False)),
        )

        result = await self.orchestrator.run(self.message, self.platform, "问题")

        self.assertIsNone(result.turn_id)
        self.assertIn("额度已经用完", result.reply)
        self.agent.assert_not_awaited()
        self.assertEqual(self.tasks.list_all(), [])

    async def test_wrong_account_rejected_before_any_storage_or_model_access(self):
        wrong = SimpleNamespace(account=AccountKey("qq-official", "TEST_OTHER_APP", "test"))
        with self.assertRaises(ValueError):
            await self.orchestrator.run(self.message, wrong, "问题")
        self.preferences.get_explicit.assert_not_called()
        self.ledger.canonical_id_for_native.assert_not_called()
        self.agent.assert_not_awaited()
        self.assertEqual(self.tasks.list_all(), [])

    async def test_interrupted_journal_failure_is_reported_without_masking_cancellation(self):
        self.agent.side_effect = asyncio.CancelledError()
        lifecycle = SimpleNamespace(
            assert_current=AsyncMock(), begin=AsyncMock(return_value=23),
            interrupted=AsyncMock(side_effect=RuntimeError('TEST_JOURNAL_FAILURE')),
        )
        with self.assertRaises(asyncio.CancelledError):
            await self.orchestrator.run(
                self.message, self.platform, '问题', durable_lifecycle=lifecycle,
            )
        self.orchestrator.logger.warning.assert_called_once()
        self.assertIn('Could not record interrupted turn', self.orchestrator.logger.warning.call_args.args[0])

    async def test_exception_cleans_registration_and_finishes_journal(self):
        self.agent.side_effect = RuntimeError("TEST_FAILURE")
        with self.assertRaisesRegex(RuntimeError, "TEST_FAILURE"):
            await self.orchestrator.run(self.message, self.platform, "问题")
        self.assertEqual(self.tasks.list_all(), [])
        self.assertEqual(self.journal.finish_turn.call_args.kwargs["status"], "crashed")
