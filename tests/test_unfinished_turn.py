"""After a turn breaks off, the same person's next turn starts from the steps it had finished."""
from __future__ import annotations

from dataclasses import replace
import logging
from types import SimpleNamespace as NS
import time
import unittest
from unittest.mock import AsyncMock, patch

from src.bot_storage import DatabaseCalls
from src.plugins.ai_chat.application import ChatFailure
from src.plugins.ai_chat.application.platform_chat import PlatformChatService
from src.plugins.ai_chat.application.unfinished_turn import MAX_CHARS, finished_steps
from src.plugins.ai_chat.config import settings
from src.plugins.ai_chat.llm_gateway import LLMProviderError
from src.plugins.ai_chat.model_catalog import ModelCatalog, ModelProfile
from src.plugins.ai_chat.platform_types import InboundMessage, PlatformFeatures
from src.plugins.ai_chat.prompt_context import quote_evidence, unquote_evidence
from tests import test_tail_cache as tail_fixture
from tests.tool_loop_fixture import final, tool


def call(name, arguments):
    message = NS(content='', tool_calls=[NS(id='TEST_CALL', function=NS(name=name, arguments=arguments))],
                 extra_content={'google': {'thought_signature': 'TEST_SIGNATURE'}})
    return NS(choices=[NS(message=message)])


class UnfinishedTurnTests(unittest.IsolatedAsyncioTestCase):
    say = tail_fixture.TailCacheTests.say

    async def asyncSetUp(self):
        tail_fixture.TailCacheTests.setUp(self)
        calls = DatabaseCalls()
        self.addAsyncCleanup(calls.close)
        self.models = {name: ModelProfile(name=name, provider='test', protocol='openai-chat', model=name,
                                          base_url='http://127.0.0.1', api_key_required=False)
                       for name in ('TEST_MODEL', 'TEST_OTHER_MODEL')}
        vars(self.app).update(
            logger=logging.getLogger(__name__), db_call=calls, media_library=None,
            model_catalog=ModelCatalog(self.models, default_profile='TEST_MODEL'),
            settings=replace(settings, search_enabled=False),
            skill_registry=NS(prompt_index=lambda: '', get=lambda _: None),
            model_preferences=NS(get_explicit=lambda _: None, get_scope_default=lambda _: None,
                                 get_conversation_default=lambda _: None, get_scope_persona=lambda _: None),
            reasoning_preferences=NS(get_scope_member_default=lambda _: None, get_global_default=lambda: None))
        self.execute = AsyncMock(return_value='TEST price is 42 [1] <b>')
        self.service = PlatformChatService(
            self.app, scope_enabled=lambda _: True,
            registry_factory=lambda _: NS(definitions=lambda _: [tool('schedule_list')], execute=self.execute))

    async def ask(self, text, *outcomes, model='TEST_MODEL', actor=None, status=None):
        """One whole turn; returns its reply and every request the model got. The last outcome repeats."""
        self.actor, previous = actor or self.actor, self.actor
        trigger = self.say(text)
        self.actor, actor = previous, self.actor
        turn = self.journal.start_turn(self.scope, trigger_canonical_message_id=trigger.canonical_message_id,
                                       objective=text, provider='test', model=model)
        inbound = InboundMessage(
            endpoint=self.endpoint, actor=actor, event_id=None, native_message_id=trigger.native_message_id,
            sender_display='TEST_MEMBER', platform_role='', body=trigger.body, mentions_bot=True,
            reply_to_native_message_id=None, occurred_at=trigger.occurred_at, reply_credential=None)
        platform = NS(account=self.endpoint.account, endpoint=self.endpoint, features=PlatformFeatures(),
                      execution=None, media_session=None, application_services=None, progress=None,
                      progress_enabled=False, pending_media=[], recall_own_message=None)
        requests = []

        async def completion(**kwargs):
            from src.plugins.ai_chat.agent_loop import request_sink
            request_sink.get()(kwargs)
            requests.append(kwargs['messages'])
            outcome = outcomes[min(len(requests), len(outcomes)) - 1]
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        with (patch('src.plugins.ai_chat.agent_loop._create_completion', new=completion),
              patch('src.plugins.ai_chat.agent_loop._OUTAGE_WAIT_SECONDS', 0)):
            try:
                reply = await self.service.ask(inbound, platform, text, journal_turn_id=turn.turn_id,
                                               selected_profile_override=self.models[model])
            except ChatFailure as failure:
                reply, ended = failure.reply, 'crashed'
            else:
                ended = 'succeeded'
        self.journal.finish_turn(turn.turn_id, status=status or ended)
        return reply, requests

    async def break_off(self, text='TEST find the price', **kwargs):
        down = LLMProviderError('test', 503)
        reply, _ = await self.ask(text, call('schedule_list', '{"item": "TEST lamp"}'), down, **kwargs)
        return reply

    async def test_continuing_on_another_model_starts_from_the_finished_steps(self):
        self.assertIn('说声“继续”', await self.break_off())
        reply, requests = await self.ask('继续', final('TEST it costs 42'), model='TEST_OTHER_MODEL')
        self.assertEqual(reply, 'TEST it costs 42')
        self.execute.assert_awaited_once()
        shown = requests[0][-1]['content']
        self.assertIn('[上次没做完]', shown)
        self.assertIn(f'#{self.ids[0]}', shown)
        self.assertIn('你调用 schedule_list：{"item": "TEST lamp"}', shown)
        # The old number would name one of this turn's own sources; the wrapper is quoted only once.
        self.assertIn('结果：TEST price is 42 (1) &lt;b&gt;', shown)
        self.assertNotIn('TEST_SIGNATURE', str(requests))
        self.assertEqual([message['role'] for message in requests[0]].count('tool'), 0)

    async def test_several_failures_in_a_row_are_all_kept_until_an_answer(self):
        await self.break_off('TEST first try')
        self.execute.return_value = 'TEST second result'
        await self.break_off('TEST second try')
        down = LLMProviderError('test', 503)
        reply, _ = await self.ask('TEST third try', down)
        self.assertNotIn('继续', reply)
        _, requests = await self.ask('继续', final())
        shown = requests[0][-1]['content']
        self.assertLess(shown.index('TEST price is 42'), shown.index('TEST second result'))
        self.assertEqual(shown.count('TEST price is 42'), 1)
        self.service.carry._turns.clear()
        _, requests = await self.ask('TEST something else', final())
        self.assertNotIn('[上次没做完]', str(requests))

    async def test_someone_else_and_a_silent_turn_do_not_take_it(self):
        await self.break_off()
        other = replace(self.actor, native_user_id='TEST_OTHER')
        _, requests = await self.ask('继续', final(), actor=other)
        self.assertNotIn('[上次没做完]', str(requests))
        await self.ask('TEST chatter', final(), status='silence')
        self.service.carry._turns.clear()
        _, requests = await self.ask('继续', final())
        self.assertIn('[上次没做完]', str(requests))

    async def test_a_turn_that_was_stopped_or_is_too_old_or_cleared_is_left_alone(self):
        for label, prepare in (('stopped', None), ('old', time.time() + 86400 + 60), ('cleared', 'clear')):
            with self.subTest(label):
                await self.break_off(status='aborted' if label == 'stopped' else None)
                if prepare == 'clear':
                    self.journal.hide_history(self.scope)
                clock = prepare if isinstance(prepare, float) else time.time()
                with patch('src.plugins.ai_chat.application.unfinished_turn.time.time', return_value=clock):
                    _, requests = await self.ask('继续', final())
                self.assertNotIn('[上次没做完]', str(requests))
                self.service.carry._turns.clear()

    async def test_a_failure_before_any_tool_result_keeps_nothing(self):
        reply, _ = await self.ask('TEST question', LLMProviderError('test', 503))
        self.assertNotIn('继续', reply)
        _, requests = await self.ask('继续', final())
        self.assertNotIn('[上次没做完]', str(requests))

    async def test_a_long_turn_keeps_its_latest_steps(self):
        self.execute.side_effect = [f'TEST result {number} ' + 'x' * 5000 for number in range(12)]
        steps = [call('schedule_list', f'{{"page": {number}}}') for number in range(12)]
        await self.ask('TEST read it all', *steps, LLMProviderError('test', 503))
        _, requests = await self.ask('继续', final())
        shown = requests[0][-1]['content']
        self.assertIn('TEST result 11', shown)
        self.assertNotIn('TEST result 0 ', shown)
        self.assertRegex(shown, r'（更早的 \d+ 步略）')
        self.assertLess(len(shown), MAX_CHARS + 3000)


class FinishedStepsTests(unittest.TestCase):
    def test_only_this_turns_own_work_counts(self):
        earlier = [{'role': 'user', 'content': '[现在]\nTEST'}, {'role': 'tool', 'content': 'TEST earlier'},
                   {'role': 'assistant', 'content': 'TEST earlier answer'}]
        question = {'role': 'user', 'content': [{'type': 'text', 'text': '[现在]\nTEST with a picture'},
                                                {'type': 'image_url', 'image_url': {'url': 'TEST'}}]}
        self.assertEqual(finished_steps([*earlier, question]), [])
        work = [{'role': 'assistant', 'content': 'TEST plan', 'tool_calls': [
                    {'function': {'name': 'TEST_draw', 'arguments': '{}'}}]},
                {'role': 'tool', 'content': 'TEST drawn'},
                {'role': 'user', 'content': [{'type': 'text', 'text': 'TEST_HANDLE'},
                                             {'type': 'image_url', 'image_url': {'url': 'TEST'}}]},
                {'role': 'user', 'content': '[新消息]\nTEST in the chat log already'}]
        self.assertEqual(finished_steps([*earlier, question, *work]), [
            '你的说明：TEST plan', '你调用 TEST_draw：{}', '结果：TEST drawn',
            '随结果来的图片（已看过，这里没有原图）：TEST_HANDLE'])

    def test_quoted_text_comes_back_whole(self):
        text = 'TEST <a> & "b"\nlast'
        self.assertEqual(unquote_evidence(quote_evidence(text, 'tool_result', stable=True) + '\n\nTEST note'), text)
        self.assertEqual(unquote_evidence(text), text)


if __name__ == '__main__':
    unittest.main()
