"""A quick follow-up continues the last turn; anything doubtful starts fresh."""
from dataclasses import replace
from types import SimpleNamespace
import time
import unittest
from unittest.mock import patch

from src.plugins.ai_chat.agent_loop import _build_messages
from src.plugins.ai_chat.application import turn_carry
from src.plugins.ai_chat.application.turn_carry import CarriedTurn, TurnCarry, model_key
from src.plugins.ai_chat.application.turn_context import turn_window
from src.plugins.ai_chat.message_ir import MessageBody, TextNode
from src.plugins.ai_chat.platform_types import ActorKey, EndpointKey, InboundMessage
from tests import test_tail_cache as tail_fixture

PROFILE = SimpleNamespace(name='TEST_PROFILE', provider_identity='TEST_PROVIDER', model='TEST_MODEL',
                          max_input_tokens=1_000_000)
TOOL_WORK = (
    {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'TEST_CALL', 'function': {'name': 'web_search'}}]},
    {'role': 'tool', 'tool_call_id': 'TEST_CALL', 'content': 'TEST search result'},
)
ANSWER = {'role': 'assistant', 'content': 'TEST answer'}


class TurnCarryTests(unittest.TestCase):
    say = tail_fixture.TailCacheTests.say
    start = tail_fixture.TailCacheTests.start

    def setUp(self):
        tail_fixture.TailCacheTests.setUp(self)
        self.carry = TurnCarry(self.app)

    def reply(self, turn, text='TEST answer'):
        message = self.ledger.record_message(
            self.scope, native_message_id=f'TEST_REPLY_{turn.turn_id}_{text}', sender_native_user_id='TEST_BOT',
            sender_display='gaoji', body=MessageBody((TextNode(0, text),)), occurred_at=2000,
            direction='outbound', source_endpoint=self.endpoint,
            actor=ActorKey(self.endpoint.account, 'bot', '', 'TEST_BOT'))
        self.journal.link_send(turn.turn_id, message.canonical_message_id, node_id=text)
        return message

    def begin(self, trigger, *, profile=PROFILE, system='TEST policy', blocks=None, endpoint=None):
        """Assemble a turn as the chat service does; returns its record, request and whether it continues."""
        endpoint = endpoint or self.endpoint
        turn = self.journal.start_turn(endpoint.scope, trigger_canonical_message_id=trigger.canonical_message_id,
                                       objective='TEST', provider='TEST_PROVIDER', model=profile.model)
        inbound = InboundMessage(
            endpoint=endpoint, actor=replace(self.actor, identity_namespace=endpoint.native_conversation_id),
            event_id=None, native_message_id=trigger.native_message_id, sender_display='TEST_MEMBER',
            platform_role='', body=trigger.body, mentions_bot=True, reply_to_native_message_id=None,
            occurred_at=trigger.occurred_at, reply_credential=None)
        pieces = turn_window(self.app, inbound, profile, journal_turn_id=turn.turn_id)[0]
        record, newer = self.carry.begin(inbound, CarriedTurn(
            turn_ids=(turn.turn_id,), model=model_key(profile), system_prompt=system,
            base_count=2 * len(pieces) + 1, blocks=blocks or {'memory': 'TEST memory', 'background': 'TEST jobs'}))
        request = _build_messages(
            trigger.rendered_text, system_prompt=system, prior=record.messages if newer is not None else (),
            group_context=pieces if newer is None else newer)
        return SimpleNamespace(turn=turn, record=record, request=request, continues=newer is not None, scope=endpoint.scope)

    def finish(self, step, *work, profile=PROFILE, answered_by='TEST_MODEL', **ending):
        transcript = [*step.request[1:], *work, ANSWER]
        self.carry.keep(step.scope.key, step.record, transcript, profile, answered_by)
        self.journal.finish_turn(step.turn.turn_id, **{'status': 'succeeded', **ending})
        return transcript

    def first_turn(self, **kwargs):
        self.say('TEST old history')
        step = self.begin(self.say('TEST first question'))
        self.finish(step, *TOOL_WORK, **kwargs)
        return step

    def follow_up(self, **kwargs):
        return self.begin(self.say('TEST second question'), **kwargs)

    def test_follow_up_keeps_tool_results_and_appends_only_what_is_new(self):
        self.say('TEST old history')
        first = self.begin(self.say('TEST first question'))
        during = self.say('TEST chatter nobody showed the model')
        merged = self.say('TEST message merged mid-turn')
        sent = self.reply(first.turn)
        first.record = replace(first.record, shown_ids=first.record.shown_ids | {merged.canonical_message_id})
        transcript = self.finish(first, *TOOL_WORK)
        self.say('TEST chatter after the answer')
        second = self.follow_up()
        self.assertTrue(second.continues)
        self.assertEqual(second.request[1:1 + len(transcript)], transcript)
        added = second.request[1 + len(transcript):]
        self.assertEqual([message['role'] for message in added], ['user', 'assistant', 'user'])
        newer = added[0]['content']
        self.assertIn(during.rendered_text, newer)
        self.assertIn('TEST chatter after the answer', newer)
        self.assertIn(f'#{sent.canonical_message_id}「TEST answer」', newer)
        for shown in ('TEST first question', merged.rendered_text, 'TEST second question', 'TEST old history'):
            self.assertNotIn(shown, newer)
        self.assertIn('TEST second question', added[-1]['content'])

        # A third turn continues the whole chain and still repeats nothing.
        transcript = self.finish(second)
        late = self.reply(first.turn, 'TEST late receipt')
        third = self.begin(self.say('TEST third question'))
        self.assertTrue(third.continues)
        self.assertEqual(third.request[1:1 + len(transcript)], transcript)
        self.assertIn('TEST search result', str(third.request))
        newer = third.request[1 + len(transcript)]['content']
        self.assertIn(f'#{late.canonical_message_id}「TEST late re', newer)
        self.assertNotIn('TEST chatter after the answer', newer)

    def test_source_numbers_the_user_saw_are_shown_with_the_receipt(self):
        first = self.first_turn()
        self.reply(first.turn, 'TEST answer [1]\n\n来源：\n1. TEST page\nhttps://example.test/3')
        newer = self.follow_up().request[-3]['content']
        self.assertIn('对方看到的来源编号：\n1. TEST page\nhttps://example.test/3', newer)

    def test_nothing_said_in_between_adds_no_chat_piece(self):
        first = self.first_turn()
        second = self.follow_up()
        self.assertTrue(second.continues)
        self.assertEqual(len(second.request), len(first.request) + len(TOOL_WORK) + 2)

    def test_only_changed_blocks_are_shown_again_and_emptied_ones_say_so(self):
        self.first_turn()
        self.assertEqual(self.carry.changed(self.scope.key, {
            'memory': 'TEST memory', 'background': 'TEST jobs finished', 'ops': 'TEST rule',
        }), {'memory': '', 'background': 'TEST jobs finished', 'ops': 'TEST rule'})
        emptied = self.carry.changed(self.scope.key, {'memory': '', 'background': 'TEST jobs', 'ops': ''})
        self.assertIn('已经清空', emptied['memory'])
        self.assertEqual((emptied['background'], emptied['ops']), ('', ''))

    def test_another_conversation_never_sees_it(self):
        self.first_turn()
        other = EndpointKey(self.endpoint.account, 'group', 'TEST_OTHER_GROUP')
        step = self.begin(self.say('TEST elsewhere', endpoint=other), endpoint=other)
        self.assertFalse(step.continues)
        self.assertNotIn('TEST search result', str(step.request))

    def test_changed_model_or_system_prompt_starts_fresh_but_effort_may_differ(self):
        self.first_turn()
        for changed in (dict(profile=SimpleNamespace(**{**vars(PROFILE), 'model': 'TEST_NEW_MODEL'})),
                        dict(system='TEST new persona')):
            with self.subTest(changed=changed):
                self.assertFalse(self.follow_up(**changed).continues)
        effort = SimpleNamespace(**vars(PROFILE), reasoning_effort='low')
        self.assertTrue(self.follow_up(profile=effort).continues)

    def test_old_failed_cleared_and_hidden_turns_start_fresh(self):
        def clear():
            self.store.set_tail_after(self.scope.key, self.ids[-1])

        cases = {
            'old': (dict(finished_at=int(time.time()) - turn_carry.WINDOW_SECONDS - 5), None),
            'crashed': (dict(status='crashed'), None),
            'cleared': ({}, clear),
            'hidden': ({}, lambda: self.journal.hide_history(self.scope)),
        }
        for name, (ending, between) in cases.items():
            with self.subTest(name):
                self.first_turn(**ending)
                if between:
                    between()
                step = self.follow_up()
                self.assertFalse(step.continues)
                self.assertNotIn('TEST search result', str(step.request))

    def test_a_failed_turn_in_between_does_not_lose_the_one_before(self):
        self.first_turn()
        failed = self.follow_up()
        self.journal.finish_turn(failed.turn.turn_id, status='crashed')
        retry = self.begin(self.say('TEST asked again'))
        self.assertTrue(retry.continues)
        self.assertIn('TEST second question', retry.request[-3]['content'])

    def test_what_cannot_be_continued_is_dropped_with_its_reason(self):
        big = {**TOOL_WORK[1], 'content': '查' * (turn_carry.MAX_TOKENS + 1)}
        picture = {'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + 'A' * 4000}}]}
        cases = {
            'over': (dict(), (TOOL_WORK[0], big)),
            'another model': (dict(answered_by='TEST_FALLBACK'), TOOL_WORK),
            'tool loop': (dict(), ({'role': 'system', 'content': 'TEST wrap up'},)),
            'pictures': (dict(), (picture,)),
        }
        for reason, (kwargs, work) in cases.items():
            with self.subTest(reason), patch.object(turn_carry, 'MAX_BYTES', 3000 if reason == 'pictures' else 10**9), \
                    self.assertLogs(turn_carry.logger, 'INFO') as logs:
                self.first_turn()
                self.finish(self.follow_up(), *work, **kwargs)
                self.assertIn(reason, logs.output[-1])
                self.assertFalse(self.follow_up().continues)

    def test_small_context_models_carry_less(self):
        small = SimpleNamespace(**{**vars(PROFILE), 'max_input_tokens': 12_000})
        step = self.begin(self.say('TEST first question'), profile=small)
        self.finish(step, TOOL_WORK[0], {**TOOL_WORK[1], 'content': '查' * 3000}, profile=small)
        self.assertFalse(self.follow_up(profile=small).continues)


if __name__ == '__main__':
    unittest.main()
