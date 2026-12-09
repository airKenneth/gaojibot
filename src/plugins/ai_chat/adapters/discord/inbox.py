"""Discord transport evidence joins the shared inbox/ledger transaction."""
import json
import time
from functools import partial

from src.discord_api.events import Message, Ready, parse_dispatch
from src.discord_api.gateway import GatewaySession
from ...application import peer_bots
from ...application.conversation_control import ingest as ingest_control
from ...conversation_keys import account_job_kind
from ...message_ir import render_prompt_text
from ...platform_types import ActorKey, EndpointKey
from ...platform_delivery.inbox import Acceptance, InboxStore, write_to_ledger
from ...platform_delivery.identity_store import observe_identity
from ...platform_delivery.store import IngressError, activate_route


class DiscordInbox(InboxStore):
    payload_retention_seconds = 86400

    def __init__(self, database, *, identity, ledger, jobs, cache=None, clock=time.time):
        super().__init__(database, clock=clock)
        self.identity, self.ledger, self.jobs, self.cache = identity, ledger, jobs, cache

    def admitted(self, cursor, endpoint, actor=None):
        if not self.identity.admitted(endpoint, actor):
            return False
        row = cursor.execute("""SELECT binding_state,membership_state FROM platform_endpoints
            WHERE account_key=%s AND endpoint_key=%s""", (endpoint.account.key, endpoint.key)).fetchone()
        return bool(row and row['binding_state'] == 'active' and row['membership_state'] == 'present')

    def private_peers(self, token):
        with self.transaction() as cursor:
            self.epoch_guard(cursor, token)
            rows = cursor.execute('''SELECT DISTINCT ON (m.source_endpoint_key)
                m.source_endpoint_key,m.sender_actor_key FROM messages m
                JOIN platform_endpoints e ON e.endpoint_key=m.source_endpoint_key
                WHERE e.account_key=%s AND e.kind='private' AND e.binding_state='active'
                    AND e.membership_state='present' AND m.direction='inbound'
                ORDER BY m.source_endpoint_key,m.canonical_message_id''', (token.account_key,)).fetchall()
        return [(EndpointKey.parse(row['source_endpoint_key']), ActorKey.parse(row['sender_actor_key'])) for row in rows]

    def checkpoint(self, token):
        with self.transaction() as cursor:
            self.epoch_guard(cursor, token)
            row = cursor.execute("""SELECT session_id,durable_seq,gateway_resume_url
                FROM platform_accounts WHERE account_key=%s""", (token.account_key,)).fetchone()
            if row is None:
                raise IngressError('discord_account_missing')
            return GatewaySession(row['session_id'], row['durable_seq'], row['gateway_resume_url']) if row['session_id'] else None

    def on_session(self, token, session):
        # Non-None callbacks are transport observations, not a second checkpoint writer.
        if session is not None:
            return
        with self.transaction() as cursor:
            self.epoch_guard(cursor, token, for_update=True)
            cursor.execute("""UPDATE platform_accounts SET session_id=NULL,durable_seq=NULL,
                gateway_resume_url=NULL,gateway_state='connecting',updated_at=%s WHERE account_key=%s""",
                (int(self.clock()), token.account_key))

    def accept(self, event, *, token):
        account, now = self.identity.account, int(self.clock())
        if token.account_key != account.key:
            raise IngressError('discord_account_mismatch')
        decoded = self.identity.decode(event, now)
        with self.transaction() as cursor:
            self.epoch_guard(cursor, token, for_update=True)
            row = cursor.execute("""SELECT session_id,durable_seq,gateway_resume_url
                FROM platform_accounts WHERE account_key=%s""", (account.key,)).fetchone()
            if row is None:
                raise IngressError('discord_account_missing')
            if isinstance(event.data, Ready):
                if event.data.user.id != self.identity.bot_user_id:
                    raise IngressError('discord_ready_identity_mismatch')
                session, url = event.data.session_id, event.data.resume_gateway_url
            else:
                session, url = row['session_id'], row['gateway_resume_url']
            if not session:
                raise IngressError('discord_session_missing')
            prior = cursor.execute("""SELECT inbox_id FROM platform_gateway_receipts
                WHERE account_key=%s AND session_id=%s AND seq=%s""", (account.key, session, event.seq)).fetchone()
            if prior is not None:
                return Acceptance('duplicate', prior['inbox_id'], 'duplicate_sequence')
            if row['session_id'] == session and row['durable_seq'] is not None and event.seq <= row['durable_seq']:
                raise IngressError('discord_sequence_regressed')
            result = self._message(cursor, event, decoded, token, now) if decoded else Acceptance('skipped')
            cursor.execute("""INSERT INTO platform_gateway_receipts
                (account_key,session_id,seq,event_type,disposition,inbox_id,received_at)
                VALUES (%s,%s,%s,%s,%s,%s,%s)""", (account.key, session, event.seq, event.event_type,
                                            result.disposition, result.inbox_id, now))
            cursor.execute("""UPDATE platform_accounts SET session_id=%s,durable_seq=%s,gateway_resume_url=%s,
                gateway_state='active',updated_at=%s WHERE account_key=%s""", (session, event.seq, url, now, account.key))
            return result

    def latest_messages(self, token):
        """Each admitted endpoint's newest stored native message, where read-back starts."""
        with self.transaction() as cursor:
            self.epoch_guard(cursor, token)
            rows = cursor.execute("""SELECT DISTINCT ON (q.endpoint_key) q.endpoint_key,q.native_message_id
                FROM platform_messages q JOIN platform_endpoints e ON e.endpoint_key=q.endpoint_key
                WHERE q.account_key=%s AND e.binding_state='active' AND e.membership_state='present'
                ORDER BY q.endpoint_key,q.canonical_message_id DESC,q.native_message_id DESC""",
                (token.account_key,)).fetchall()
        return [(EndpointKey.parse(row['endpoint_key']), row['native_message_id']) for row in rows]

    def read_back(self, event, *, token):
        """A message read over REST joins the inbox like a gateway one, without a sequence checkpoint."""
        now = int(self.clock())
        decoded = self.identity.decode(event, now)
        if not decoded:
            return Acceptance('skipped')
        with self.transaction() as cursor:
            self.epoch_guard(cursor, token, for_update=True)
            return self._message(cursor, event, decoded, token, now)

    def _message(self, cursor, event, decoded, token, now):
        endpoint, account = decoded.endpoint, decoded.endpoint.account
        row = self._endpoint(cursor, endpoint, now)
        if row['binding_state'] == 'unbound':
            activate_route(cursor, endpoint, now)
            row = cursor.execute('SELECT * FROM platform_endpoints WHERE endpoint_key=%s', (endpoint.key,)).fetchone()
        if not self.admitted(cursor, endpoint, decoded.actor):
            return Acceptance('skipped', reason='not_admitted')
        aliases = self._aliases(account, endpoint, None, decoded.native_message_id)
        duplicate = self._duplicate(cursor, account, aliases, now, event_type=event.event_type,
            endpoint=endpoint, native_id=decoded.native_message_id, actor=decoded.actor,
            same_family=lambda a, b: a == b,
            matches_actor=lambda original, _account, actor: json.loads(original['payload_json'])['d']['author']['id'] == actor.native_user_id,
            admission=self.admitted, require_source=lambda *args: None)
        if duplicate:
            return duplicate
        inbox_id = self._insert(cursor, account, event.event_type, now, endpoint=endpoint,
            endpoint_row=row, native_id=decoded.native_message_id, payload=json.dumps(event.raw), echo='not_echo')
        self._save_aliases(cursor, account, aliases, inbox_id, now)
        ingested = write_to_ledger(cursor, inbox_id=inbox_id, account=account, endpoint=endpoint,
            endpoint_row=row, decoded=decoded, input_text=render_prompt_text(decoded.body), input_version=1,
            trigger_requested=decoded.mentions_bot, ledger=self.ledger, now=now,
            ledger_values=self._ledger_values, record_index=lambda *args: None,
            control=partial(ingest_control, authority=self.identity), allow_reply=_allow_reply)
        if self.cache is not None:
            self.cache.enqueue(cursor, endpoint, ingested.canonical_message_id, decoded.body, now)
        if ingested.reply_requested:
            self.jobs.enqueue(kind=account_job_kind('turn', account.key),
                idempotency_key='discord-turn:' + inbox_id, scope_key=endpoint.key,
                payload={'inbox_id': inbox_id}, max_attempts=1, resume_on_lease_loss=True,
                now=now, transaction_cursor=cursor)
        return Acceptance('inbox', inbox_id, ingested=ingested)

    @staticmethod
    def _ledger_values(cursor, decoded, scope_key):
        reference = decoded.reply_to_native_message_id
        target = cursor.execute("""SELECT q.native_message_id,q.direction FROM platform_messages q
            JOIN messages m ON m.canonical_message_id=q.canonical_message_id
            JOIN conversations c USING(conversation_id)
            WHERE q.account_key=%s AND q.endpoint_key=%s AND q.native_message_id=%s
            AND m.source_endpoint_key=%s AND c.scope_key=%s""",
            (decoded.endpoint.account.key, decoded.endpoint.key, reference, decoded.endpoint.key, scope_key)).fetchone() if reference else None
        reply = (target['native_message_id'], target['direction'] == 'outbound') if target else None
        return reply, (None, None), {'sender_display': peer_bots.display(decoded), 'body': decoded.body,
            'raw_event': {'source': 'discord', 'sender_is_bot': decoded.sender_is_bot}}

    def source_role(self, cursor, endpoint, actor, canonical, *, now):
        row = cursor.execute("""SELECT payload_json FROM platform_inbound_events
            WHERE account_key=%s AND endpoint_key=%s AND canonical_message_id=%s AND status='processed'
            AND payload_expires_at>%s""", (endpoint.account.key, endpoint.key, canonical, now)).fetchone()
        if row is None or row['payload_json'] is None:
            return ''
        raw = row['payload_json']
        event = parse_dispatch(json.loads(raw) if isinstance(raw, str) else raw)
        if not isinstance(event.data, Message):
            raise IngressError('discord_source_role_event_not_message')
        if event.data.author.id != actor.native_user_id:
            return ''
        return self.identity.role(event.data)

    def verify_author(self, token):
        with self.transaction() as cursor:
            self.epoch_guard(cursor, token)
            return observe_identity(cursor, token, lambda: self.identity.bot_user_id, int(self.clock()), 'self_api')


def _allow_reply(cursor, endpoint, decoded, now):
    return not (decoded.sender_is_bot and peer_bots.exchange_exhausted(cursor, endpoint.key, now))
