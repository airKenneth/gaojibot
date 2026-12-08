"""Rename the shared platform tables without losing rows or dependent objects."""
import hashlib
import unittest

import psycopg

from tests import test_qq_official_outbox_migration as fixture


RENAMES = (
    ('qq_official_accounts', 'platform_accounts', 'account_key'),
    ('qq_official_endpoints', 'platform_endpoints', 'endpoint_key'),
    ('qq_official_inbound_events', 'platform_inbound_events', 'inbox_id'),
    ('qq_official_inbound_dedup', 'platform_inbound_dedup', 'dedup_key'),
    ('qq_official_gateway_receipts', 'platform_gateway_receipts', 'account_key,session_id,seq'),
    ('qq_official_messages', 'platform_messages', 'message_id'),
    ('qq_official_turn_executions', 'platform_turn_executions', 'execution_id'),
    ('qq_official_vm_sessions', 'platform_vm_sessions', 'endpoint_key'),
)


class PlatformTableNamesMigrationTests(unittest.TestCase):
    def setUp(self):
        self.schema = fixture.owned_schema()
        self.addCleanup(fixture.drop, self.schema)
        fixture.migrate(self.schema, '0139_platform_storage')

    @staticmethod
    def dependent_objects(db):
        schema = db.execute('SELECT current_schema()').fetchone()[0]
        return (
            db.execute("""SELECT oid,relname FROM pg_class
                WHERE relnamespace=%s::regnamespace AND relkind IN ('i','I') ORDER BY oid""",
                (schema,)).fetchall(),
            db.execute("""SELECT conname,contype,conrelid,confrelid,conindid,conkey,confkey,convalidated
                FROM pg_constraint WHERE connamespace=%s::regnamespace ORDER BY conrelid,conname""",
                (schema,)).fetchall(),
            db.execute("""SELECT oid,relname FROM pg_class
                WHERE relnamespace=%s::regnamespace AND relkind='S' ORDER BY oid""",
                (schema,)).fetchall(),
            db.execute("""SELECT t.oid,t.tgrelid,t.tgname,t.tgfoid,t.tgtype,t.tgenabled
                FROM pg_trigger t JOIN pg_class c ON c.oid=t.tgrelid
                WHERE c.relnamespace=%s::regnamespace AND NOT t.tgisinternal
                ORDER BY t.oid""", (schema,)).fetchall(),
        )

    @staticmethod
    def table_rows(db, name, order_by):
        return db.execute(f'SELECT row_to_json(t) FROM "{name}" t ORDER BY {order_by}').fetchall()

    @staticmethod
    def relation_names(db, names):
        return {name for name, in db.execute("""SELECT relname FROM pg_class
            WHERE relnamespace=current_schema()::regnamespace AND relname=ANY(%s)""", (list(names),))}

    def seed(self, db):
        account, endpoint, inbox = 'TEST_ACCOUNT', 'TEST_ENDPOINT', 'TEST_INBOX'
        native_message = 'TEST_NATIVE_MESSAGE'
        db.execute("""INSERT INTO qq_official_accounts
            (account_key,platform,enabled,gateway_state,created_at,updated_at)
            VALUES (%s,'qq-official',TRUE,'idle',10,10)""", (account,))
        db.execute("""INSERT INTO qq_official_endpoints
            (endpoint_key,account_key,kind,native_conversation_id,canonical_scope_key,
             binding_state,membership_state,created_at,updated_at)
            VALUES (%s,%s,'group','TEST_CHANNEL','TEST_SCOPE','active','present',10,10)""",
            (endpoint, account))
        db.execute("""INSERT INTO qq_official_inbound_events
            (inbox_id,account_key,endpoint_key,endpoint_generation,route_epoch,event_type,
             native_message_id,status,echo_state,received_at,created_at,updated_at)
            VALUES (%s,%s,%s,1,1,'MESSAGE_CREATE',%s,'pending','not_echo',10,10,10)""",
            (inbox, account, endpoint, native_message))
        db.execute("""INSERT INTO qq_official_inbound_dedup
            (dedup_key,account_key,key_kind,endpoint_key,native_id,inbox_id,created_at)
            VALUES (%s,%s,'message',%s,%s,%s,10)""",
            (hashlib.sha256(b'TEST_DEDUP').hexdigest(), account, endpoint, native_message, inbox))
        db.execute("""INSERT INTO qq_official_gateway_receipts
            (account_key,session_id,seq,event_type,disposition,inbox_id,received_at)
            VALUES (%s,'TEST_SESSION',1,'MESSAGE_CREATE','inbox',%s,10)""", (account, inbox))
        db.execute("""INSERT INTO qq_official_messages
            (message_id,account_key,endpoint_key,native_message_id,direction,inbox_id,created_at)
            VALUES ('TEST_PLATFORM_MESSAGE',%s,%s,%s,'inbound',%s,10)""",
            (account, endpoint, native_message, inbox))
        db.execute("""INSERT INTO qq_official_turn_executions
            (execution_id,account_key,endpoint_key,requester_actor_key,inbox_id,canonical_message_id,
             source_native_message_id,scope_key,endpoint_generation,route_epoch,account_fencing_epoch,
             worker_owner,job_lease_generation,state,input_digest,result_purpose,execution_kind,
             deadline_at,created_at,updated_at)
            VALUES (%s,%s,%s,'TEST_ACTOR',%s,1,%s,'TEST_SCOPE',1,1,1,
                    'TEST_WORKER',1,'prepared',%s,'final','chat',30,10,10)""",
            ('b' * 32, account, endpoint, inbox, native_message, 'c' * 64))
        db.execute("""INSERT INTO qq_official_vm_sessions
            (endpoint_key,sandbox_id,boot_id,token_hash,token_generation,account_epoch,
             endpoint_generation,route_epoch,created_at,updated_at)
            VALUES (%s,'TEST_SANDBOX','TEST_BOOT',%s,1,1,1,1,10,10)""",
            (endpoint, 'd' * 64))

    def test_upgrade_preserves_all_tables_data_and_dependent_objects_then_downgrades(self):
        with fixture.connect(self.schema) as db:
            self.seed(db)
            before_rows = {
                old: self.table_rows(db, old, order)
                for old, _, order in RENAMES
            }
            before_objects = self.dependent_objects(db)

        fixture.migrate(self.schema, 'head')
        with fixture.connect(self.schema) as db:
            self.assertEqual(self.relation_names(db, [old for old, _, _ in RENAMES]), set())
            self.assertEqual(self.relation_names(db, [new for _, new, _ in RENAMES]),
                             {new for _, new, _ in RENAMES})
            after_rows = {
                old: self.table_rows(db, new, order)
                for old, new, order in RENAMES
            }
            self.assertEqual(after_rows, before_rows)
            self.assertEqual(self.dependent_objects(db), before_objects)
            with self.assertRaises(psycopg.IntegrityError):
                with db.transaction():
                    db.execute("""INSERT INTO platform_endpoints
                        (endpoint_key,account_key,kind,native_conversation_id,canonical_scope_key,created_at,updated_at)
                        VALUES ('TEST_BAD_ENDPOINT','TEST_MISSING_ACCOUNT','group','TEST_CHANNEL','TEST_SCOPE',10,10)""")
            with self.assertRaisesRegex(psycopg.errors.RaiseException, 'proactive_source_mismatch'):
                with db.transaction():
                    db.execute('INSERT INTO qq_official_proactive_observations DEFAULT VALUES')
            self.assertEqual(db.execute('SELECT version_num FROM alembic_version').fetchone(),
                             ('0140_platform_table_names',))

        fixture.migrate(self.schema, '0139_platform_storage', downgrade=True)
        with fixture.connect(self.schema) as db:
            self.assertEqual(self.relation_names(db, [new for _, new, _ in RENAMES]), set())
            self.assertEqual(self.relation_names(db, [old for old, _, _ in RENAMES]),
                             {old for old, _, _ in RENAMES})
            restored_rows = {
                old: self.table_rows(db, old, order)
                for old, _, order in RENAMES
            }
            self.assertEqual(restored_rows, before_rows)
            self.assertEqual(self.dependent_objects(db), before_objects)
            self.assertEqual(db.execute('SELECT version_num FROM alembic_version').fetchone(),
                             ('0139_platform_storage',))

    def test_upgrade_refuses_missing_source_before_renaming_any_table(self):
        with fixture.connect(self.schema) as db:
            db.execute('DROP TABLE qq_official_vm_sessions')
        with self.assertRaisesRegex(RuntimeError, 'required source table is missing'):
            fixture.migrate(self.schema, 'head')
        with fixture.connect(self.schema) as db:
            self.assertIn('qq_official_accounts', self.relation_names(db, ('qq_official_accounts',)))
            self.assertNotIn('platform_accounts', self.relation_names(db, ('platform_accounts',)))

    def test_upgrade_refuses_existing_target_before_renaming_any_table(self):
        with fixture.connect(self.schema) as db:
            db.execute('CREATE TABLE platform_vm_sessions (test_value TEXT)')
        with self.assertRaisesRegex(RuntimeError, 'rename target already exists'):
            fixture.migrate(self.schema, 'head')
        with fixture.connect(self.schema) as db:
            self.assertIn('qq_official_accounts', self.relation_names(db, ('qq_official_accounts',)))
            self.assertNotIn('platform_accounts', self.relation_names(db, ('platform_accounts',)))

    def test_downgrade_refuses_existing_old_name_before_renaming_any_table(self):
        fixture.migrate(self.schema, 'head')
        with fixture.connect(self.schema) as db:
            db.execute('CREATE TABLE qq_official_vm_sessions (test_value TEXT)')
        with self.assertRaisesRegex(RuntimeError, 'rename target already exists'):
            fixture.migrate(self.schema, '0139_platform_storage', downgrade=True)
        with fixture.connect(self.schema) as db:
            self.assertIn('platform_accounts', self.relation_names(db, ('platform_accounts',)))
            self.assertNotIn('qq_official_accounts', self.relation_names(db, ('qq_official_accounts',)))
