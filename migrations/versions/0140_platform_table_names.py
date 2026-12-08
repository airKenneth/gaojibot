"""Rename shared platform tables without moving data or dependent objects."""
from alembic import op

revision = '0140_platform_table_names'
down_revision = '0139_platform_storage'
branch_labels = depends_on = None


TABLE_RENAMES = (
    ('qq_official_accounts', 'platform_accounts'),
    ('qq_official_endpoints', 'platform_endpoints'),
    ('qq_official_inbound_events', 'platform_inbound_events'),
    ('qq_official_inbound_dedup', 'platform_inbound_dedup'),
    ('qq_official_gateway_receipts', 'platform_gateway_receipts'),
    ('qq_official_messages', 'platform_messages'),
    ('qq_official_turn_executions', 'platform_turn_executions'),
    ('qq_official_vm_sessions', 'platform_vm_sessions'),
)

FUNCTION_REFERENCES = {
    'guard_proactive_observation': ('qq_official_inbound_events',),
    'protect_conversation_question': ('qq_official_turn_executions', 'qq_official_accounts'),
    'protect_link_reply': ('qq_official_inbound_events',),
    'protect_question_notice_plan': ('qq_official_endpoints',),
    'protect_question_notice_source': ('qq_official_accounts', 'qq_official_endpoints'),
}


def _current_schema(bind):
    return bind.exec_driver_sql('SELECT current_schema()').scalar_one()


def _relation_kind(bind, schema, name):
    row = bind.exec_driver_sql('''SELECT c.relkind FROM pg_class c
        JOIN pg_namespace n ON n.oid=c.relnamespace
        WHERE n.nspname=%s AND c.relname=%s''', (schema, name)).fetchone()
    return row[0] if row else None


def _check_rename_sources(bind, renames):
    schema = _current_schema(bind)
    for old, new in renames:
        kind = _relation_kind(bind, schema, old)
        if kind not in ('r', 'p'):
            raise RuntimeError(f'required source table is missing: {schema}.{old}')
        if _relation_kind(bind, schema, new) is not None:
            raise RuntimeError(f'rename target already exists: {schema}.{new}')


def _rewrite_functions(bind, *, reverse=False):
    schema = _current_schema(bind)
    forward = dict(TABLE_RENAMES)
    replacements = {new: old for old, new in forward.items()} if reverse else forward
    expected = {
        name: tuple(forward[table] if reverse else table for table in tables)
        for name, tables in FUNCTION_REFERENCES.items()
    }
    for name, names in expected.items():
        row = bind.exec_driver_sql('''SELECT p.prosrc, pg_get_functiondef(p.oid)
            FROM pg_proc p JOIN pg_namespace n ON n.oid=p.pronamespace
            WHERE n.nspname=%s AND p.proname=%s AND p.prokind='f' ''', (schema, name)).fetchone()
        if row is None:
            raise RuntimeError(f'required trigger function is missing: {schema}.{name}')
        source, definition = row
        for table in names:
            if table not in source:
                raise RuntimeError(f'{schema}.{name} does not reference expected table {table}')
            target = replacements[table]
            definition = definition.replace(table, target)
        bind.exec_driver_sql(definition.replace('%', '%%'))
        updated = bind.exec_driver_sql('''SELECT p.prosrc FROM pg_proc p
            JOIN pg_namespace n ON n.oid=p.pronamespace
            WHERE n.nspname=%s AND p.proname=%s AND p.prokind='f' ''', (schema, name)).scalar_one()
        if any(table in updated for table in names):
            raise RuntimeError(f'failed to update trigger function {schema}.{name}')

    obsolete = set(forward.values()) if reverse else set(forward)
    rows = bind.exec_driver_sql('''SELECT p.proname, p.prosrc FROM pg_proc p
        JOIN pg_namespace n ON n.oid=p.pronamespace
        WHERE n.nspname=%s AND p.prokind='f' ''', (schema,)).fetchall()
    remaining = [(name, table) for name, source in rows for table in obsolete if table in source]
    if remaining:
        name, table = remaining[0]
        raise RuntimeError(f'{schema}.{name} still references renamed table {table}')


def upgrade():
    bind = op.get_bind()
    schema = _current_schema(bind)
    _check_rename_sources(bind, TABLE_RENAMES)
    for old, new in TABLE_RENAMES:
        op.rename_table(old, new, schema=schema)
    op.execute(f'SET LOCAL search_path TO "{schema}",public')
    _rewrite_functions(bind)


def downgrade():
    bind = op.get_bind()
    schema = _current_schema(bind)
    reverse = tuple((new, old) for old, new in reversed(TABLE_RENAMES))
    _check_rename_sources(bind, reverse)
    for new, old in reverse:
        op.rename_table(new, old, schema=schema)
    op.execute(f'SET LOCAL search_path TO "{schema}",public')
    _rewrite_functions(bind, reverse=True)
