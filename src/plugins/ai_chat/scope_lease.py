from src.bot_storage import StoreCursor


class ScopeLeaseBusy(RuntimeError):
    pass


def lock_scope(cursor: StoreCursor, scope: str) -> None:
    cursor.execute('INSERT INTO scope_leases(scope_key) VALUES (%s) ON CONFLICT DO NOTHING', (scope,))
    cursor.execute('SELECT scope_key FROM scope_leases WHERE scope_key=%s FOR UPDATE', (scope,))


def claim_scope(cursor: StoreCursor, scope: str, owner: str, *, now: int, until: int) -> int:
    lock_scope(cursor, scope)
    row = cursor.execute('''UPDATE scope_leases SET lease_owner=%s, expires_at=%s, lease_generation=lease_generation+1
        WHERE scope_key=%s AND expires_at<=%s RETURNING lease_generation''', (owner, until, scope, now)).fetchone()
    if row is None:
        raise ScopeLeaseBusy('scope_lease_busy')
    return row['lease_generation']


def renew_scope(cursor: StoreCursor, scope: str, owner: str, generation: int, *, now: int, until: int) -> None:
    result = cursor.execute('''UPDATE scope_leases SET expires_at=%s
        WHERE scope_key=%s AND lease_owner=%s AND lease_generation=%s AND expires_at>%s''',
        (until, scope, owner, generation, now))
    if not result.rowcount:
        raise ScopeLeaseBusy('scope_lease_lost')
