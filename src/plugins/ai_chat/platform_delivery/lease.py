"""Single-instance PostgreSQL advisory lock and transactional account epoch fence."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import logging
import re
import secrets
import threading
import time
from collections.abc import Callable
import weakref

import psycopg
from psycopg import sql

from src.bot_storage.database import DatabaseError, StoreCursor
from src.plugins.ai_chat.platform_types import AccountKey


# Bound the dedicated lease connection's initial TCP establishment.
LEASE_CONNECT_TIMEOUT_SECONDS = 3
# Bound TCP failure detection for an established dedicated lease connection.
LEASE_TCP_USER_TIMEOUT_MILLISECONDS = 15000
# Prevent lease-acquisition queries from holding the dedicated connection too long.
LEASE_STATEMENT_TIMEOUT_SECONDS = 3
# Prevent waiting too long for the account row lock during lease acquisition.
LEASE_ROW_LOCK_TIMEOUT_SECONDS = 1
# Keep the lease TCP connection alive during otherwise idle account ownership.
LEASE_TCP_KEEPALIVES_IDLE_SECONDS = 10
# Retry TCP keepalive probes at the existing five-second cadence.
LEASE_TCP_KEEPALIVES_INTERVAL_SECONDS = 5


class LeaseUnavailable(RuntimeError):
    """Fixed diagnostic; never includes DSN, account, session, or DB exception."""


class LeaseRetryable(LeaseUnavailable):
    """Transient storage failure; retry only with a fresh lease instance."""


class LeaseLost(LeaseUnavailable):
    """The caller must stop gateway intake/dispatch; this token cannot recover."""


def transient_database_error(error: BaseException) -> bool:
    while isinstance(error, DatabaseError) and error.__cause__ is not None:
        error = error.__cause__
    if not isinstance(error, psycopg.Error):
        return False
    code = error.sqlstate
    return ((code is None and isinstance(error, (psycopg.OperationalError, psycopg.InterfaceError)))
            or (code is not None and (code.startswith("08") or code in {
                "25006", "40001", "40P01", "53300", "55P03", "57014", "57P01", "57P02", "57P03",
            })))


@dataclass(frozen=True, slots=True, weakref_slot=True, eq=False)
class LeaseToken:
    account_key: str = field(repr=False)
    epoch: int
    holder_id: str = field(repr=False)
    backend_pid: int = field(repr=False)
    advisory_key: int = field(repr=False)


_issued: weakref.WeakValueDictionary[str, LeaseToken] = weakref.WeakValueDictionary()
_issued_lock = threading.RLock()


def advisory_key_for(account: AccountKey) -> int:
    if (not isinstance(account, AccountKey) or account.platform == "onebot-v11"
            or not 1 <= len(account.key.encode("utf-8")) <= 512):
        raise LeaseUnavailable("Invalid official lease account")
    digest = hashlib.sha256(b"gaoji:qq-official:account-lease:v1\0" + account.key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=True)


def _lock_parts(key: int) -> tuple[int, int]:
    unsigned = key & ((1 << 64) - 1)
    return unsigned >> 32, unsigned & ((1 << 32) - 1)


def _locally_current(token: LeaseToken) -> bool:
    if not isinstance(token, LeaseToken):
        return False
    with _issued_lock:
        return _issued.get(token.holder_id) is token


def assert_epoch(cursor: StoreCursor, token: LeaseToken, *, for_update: bool = False) -> None:
    """Transactions needing an exclusive account lock must request it on their first fence."""
    if not _locally_current(token):
        raise LeaseLost("Official account lease is no longer valid")
    high, low = _lock_parts(token.advisory_key)
    try:
        row = cursor.execute("""SELECT a.fencing_epoch FROM platform_accounts a
            WHERE a.account_key=%s AND a.fencing_epoch=%s AND a.holder_id=%s
              AND a.lock_backend_pid=%s AND a.enabled=TRUE AND a.gateway_state<>'paused'
              AND EXISTS (SELECT 1 FROM pg_catalog.pg_locks l
                  WHERE l.locktype='advisory' AND l.granted AND l.pid=a.lock_backend_pid
                    AND l.classid::bigint=%s AND l.objid::bigint=%s AND l.objsubid=1
                    AND l.database=(SELECT d.oid FROM pg_catalog.pg_database d
                        WHERE d.datname=pg_catalog.current_database()))
            """ + ("FOR UPDATE OF a" if for_update else "FOR SHARE OF a"),
            (token.account_key, token.epoch, token.holder_id, token.backend_pid, high, low)).fetchone()
    except Exception:  # noqa: BLE001  # fail closed and expose only the fixed lease-fence error
        raise LeaseLost("Official account fence could not be checked") from None
    if row is None or not _locally_current(token):
        raise LeaseLost("Official account lease is no longer valid")


class DedicatedAccountLease:
    def __init__(self, dsn: str, account: AccountKey, *, schema: str = "qq_bot",
                 clock: Callable[[], float] = time.time,
                 connect: Callable[..., psycopg.Connection] = psycopg.connect) -> None:
        if not isinstance(dsn, str) or not dsn.strip():
            raise LeaseUnavailable("Official lease database is not configured")
        if not isinstance(schema, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", schema):
            raise LeaseUnavailable("Invalid official lease schema")
        self._key = advisory_key_for(account)
        self._dsn, self._account, self._schema = dsn, account, schema
        self._clock, self._connect = clock, connect
        self._connection: psycopg.Connection | None = None
        self._token: LeaseToken | None = None
        self._closed = False
        self._lost = False
        self._mutex = threading.RLock()

    @property
    def token(self) -> LeaseToken | None:
        with self._mutex:
            return self._token

    @property
    def lost(self) -> bool:
        with self._mutex:
            return self._lost

    def _table(self) -> sql.Composed:
        return sql.SQL("{}.platform_accounts").format(sql.Identifier(self._schema))

    def acquire(self) -> LeaseToken | None:
        with self._mutex:
            if self._closed or self._lost:
                raise LeaseLost("Official account lease instance has ended")
            if self._token is not None:
                if self.probe():
                    return self._token
                raise LeaseLost("Official account lease instance has ended")
            connection = None
            try:
                connection = self._connect(
                    self._dsn, autocommit=True, application_name="gaoji-qq-official-lease",
                    connect_timeout=LEASE_CONNECT_TIMEOUT_SECONDS, keepalives=1,
                    keepalives_idle=LEASE_TCP_KEEPALIVES_IDLE_SECONDS,
                    keepalives_interval=LEASE_TCP_KEEPALIVES_INTERVAL_SECONDS, keepalives_count=3,
                    tcp_user_timeout=LEASE_TCP_USER_TIMEOUT_MILLISECONDS,
                )
                if not isinstance(connection, psycopg.Connection) or not connection.autocommit:
                    raise LeaseUnavailable("Official lease requires a dedicated PostgreSQL connection")
                connection.execute(
                    sql.SQL("SET statement_timeout TO '{}s'").format(sql.Literal(LEASE_STATEMENT_TIMEOUT_SECONDS))
                )
                connection.execute(
                    sql.SQL("SET lock_timeout TO '{}s'").format(sql.Literal(LEASE_ROW_LOCK_TIMEOUT_SECONDS))
                )
                locked = connection.execute("SELECT pg_catalog.pg_try_advisory_lock(%s)", (self._key,)).fetchone()
                if locked is None or not locked[0]:
                    connection.close()
                    return None
                holder_id = secrets.token_hex(16)
                backend_pid = int(connection.info.backend_pid)
                with connection.transaction():
                    row = connection.execute(
                        sql.SQL("SELECT enabled,gateway_state FROM {} WHERE account_key=%s FOR UPDATE").format(self._table()),
                        (self._account.key,),
                    ).fetchone()
                    if row is None or not row[0] or row[1] == "paused":
                        raise LeaseUnavailable("Official account is not enabled for gateway acquisition")
                    changed = connection.execute(sql.SQL("""UPDATE {} SET fencing_epoch=fencing_epoch+1,
                        holder_id=%s,lock_backend_pid=%s,gateway_state='connecting',updated_at=%s
                        WHERE account_key=%s RETURNING fencing_epoch""").format(self._table()),
                        (holder_id, backend_pid, int(self._clock()), self._account.key)).fetchone()
                    if changed is None:
                        raise LeaseUnavailable("Official account fence could not be acquired")
                token = LeaseToken(self._account.key, int(changed[0]), holder_id, backend_pid, self._key)
                self._connection, self._token = connection, token
                with _issued_lock:
                    _issued[holder_id] = token
                return token
            except BaseException as exc:  # release any partially acquired connection before mapping the failure
                if connection is not None:
                    try:
                        connection.close()
                    except Exception as close_error:  # noqa: BLE001  # report cleanup failure without replacing the acquisition error
                        logging.getLogger(__name__).warning("Official lease connection cleanup failed error=%s", type(close_error).__name__)
                if isinstance(exc, (KeyboardInterrupt, SystemExit, LeaseUnavailable)):
                    raise
                if transient_database_error(exc):
                    raise LeaseRetryable("Official account lease database is temporarily unavailable") from None
                raise LeaseUnavailable("Official account lease acquisition failed") from None

    def probe(self) -> bool:
        with self._mutex:
            token, connection = self._token, self._connection
            if self._closed or self._lost or token is None or connection is None:
                return False
            high, low = _lock_parts(token.advisory_key)
            try:
                if connection.closed:
                    self._invalidate()
                    return False
                row = connection.execute(sql.SQL("""SELECT a.fencing_epoch,a.holder_id,a.lock_backend_pid,
                    pg_catalog.pg_backend_pid(),a.enabled,a.gateway_state,
                    EXISTS (SELECT 1 FROM pg_catalog.pg_locks l
                        WHERE l.locktype='advisory' AND l.granted AND l.pid=pg_catalog.pg_backend_pid()
                          AND l.classid::bigint=%s AND l.objid::bigint=%s AND l.objsubid=1
                          AND l.database=(SELECT d.oid FROM pg_catalog.pg_database d
                              WHERE d.datname=pg_catalog.current_database()))
                    FROM {} a WHERE a.account_key=%s""").format(self._table()),
                    (high, low, token.account_key)).fetchone()
                valid = (row is not None and row[0] == token.epoch and row[1] == token.holder_id
                         and row[2] == token.backend_pid and row[3] == token.backend_pid
                         and row[4] and row[5] != "paused" and row[6]
                         and _locally_current(token))
            except Exception:  # noqa: BLE001  # invalidate the lease on any failed database probe
                valid = False
            if not valid:
                self._invalidate()
            return bool(valid)

    def _invalidate(self) -> None:
        self._lost = True
        token, connection = self._token, self._connection
        self._token = self._connection = None
        if token is not None:
            with _issued_lock:
                _issued.pop(token.holder_id, None)
        if connection is not None:
            try:
                connection.close()
            except Exception as error:  # noqa: BLE001  # report a failed socket close after invalidating local authority
                logging.getLogger(__name__).warning("Official lease invalidation close failed error=%s", type(error).__name__)

    def close(self) -> None:
        with self._mutex:
            if self._closed:
                return
            self._closed = True
            token, connection = self._token, self._connection
            self._token = self._connection = None
            if token is not None:
                with _issued_lock:
                    _issued.pop(token.holder_id, None)
            if connection is None:
                return
            try:
                if token is not None and not connection.closed:
                    with connection.transaction():
                        connection.execute(sql.SQL("""UPDATE {} SET holder_id=NULL,lock_backend_pid=NULL,
                            gateway_state=CASE WHEN gateway_state='paused' THEN 'paused'
                                WHEN enabled THEN 'idle' ELSE 'disabled' END,updated_at=%s
                            WHERE account_key=%s AND fencing_epoch=%s AND holder_id=%s
                              AND lock_backend_pid=%s""").format(self._table()),
                            (int(self._clock()), token.account_key, token.epoch, token.holder_id, token.backend_pid))
            except Exception as error:  # noqa: BLE001  # report uncertain lease release while preserving close cleanup
                self._lost = True
                logging.getLogger(__name__).warning("Official lease release failed error=%s", type(error).__name__)
            finally:
                try:
                    connection.close()
                except Exception as error:  # noqa: BLE001  # report failed connection close after the lease release attempt
                    self._lost = True
                    logging.getLogger(__name__).warning("Official lease connection close failed error=%s", type(error).__name__)
