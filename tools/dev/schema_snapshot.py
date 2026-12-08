"""Export and verify the migrated PostgreSQL schema using pg_catalog."""

from __future__ import annotations

import argparse
import difflib
import json
import os
from pathlib import Path

import psycopg
from psycopg import sql

from src.bot_storage.schema import HEAD_REVISION
from tests.disposable_postgres import IsolatedPostgres

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT_PATH = ROOT / "migrations" / "schema_snapshot.txt"
REGEN_COMMAND = "python -m tools.dev.schema_snapshot --write"


def _stable(value: str, schema: str) -> str:
    return value.replace(schema, "<schema>")


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False)


def export_schema(connection: psycopg.Connection, schema: str) -> str:
    connection.execute(
        sql.SQL("SET search_path TO {}, public").format(sql.Identifier(schema))
    )
    sections: list[tuple[str, list[str]]] = []

    tables = connection.execute(
        """
        SELECT c.relname, c.relkind
        FROM pg_catalog.pg_class AS c
        JOIN pg_catalog.pg_namespace AS n ON n.oid = c.relnamespace
        WHERE n.nspname = %s AND c.relkind IN ('r', 'p')
        ORDER BY c.relname COLLATE "C"
        """,
        (schema,),
    ).fetchall()
    sections.append(
        ("Tables", [f"TABLE {_json(name)} kind={kind}" for name, kind in tables])
    )

    views = connection.execute(
        """
        SELECT c.relname, c.relkind, pg_catalog.pg_get_viewdef(c.oid, true)
        FROM pg_catalog.pg_class AS c
        JOIN pg_catalog.pg_namespace AS n ON n.oid = c.relnamespace
        WHERE n.nspname = %s AND c.relkind IN ('v', 'm')
        ORDER BY c.relname COLLATE "C"
        """,
        (schema,),
    ).fetchall()
    sections.append(
        (
            "Views",
            [
                f"{('MATERIALIZED VIEW' if kind == 'm' else 'VIEW')} {_json(name)} "
                f"definition={_json(_stable(definition, schema))}"
                for name, kind, definition in views
            ],
        )
    )

    columns = connection.execute(
        """
        SELECT c.relname, a.attname,
               pg_catalog.format_type(a.atttypid, a.atttypmod),
               NOT a.attnotnull, pg_catalog.pg_get_expr(d.adbin, d.adrelid),
               a.attidentity, a.attgenerated
        FROM pg_catalog.pg_class AS c
        JOIN pg_catalog.pg_namespace AS n ON n.oid = c.relnamespace
        JOIN pg_catalog.pg_attribute AS a ON a.attrelid = c.oid
        LEFT JOIN pg_catalog.pg_attrdef AS d
          ON d.adrelid = c.oid AND d.adnum = a.attnum
        WHERE n.nspname = %s AND c.relkind IN ('r', 'p')
          AND a.attnum > 0 AND NOT a.attisdropped
        ORDER BY c.relname COLLATE "C", a.attnum
        """,
        (schema,),
    ).fetchall()
    sections.append(
        (
            "Columns",
            [
                "COLUMN "
                f"{_json(table)}.{_json(column)} "
                f"type={_json(_stable(type_name, schema))} "
                f"nullable={nullable} "
                f"default={_json(_stable(default, schema) if default is not None else None)} "
                f"identity={_json(identity)} generated={_json(generated)}"
                for table, column, type_name, nullable, default, identity, generated in columns
            ],
        )
    )

    constraints = connection.execute(
        """
        SELECT c.relname, con.conname, con.contype,
               pg_catalog.pg_get_constraintdef(con.oid, true)
        FROM pg_catalog.pg_constraint AS con
        JOIN pg_catalog.pg_class AS c ON c.oid = con.conrelid
        JOIN pg_catalog.pg_namespace AS n ON n.oid = c.relnamespace
        WHERE n.nspname = %s
        ORDER BY c.relname COLLATE "C", con.conname COLLATE "C"
        """,
        (schema,),
    ).fetchall()
    sections.append(
        (
            "Constraints",
            [
                f"CONSTRAINT {_json(table)}.{_json(name)} kind={kind} "
                f"definition={_json(_stable(definition, schema))}"
                for table, name, kind, definition in constraints
            ],
        )
    )

    indexes = connection.execute(
        """
        SELECT table_class.relname, index_class.relname,
               pg_catalog.pg_get_indexdef(index_class.oid)
        FROM pg_catalog.pg_index AS i
        JOIN pg_catalog.pg_class AS table_class ON table_class.oid = i.indrelid
        JOIN pg_catalog.pg_class AS index_class ON index_class.oid = i.indexrelid
        JOIN pg_catalog.pg_namespace AS n ON n.oid = table_class.relnamespace
        WHERE n.nspname = %s
        ORDER BY table_class.relname COLLATE "C", index_class.relname COLLATE "C"
        """,
        (schema,),
    ).fetchall()
    sections.append(
        (
            "Indexes",
            [
                f"INDEX {_json(table)}.{_json(name)} "
                f"definition={_json(_stable(definition, schema))}"
                for table, name, definition in indexes
            ],
        )
    )

    routines = connection.execute(
        """
        SELECT p.proname, pg_catalog.pg_get_function_identity_arguments(p.oid),
               pg_catalog.pg_get_functiondef(p.oid)
        FROM pg_catalog.pg_proc AS p
        JOIN pg_catalog.pg_namespace AS n ON n.oid = p.pronamespace
        WHERE n.nspname = %s AND p.prokind IN ('f', 'p', 'w')
        ORDER BY p.proname COLLATE "C",
                 pg_catalog.pg_get_function_identity_arguments(p.oid) COLLATE "C"
        """,
        (schema,),
    ).fetchall()
    routine_lines: list[str] = []
    for name, arguments, definition in routines:
        routine_lines.extend(
            [
                f"FUNCTION {_json(name)}({_stable(arguments, schema)})",
                _stable(definition.rstrip(), schema),
                "",
            ]
        )
    sections.append(("Functions", routine_lines))

    triggers = connection.execute(
        """
        SELECT c.relname, t.tgname, t.tgenabled,
               pg_catalog.pg_get_triggerdef(t.oid, true)
        FROM pg_catalog.pg_trigger AS t
        JOIN pg_catalog.pg_class AS c ON c.oid = t.tgrelid
        JOIN pg_catalog.pg_namespace AS n ON n.oid = c.relnamespace
        WHERE n.nspname = %s AND NOT t.tgisinternal
        ORDER BY c.relname COLLATE "C", t.tgname COLLATE "C"
        """,
        (schema,),
    ).fetchall()
    sections.append(
        (
            "Triggers",
            [
                f"TRIGGER {_json(table)}.{_json(name)} enabled={enabled} "
                f"definition={_json(_stable(definition, schema))}"
                for table, name, enabled, definition in triggers
            ],
        )
    )

    lines = ["-- Generated from PostgreSQL pg_catalog; schema names are normalized.", ""]
    for title, entries in sections:
        lines.append(f"-- {title}")
        lines.extend(entries)
        lines.append("")
    return "\n".join(lines)


def assert_snapshot_matches(
    connection: psycopg.Connection,
    schema: str,
    snapshot_path: Path = SNAPSHOT_PATH,
) -> None:
    expected = snapshot_path.read_text()
    actual = export_schema(connection, schema)
    if actual != expected:
        diff = "".join(
            difflib.unified_diff(
                expected.splitlines(keepends=True),
                actual.splitlines(keepends=True),
                fromfile=str(snapshot_path),
                tofile="current PostgreSQL schema",
            )
        )
        raise AssertionError(
            f"PostgreSQL schema snapshot mismatch. Regenerate with `{REGEN_COMMAND}`.\n"
            f"{diff}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", action="store_true")
    action.add_argument("--check", action="store_true")
    arguments = parser.parse_args()

    dsn = os.environ.get("TEST_POSTGRES_DSN", "").strip()
    fixture = IsolatedPostgres(dsn, revision=HEAD_REVISION)
    try:
        with psycopg.connect(dsn) as connection:
            if arguments.write:
                SNAPSHOT_PATH.write_text(export_schema(connection, fixture.schema))
                print(f"Wrote {SNAPSHOT_PATH.relative_to(ROOT)}")
            else:
                assert_snapshot_matches(connection, fixture.schema)
                print(f"Schema matches {SNAPSHOT_PATH.relative_to(ROOT)}")
    finally:
        fixture.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
