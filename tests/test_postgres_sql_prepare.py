"""Parse every static application query against an isolated current schema."""

from __future__ import annotations

import importlib
import os
import re
import unittest

import psycopg
from psycopg import sql

from tests.disposable_postgres import IsolatedPostgres
from tests.postgres_sql_catalog import collect_postgres_sql
from tests.postgres_sql_dynamic import DYNAMIC_SQL_SHAPES, DYNAMIC_SQL_TESTS

PREPARE_PARAMETER_TYPES: dict[str, tuple[str, ...]] = {
    "src/plugins/ai_chat/storage/jobs.py:426": ("bigint", "bigint", "bigint", "bigint"),
}


def _server_placeholders(statement: str) -> tuple[str, int]:
    """Translate Psycopg markers to PREPARE markers outside SQL quotes/comments."""
    output: list[str] = []
    index = marker = 0
    state = "normal"
    dollar_tag = ""
    while index < len(statement):
        pair = statement[index:index + 2]
        char = statement[index]
        if state == "normal":
            if pair == "--":
                state = "line_comment"
                output.append(pair)
                index += 2
                continue
            if pair == "/*":
                state = "block_comment"
                output.append(pair)
                index += 2
                continue
            if char == "'":
                state = "single_quote"
                output.append(char)
            elif char == '"':
                state = "double_quote"
                output.append(char)
            elif char == "$":
                match = re.match(r"\$[A-Za-z_0-9]*\$", statement[index:])
                if match:
                    dollar_tag = match.group()
                    state = "dollar_quote"
                    output.append(dollar_tag)
                    index += len(dollar_tag)
                    continue
                output.append(char)
            elif pair == "%s":
                marker += 1
                output.append(f"${marker}")
                index += 2
                continue
            elif pair == "%%":
                output.append("%")
                index += 2
                continue
            else:
                output.append(char)
        elif state == "single_quote":
            output.append(char)
            if char == "\\" and index + 1 < len(statement):
                index += 1
                output.append(statement[index])
            elif char == "'":
                if index + 1 < len(statement) and statement[index + 1] == "'":
                    index += 1
                    output.append(statement[index])
                else:
                    state = "normal"
        elif state == "double_quote":
            output.append(char)
            if char == '"':
                if index + 1 < len(statement) and statement[index + 1] == '"':
                    index += 1
                    output.append(statement[index])
                else:
                    state = "normal"
        elif state == "line_comment":
            output.append(char)
            if char == "\n":
                state = "normal"
        elif state == "block_comment":
            output.append(char)
            if pair == "*/":
                index += 1
                output.append(statement[index])
                state = "normal"
        else:
            if statement.startswith(dollar_tag, index):
                output.append(dollar_tag)
                index += len(dollar_tag) - 1
                state = "normal"
            else:
                output.append(char)
        index += 1
    return "".join(output), marker


class PlaceholderConversionTests(unittest.TestCase):
    def test_only_unquoted_psycopg_markers_become_server_parameters(self):
        statement = "SELECT %s, '%s', \"%s\", $$%s$$ /* %s */ -- %s\n, %s"
        prepared, count = _server_placeholders(statement)
        self.assertEqual(prepared, "SELECT $1, '%s', \"%s\", $$%s$$ /* %s */ -- %s\n, $2")
        self.assertEqual(count, 2)


class PostgresSQLPrepareTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = collect_postgres_sql()

    def test_collector_coverage_and_deduplication_counts(self):
        self.assertEqual(len(self.catalog.statements), 511)
        self.assertEqual(sum(map(len, self.catalog.statements.values())), 589)
        self.assertEqual(len(self.catalog.dynamic), 42)
        self.assertEqual(len(self.catalog.controls), 27)
        self.assertEqual(self.catalog.unknown, ())
        self.assertEqual(set(PREPARE_PARAMETER_TYPES), {"src/plugins/ai_chat/storage/jobs.py:426"})
        self.assertLess(len(self.catalog.statements), sum(map(len, self.catalog.statements.values())))

    def test_dynamic_query_shapes_have_integration_coverage(self):
        self.assertEqual(set(self.catalog.dynamic), set(DYNAMIC_SQL_SHAPES))
        files = {key.rsplit(":", 1)[0] for key in DYNAMIC_SQL_SHAPES}
        self.assertEqual(files, set(DYNAMIC_SQL_TESTS))
        for key, shape in DYNAMIC_SQL_SHAPES.items():
            with self.subTest(site=key):
                self.assertTrue(shape)
                for module_name in DYNAMIC_SQL_TESTS[key.rsplit(":", 1)[0]]:
                    module = importlib.import_module(module_name)
                    self.assertGreater(
                        unittest.defaultTestLoader.loadTestsFromModule(module).countTestCases(),
                        0,
                        module_name,
                    )

    def test_all_collected_statements_prepare_against_head(self):
        fixture = IsolatedPostgres(os.environ["TEST_POSTGRES_DSN"])
        self.addCleanup(fixture.close)
        with psycopg.connect(fixture.dsn, autocommit=True) as connection:
            connection.execute(
                sql.SQL("SET search_path TO {}, public").format(sql.Identifier(fixture.schema))
            )
            for index, (statement, sites) in enumerate(self.catalog.statements.items()):
                name = f"storage_sql_{index}"
                prepared_sql, marker_count = _server_placeholders(statement)
                type_sites = [site for site in sites if site in PREPARE_PARAMETER_TYPES]
                self.assertLessEqual(len(type_sites), 1, f"duplicate type overrides at {sites[0]}")
                types = PREPARE_PARAMETER_TYPES[type_sites[0]] if type_sites else ()
                if types:
                    self.assertEqual(len(types), marker_count, f"type override mismatch at {type_sites[0]}")
                signature = f" ({', '.join(types)})" if types else ""
                with self.subTest(site=sites[0], sql=statement[:100]):
                    try:
                        connection.execute(f"PREPARE {name}{signature} AS {prepared_sql}")
                        connection.execute(f"DEALLOCATE {name}")
                    except psycopg.Error as exc:
                        self.fail(f"PREPARE failed at {sites[0]} ({marker_count} markers): {exc}")


if __name__ == "__main__":
    unittest.main()
