from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

import psycopg

from src.bot_storage.schema import HEAD_REVISION
from tests.disposable_postgres import IsolatedPostgres
from tools.dev.schema_snapshot import assert_snapshot_matches


class SchemaSnapshotTests(unittest.TestCase):
    def test_head_schema_matches_committed_snapshot(self):
        dsn = os.environ.get("TEST_POSTGRES_DSN", "").strip()
        fixture = IsolatedPostgres(dsn, revision=HEAD_REVISION)
        self.addCleanup(fixture.close)

        with psycopg.connect(dsn) as connection:
            assert_snapshot_matches(connection, fixture.schema)
            with tempfile.TemporaryDirectory() as directory:
                wrong_snapshot = Path(directory) / "wrong.txt"
                wrong_snapshot.write_text("-- wrong snapshot\n")
                with self.assertRaises(AssertionError) as raised:
                    assert_snapshot_matches(connection, fixture.schema, wrong_snapshot)
                self.assertIn("python -m tools.dev.schema_snapshot --write", str(raised.exception))
                self.assertIn("@@", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
