"""Run tests/test_*.py modules in parallel worker processes.

Each worker gets its own database, copied from TEST_POSTGRES_DSN with
CREATE DATABASE ... TEMPLATE, and its own AI_STATE_DIR. Schemas alone are not
enough: PostgreSQL advisory locks are per database, and the account lease
keys only depend on the account. Usage: python tools/dev/run_tests.py [-j N]
"""

from __future__ import annotations

import argparse
import io
import multiprocessing
import os
from pathlib import Path
import queue
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "tests"
sys.path[:0] = [str(TESTS), str(ROOT)]

import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from tests.disposable_postgres import validate_test_database

MIN_LOCKS = 1024
DSN_NAMES = ("TEST_POSTGRES_DSN", "TEST_FILE_ACCEPTANCE_DSN", "TEST_OPS_POSTGRES_DSN", "TEST_SECURITY_POSTGRES_DSN")


def _admin(dsn: str) -> psycopg.Connection:
    return psycopg.connect(make_conninfo(dsn, dbname="postgres"), autocommit=True)


def _create_databases(dsn: str, count: int) -> list[str]:
    template = str(conninfo_to_dict(dsn)["dbname"])
    names = [f"{template}_w{index}_test" for index in range(1, count + 1)]
    with _admin(dsn) as connection:
        # Every test fixture migrates a schema in one transaction; concurrent
        # migrations overflow the default lock table ("out of shared memory").
        row = connection.execute("SHOW max_locks_per_transaction").fetchone()
        assert row is not None
        locks = int(row[0])
        if count > 1 and locks < MIN_LOCKS:
            raise RuntimeError(
                f"max_locks_per_transaction is {locks}; parallel tests need {MIN_LOCKS}. Run "
                f"ALTER SYSTEM SET max_locks_per_transaction = {MIN_LOCKS} and restart PostgreSQL, or use -j 1"
            )
        for name in names:
            connection.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))
            connection.execute(sql.SQL("CREATE DATABASE {} TEMPLATE {}").format(sql.Identifier(name), sql.Identifier(template)))
    return [make_conninfo(dsn, dbname=name) for name in names]


def _drop_databases(dsn: str, worker_dsns: list[str]) -> None:
    with _admin(dsn) as connection:
        for worker_dsn in worker_dsns:
            name = str(conninfo_to_dict(worker_dsn)["dbname"])
            connection.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))


def _worker(dsn: str, log_path: str, modules: multiprocessing.Queue, results: multiprocessing.Queue) -> None:
    for name in DSN_NAMES:
        os.environ[name] = dsn
    os.environ["AI_STATE_DIR"] = tempfile.mkdtemp(prefix="gaoji-test-state-")
    # Test noise (logging, prints, child processes) goes to the worker log.
    log = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.dup2(log, 1)
    os.dup2(log, 2)
    while (module := modules.get()) is not None:
        results.put(("start", module, None))
        stream = io.StringIO()
        started = time.monotonic()
        suite = unittest.defaultTestLoader.loadTestsFromName(module)
        result = unittest.TextTestRunner(stream=stream, verbosity=1).run(suite)
        summary = {
            "ran": result.testsRun,
            "failures": len(result.failures),
            "errors": len(result.errors),
            "skipped": len(result.skipped),
            "unexpected": len(result.unexpectedSuccesses),
            "seconds": time.monotonic() - started,
            "output": "" if result.wasSuccessful() else stream.getvalue(),
        }
        results.put(("done", module, summary))


def _collect(modules: list[str], workers: list, results: multiprocessing.Queue) -> tuple[dict[str, int], list[str]]:
    totals: dict[str, int] = dict.fromkeys(("ran", "failures", "errors", "skipped", "unexpected"), 0)
    failed: list[str] = []
    running: set[str] = set()
    done = 0
    while done < len(modules):
        try:
            kind, module, summary = results.get(timeout=5)
        except queue.Empty:
            if not any(worker.is_alive() for worker in workers):
                print(f"\nworkers exited while running: {', '.join(running) or 'nothing'}", file=sys.stderr)
                return totals, [*failed, *running, "<worker exit>"]
            continue
        if kind == "start":
            running.add(module)
            continue
        running.remove(module)
        done += 1
        for key in totals:
            totals[key] += summary[key]
        if summary["output"]:
            failed.append(module)
            print(f"\n=== {module} ===\n{summary['output']}", file=sys.stderr)
        print(f"[{done}/{len(modules)}] {module} {summary['ran']} tests {summary['seconds']:.1f}s", flush=True)
    return totals, failed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("-j", "--jobs", type=int, default=min(os.cpu_count() or 1, 8))
    jobs = parser.parse_args().jobs
    dsn = os.environ.get("TEST_POSTGRES_DSN", "").strip()
    validate_test_database(dsn)
    # Biggest files first, so a slow module does not start last.
    modules = [path.stem for path in sorted(TESTS.glob("test_*.py"), key=lambda path: -path.stat().st_size)]
    context = multiprocessing.get_context("spawn")
    todo, results = context.Queue(), context.Queue()
    for module in [*modules, *[None] * jobs]:
        todo.put(module)
    logs = Path(tempfile.mkdtemp(prefix="gaoji-test-logs-"))
    worker_dsns = _create_databases(dsn, jobs)
    started = time.monotonic()
    try:
        workers = [
            context.Process(target=_worker, args=(worker_dsn, str(logs / f"worker{index}.log"), todo, results))
            for index, worker_dsn in enumerate(worker_dsns, 1)
        ]
        for worker in workers:
            worker.start()
        totals, failed = _collect(modules, workers, results)
        for worker in workers:
            worker.join()
    finally:
        _drop_databases(dsn, worker_dsns)
    print(
        f"\nRan {totals['ran']} tests in {time.monotonic() - started:.1f}s with {jobs} workers: "
        f"failures={totals['failures']} errors={totals['errors']} skipped={totals['skipped']} "
        f"unexpected_successes={totals['unexpected']}"
    )
    if failed or totals["unexpected"]:
        print(f"FAILED: {', '.join(failed)}; worker logs in {logs}", file=sys.stderr)
        return 1
    print("OK")
    return 0

if __name__ == "__main__":
    sys.exit(main())
