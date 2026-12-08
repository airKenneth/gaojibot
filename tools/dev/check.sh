#!/usr/bin/env bash
set -euo pipefail

if [[ $# -gt 1 || ( $# -eq 1 && "$1" != "--static" ) ]]; then
    printf 'Usage: tools/dev/check.sh [--static]\n' >&2
    exit 2
fi

ruff check bot.py src tests tools migrations nix
python tools/dev/check_unresolved_imports.py
python tools/dev/check_imported_names.py
python -m compileall -q bot.py src migrations tests
basedpyright
lint-imports --no-cache
deptry .
if [[ ${1:-} != "--static" ]]; then
    python -m unittest discover -s tests -p 'test_*.py'
fi
