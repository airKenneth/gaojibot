"""Collect PostgreSQL statements from production execute() call sites."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOTS = (
    ROOT / "src" / "bot_security",
    ROOT / "src" / "bot_storage",
    ROOT / "src" / "plugins" / "ai_chat",
)
DML = re.compile(r"^\s*(SELECT|WITH|INSERT|UPDATE|DELETE|MERGE|VALUES)\b", re.IGNORECASE)
CONTROL = re.compile(
    r"^\s*(SET|SHOW|BEGIN|COMMIT|ROLLBACK|SAVEPOINT|RELEASE|LOCK|RESET|DISCARD)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SQLSite:
    key: str
    expression: str
    statement: str | None
    kind: str | None


@dataclass(frozen=True)
class SQLCatalog:
    statements: dict[str, tuple[str, ...]]
    dynamic: dict[str, SQLSite]
    controls: tuple[SQLSite, ...]
    unknown: tuple[SQLSite, ...]


def _constant(node: ast.AST, names: dict[str, object]) -> object | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, int, float, bool)):
        return node.value
    if isinstance(node, ast.Name):
        return names.get(node.id)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _constant(node.left, names), _constant(node.right, names)
        if isinstance(left, str) and isinstance(right, str):
            return left + right
    if isinstance(node, ast.JoinedStr):
        pieces = []
        for value in node.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                pieces.append(value.value)
            elif isinstance(value, ast.FormattedValue):
                item = _constant(value.value, names)
                if item is None:
                    return None
                pieces.append(str(item))
            else:
                return None
        return "".join(pieces)
    return None


def _prefix(node: ast.AST, names: dict[str, object]) -> str | None:
    value = _constant(node, names)
    if isinstance(value, str):
        return value
    if isinstance(node, ast.JoinedStr):
        return "".join(
            item.value for item in node.values
            if isinstance(item, ast.Constant) and isinstance(item.value, str)
        )
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _prefix(node.left, names)
        right = _prefix(node.right, names)
        return left + (right or "") if left is not None else None
    if isinstance(node, ast.IfExp):
        return _prefix(node.body, names) or _prefix(node.orelse, names)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr == "format":
            return _prefix(node.func.value, names)
        if node.func.attr == "SQL" and node.args:
            return _prefix(node.args[0], names)
    return None


def _module_constants(tree: ast.Module) -> dict[str, object]:
    names: dict[str, object] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            value = _constant(node.value, names)
            for target in node.targets:
                if isinstance(target, ast.Name) and value is not None:
                    names[target.id] = value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            value = _constant(node.value, names) if node.value is not None else None
            if value is not None:
                names[node.target.id] = value
    return names


def _local_constants(call: ast.Call, parents: dict[ast.AST, ast.AST], module: dict[str, object]) -> dict[str, object]:
    scope: ast.AST | None = call
    while scope is not None and not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        scope = parents.get(scope)
    names = dict(module)
    if scope is None:
        return names
    assignments = sorted(
        (node for node in ast.walk(scope) if isinstance(node, (ast.Assign, ast.AnnAssign))
         and getattr(node, "lineno", 0) < call.lineno),
        key=lambda node: node.lineno,
    )
    for node in assignments:
        value = _constant(node.value, names) if node.value is not None else None
        targets = node.targets if isinstance(node, ast.Assign) else (node.target,)
        if value is not None:
            for target in targets:
                if isinstance(target, ast.Name):
                    names[target.id] = value
    return names


def _database_receiver(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return node.id in {"cursor", "c", "connection", "conn", "db"}
    if isinstance(node, ast.Attribute):
        return node.attr in {"_connection", "_cursor"} or _database_receiver(node.value)
    return False


def _normalized(statement: str) -> str:
    return " ".join(statement.strip().rstrip(";").split())


def collect_postgres_sql() -> SQLCatalog:
    statements: dict[str, set[str]] = {}
    dynamic: dict[str, SQLSite] = {}
    controls: list[SQLSite] = []
    unknown: list[SQLSite] = []
    for source_root in SOURCE_ROOTS:
        for path in sorted(source_root.rglob("*.py")):
            if path.name == "sandbox_browser_state.py":
                continue
            text = path.read_text()
            tree = ast.parse(text, filename=str(path))
            module_names = _module_constants(tree)
            parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
            relative = path.relative_to(ROOT).as_posix()
            for call in ast.walk(tree):
                if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute)
                        or call.func.attr not in {"execute", "exec_driver_sql"} or not call.args):
                    continue
                receiver = call.func.value
                is_database = call.func.attr == "exec_driver_sql" or _database_receiver(receiver)
                key = f"{relative}:{call.lineno}"
                expression = ast.get_source_segment(text, call.args[0]) or ast.dump(call.args[0], include_attributes=False)
                names = _local_constants(call, parents, module_names)
                statement = _constant(call.args[0], names)
                prefix = statement if isinstance(statement, str) else _prefix(call.args[0], names)
                sql_prefix = isinstance(prefix, str) and (DML.match(prefix) or CONTROL.match(prefix))
                if not is_database and not sql_prefix:
                    continue
                if isinstance(statement, str) and DML.match(statement):
                    normalized = _normalized(statement)
                    statements.setdefault(normalized, set()).add(key)
                elif isinstance(prefix, str) and DML.match(prefix):
                    dynamic[key] = SQLSite(key, expression, None, DML.match(prefix).group(1).upper())
                elif isinstance(statement, str) and CONTROL.match(statement):
                    controls.append(SQLSite(key, expression, statement, CONTROL.match(statement).group(1).upper()))
                elif isinstance(prefix, str) and CONTROL.match(prefix):
                    controls.append(SQLSite(key, expression, None, CONTROL.match(prefix).group(1).upper()))
                elif isinstance(statement, str):
                    unknown.append(SQLSite(key, expression, statement, None))
                elif is_database or (isinstance(prefix, str) and DML.match(prefix)):
                    if (path.as_posix().endswith("/bot_storage/database.py")
                            and isinstance(call.args[0], ast.Name)
                            and call.args[0].id in {"query", "translated"}):
                        continue
                    kind = DML.match(prefix).group(1).upper() if isinstance(prefix, str) and DML.match(prefix) else None
                    dynamic[key] = SQLSite(key, expression, None, kind)
                else:
                    unknown.append(SQLSite(key, expression, statement if isinstance(statement, str) else None, None))
    return SQLCatalog(
        {statement: tuple(sorted(sites)) for statement, sites in sorted(statements.items())},
        dict(sorted(dynamic.items())),
        tuple(sorted(controls, key=lambda site: site.key)),
        tuple(sorted(unknown, key=lambda site: site.key)),
    )
