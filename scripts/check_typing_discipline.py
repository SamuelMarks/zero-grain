#!/usr/bin/env python3
"""AST-based typing, anti-reflection, and dunder discipline verifier for zero-grain."""

from __future__ import annotations

import ast
import sys
import tokenize
from collections.abc import Sequence
from pathlib import Path

BANNED_TYPE_SYMBOLS: frozenset[str] = frozenset(
    {
        "Any",
        "AnyType",
        "Hashable",
        "_DynamicAttrType",
        "object",
    }
)
BANNED_CALL_NAMES: frozenset[str] = frozenset(
    {
        "__import__",
        "attrgetter",
        "compile",
        "delattr",
        "eval",
        "exec",
        "getattr",
        "globals",
        "hasattr",
        "itemgetter",
        "locals",
        "methodcaller",
        "object",
        "setattr",
        "vars",
    }
)
BANNED_TYPING_ATTRS: frozenset[str] = frozenset({"Any", "Hashable", "cast"})
BANNED_TYPING_MODULES: frozenset[str] = frozenset({"collections.abc", "typing", "typing_extensions"})
BANNED_OPERATOR_ATTRS: frozenset[str] = frozenset({"attrgetter", "itemgetter", "methodcaller"})
BANNED_ATTR_CALLS: frozenset[str] = frozenset({"cast", "delattr", "getattr", "hasattr", "setattr"})
BANNED_DUNDER_ATTRS: frozenset[str] = frozenset(
    {
        "__annotations__",
        "__bases__",
        "__class__",
        "__closure__",
        "__code__",
        "__dataclass_fields__",
        "__delattr__",
        "__dict__",
        "__file__",
        "__func__",
        "__getattr__",
        "__getattribute__",
        "__globals__",
        "__mro__",
        "__name__",
        "__qualname__",
        "__self__",
        "__setattr__",
        "__slots__",
        "__subclasses__",
    }
)
BANNED_DIRECT_DUNDER_CALLS: frozenset[str] = frozenset(
    {
        "__array__",
        "__bool__",
        "__call__",
        "__contains__",
        "__eq__",
        "__getitem__",
        "__hash__",
        "__iter__",
        "__len__",
        "__ne__",
        "__next__",
        "__repr__",
        "__setitem__",
        "__str__",
    }
)
BANNED_DUNDER_DEFS: frozenset[str] = frozenset(
    {
        "__delattr__",
        "__getattr__",
        "__getattribute__",
        "__setattr__",
    }
)


def _is_super_call(expr: ast.AST) -> bool:
    """Return True if ``expr`` is a ``super(...)`` call expression.

    Args:
        expr (ast.AST): Candidate receiver expression of a method call.

    Returns:
        bool: True when ``expr`` calls ``super(...)``.
    """
    return isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id == "super"


def _check_function_typing(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    filepath: Path,
) -> list[str]:
    """Verify explicit parameter and return type annotations and banned dunder defs on ``node``.

    Args:
        node (ast.FunctionDef | ast.AsyncFunctionDef): Function AST node.
        filepath (Path): Source file path for error reporting.

    Returns:
        list[str]: List of typing violation messages.
    """
    violations: list[str] = []
    if node.name in BANNED_DUNDER_DEFS:
        violations.append(f"{filepath}:{node.lineno} Banned reflection dunder definition '{node.name}'.")
    if node.returns is None:
        violations.append(f"{filepath}:{node.lineno} Function '{node.name}' missing return type annotation.")

    all_args = list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)
    for idx, arg in enumerate(all_args):
        if idx == 0 and arg.arg in ("self", "cls"):
            continue
        if arg.annotation is None:
            violations.append(
                f"{filepath}:{node.lineno} Parameter '{arg.arg}' in '{node.name}' missing type annotation."
            )

    if node.args.vararg is not None and node.args.vararg.annotation is None:
        violations.append(f"{filepath}:{node.lineno} Variadic '*args' in '{node.name}' missing type annotation.")
    if node.args.kwarg is not None and node.args.kwarg.annotation is None:
        violations.append(f"{filepath}:{node.lineno} Keyword '**kwargs' in '{node.name}' missing type annotation.")
    return violations


def _check_call_discipline(node: ast.Call, filepath: Path) -> list[str]:
    """Check an ``ast.Call`` node for banned reflection, cast, operator, or direct dunder calls.

    Args:
        node (ast.Call): Call AST node to inspect.
        filepath (Path): Source file path for error reporting.

    Returns:
        list[str]: Violation messages for ``node``.
    """
    violations: list[str] = []
    if isinstance(node.func, ast.Name) and node.func.id in (BANNED_CALL_NAMES | {"cast"}):
        violations.append(f"{filepath}:{node.lineno} Banned call '{node.func.id}()' used.")
    elif isinstance(node.func, ast.Attribute):
        attr_name = node.func.attr
        if attr_name in BANNED_DIRECT_DUNDER_CALLS and not _is_super_call(node.func.value):
            violations.append(f"{filepath}:{node.lineno} Banned direct dunder method call '.{attr_name}()' used.")
        elif (
            isinstance(node.func.value, ast.Name)
            and node.func.value.id in BANNED_TYPING_MODULES
            and attr_name == "cast"
        ):
            violations.append(f"{filepath}:{node.lineno} Banned call '{node.func.value.id}.cast()' used.")
        elif (
            isinstance(node.func.value, ast.Name)
            and node.func.value.id == "builtins"
            and attr_name in BANNED_CALL_NAMES
        ):
            violations.append(f"{filepath}:{node.lineno} Banned call 'builtins.{attr_name}()' used.")
        elif (
            isinstance(node.func.value, ast.Name)
            and node.func.value.id == "operator"
            and attr_name in BANNED_OPERATOR_ATTRS
        ):
            violations.append(f"{filepath}:{node.lineno} Banned call 'operator.{attr_name}()' used.")
        elif attr_name in BANNED_ATTR_CALLS:
            violations.append(f"{filepath}:{node.lineno} Banned reflection/cast attribute call '.{attr_name}()' used.")
    return violations


def _check_ast_node_discipline(node: ast.AST, filepath: Path) -> list[str]:
    """Check a single AST node for banned symbols, casts, reflection, and dunder hacks.

    Args:
        node (ast.AST): AST node to inspect.
        filepath (Path): Source file path for error reporting.

    Returns:
        list[str]: List of violation messages for ``node``.
    """
    violations: list[str] = []
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        violations.extend(_check_function_typing(node, filepath))
    elif isinstance(node, ast.Name):
        if node.id in BANNED_TYPE_SYMBOLS:
            violations.append(f"{filepath}:{node.lineno} Banned type/symbol '{node.id}' used.")
    elif isinstance(node, ast.Call):
        violations.extend(_check_call_discipline(node, filepath))
    elif isinstance(node, ast.ImportFrom):
        if node.module in BANNED_TYPING_MODULES:
            for alias in node.names:
                if alias.name in BANNED_TYPING_ATTRS:
                    violations.append(f"{filepath}:{node.lineno} Banned import '{node.module}.{alias.name}'.")
        elif node.module == "operator":
            for alias in node.names:
                if alias.name in BANNED_OPERATOR_ATTRS:
                    violations.append(f"{filepath}:{node.lineno} Banned import 'operator.{alias.name}'.")
        elif node.module == "cdd":
            for alias in node.names:
                if alias.name == "_DynamicAttrType":
                    violations.append(f"{filepath}:{node.lineno} Banned import 'cdd._DynamicAttrType'.")
    elif isinstance(node, ast.Attribute):
        if node.attr in BANNED_DUNDER_ATTRS:
            violations.append(f"{filepath}:{node.lineno} Banned dunder attribute access '.{node.attr}'.")
        elif isinstance(node.value, ast.Name):
            if node.value.id in BANNED_TYPING_MODULES and node.attr in BANNED_TYPING_ATTRS:
                violations.append(f"{filepath}:{node.lineno} Banned attribute '{node.value.id}.{node.attr}'.")
            elif node.value.id == "builtins" and node.attr in BANNED_CALL_NAMES:
                violations.append(f"{filepath}:{node.lineno} Banned attribute 'builtins.{node.attr}'.")
            elif node.value.id == "operator" and node.attr in BANNED_OPERATOR_ATTRS:
                violations.append(f"{filepath}:{node.lineno} Banned attribute 'operator.{node.attr}'.")
    elif isinstance(node, ast.ExceptHandler):
        if node.type is None:
            violations.append(f"{filepath}:{node.lineno} Bare 'except:' handler is banned.")
        elif isinstance(node.type, ast.Name) and node.type.id in ("Exception", "BaseException"):
            violations.append(
                f"{filepath}:{node.lineno} Broad 'except {node.type.id}:' handler is banned; "
                "catch specific exception types."
            )
    return violations


def check_file_typing(filepath: Path) -> list[str]:
    """Check ``filepath`` for typing, pragma, and reflection discipline violations.

    Args:
        filepath (Path): Python source or stub file to inspect.

    Returns:
        list[str]: List of violation descriptions.
    """
    source = filepath.read_text(encoding="utf-8")
    try:
        tree = ast.parse(source, filename=str(filepath))
    except SyntaxError as exc:
        return [f"{filepath}:{exc.lineno} SyntaxError: {exc.msg}"]

    violations: list[str] = []
    with filepath.open("rb") as f:
        for tok in tokenize.tokenize(f.readline):
            if tok.type == tokenize.COMMENT:
                compact = tok.string.replace(" ", "").lower()
                if "type:ignore" in compact:
                    violations.append(f"{filepath}:{tok.start[0]} Banned '# type: ignore' comment.")
                elif "pragma:nocover" in compact or "pragma:nobranch" in compact:
                    violations.append(f"{filepath}:{tok.start[0]} Banned coverage pragma suppression comment.")

    for node in ast.walk(tree):
        violations.extend(_check_ast_node_discipline(node, filepath))

    return violations


def _collect_python_files(path: Path) -> list[Path]:
    """Collect ``*.py`` and ``*.pyi`` files under ``path`` in deterministic sorted order.

    Args:
        path (Path): Target file or directory path.

    Returns:
        list[Path]: Sorted list of Python source and stub files.
    """
    if path.is_file():
        return [path]
    return sorted([*path.rglob("*.py"), *path.rglob("*.pyi")])


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for typing and code discipline verification.

    Args:
        argv (Sequence[str] | None): Optional CLI arguments specifying paths to check.

    Returns:
        int: Zero if all files pass, 1 otherwise.
    """
    args = list(argv) if argv is not None else sys.argv[1:]
    paths = [Path(p) for p in args] if args else [Path("src"), Path("scripts"), Path("tests")]
    all_violations: list[str] = []

    for path in paths:
        if not path.exists():
            print(f"Error: {path} does not exist.", file=sys.stderr)
            return 1
        for py_file in _collect_python_files(path):
            all_violations.extend(check_file_typing(py_file))

    for violation in all_violations:
        print(violation, file=sys.stderr)
    return 1 if all_violations else 0


if __name__ == "__main__":
    sys.exit(main())
