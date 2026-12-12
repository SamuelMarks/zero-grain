#!/usr/bin/env python3
"""AST-based docstring verifier enforcing 100% module, class, attribute, function, arg, and return coverage."""

from __future__ import annotations

import ast
import re
import sys
from collections.abc import Sequence
from pathlib import Path

BANNED_PLACEHOLDERS: tuple[str, ...] = (
    "Module docstring.",
    "Execute implementation detail.",
    "The computed result.",
    "The return value.",
    "The yielded value.",
    "Docstring for ",
)

_ARGS_SECTION_RE = re.compile(r"^\s*Args:\s*$", re.MULTILINE)
_ATTRS_SECTION_RE = re.compile(r"^\s*Attributes:\s*$", re.MULTILINE)
_RETURNS_SECTION_RE = re.compile(r"^\s*(Returns|Yields):\s*$", re.MULTILINE)
_RAISES_SECTION_RE = re.compile(r"^\s*Raises:\s*$", re.MULTILINE)


def _extract_section_entries(docstring: str, section_header: str) -> set[str]:
    """Extract documented entry names under ``section_header`` (e.g. ``Args:`` or ``Attributes:``).

    Args:
        docstring (str): Raw docstring text.
        section_header (str): Exact section heading line such as ``"Args:"`` or ``"Attributes:"``.

    Returns:
        set[str]: Set of entry names stripped of leading ``*`` characters.
    """
    lines = docstring.splitlines()
    in_section = False
    section_indent: int | None = None
    documented: set[str] = set()

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        indent = len(line) - len(line.lstrip(" "))
        if stripped == section_header:
            in_section = True
            section_indent = indent
            continue
        if in_section:
            if section_indent is not None and indent <= section_indent and stripped.endswith(":"):
                in_section = False
                continue
            match = re.match(r"^\*{0,2}([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:\([^)]*\))?\s*:", stripped)
            if match:
                documented.add(match.group(1))
    return documented


def _extract_documented_params(docstring: str) -> set[str]:
    """Extract parameter names documented under the ``Args:`` section of ``docstring``.

    Args:
        docstring (str): Raw docstring text.

    Returns:
        set[str]: Set of parameter names stripped of leading ``*`` characters.
    """
    return _extract_section_entries(docstring, "Args:")


def _is_non_none_return(annotation: ast.expr | None) -> bool:
    """Check whether a return type annotation represents a non-``None`` return value.

    Args:
        annotation (ast.expr | None): Return annotation AST node.

    Returns:
        bool: True if the function has a non-None return annotation.
    """
    if annotation is None:
        return False
    if isinstance(annotation, ast.Constant) and annotation.value in (None, "None", "NoReturn"):
        return False
    if isinstance(annotation, ast.Attribute) and annotation.attr in ("None", "NoReturn"):
        return False
    return not (isinstance(annotation, ast.Name) and annotation.id in ("None", "NoReturn"))


def _has_yield_in_body(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Check whether ``node`` directly yields values (excluding nested functions).

    Args:
        node (ast.FunctionDef | ast.AsyncFunctionDef): Function AST node.

    Returns:
        bool: True if ``node`` contains an ``ast.Yield`` or ``ast.YieldFrom``.
    """
    stack: list[ast.AST] = list(node.body)
    while stack:
        curr = stack.pop()
        if isinstance(curr, (ast.Yield, ast.YieldFrom)):
            return True
        if not isinstance(curr, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            stack.extend(ast.iter_child_nodes(curr))
    return False


def _has_direct_raise_in_body(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Check whether ``node`` directly raises an exception (excluding nested defs and ``NoReturn`` helpers).

    Args:
        node (ast.FunctionDef | ast.AsyncFunctionDef): Function AST node.

    Returns:
        bool: True if ``node`` contains a direct ``raise <exc>`` statement.
    """
    if not _is_non_none_return(node.returns) and node.returns is not None:
        if isinstance(node.returns, ast.Name) and node.returns.id == "NoReturn":
            return True
        if isinstance(node.returns, ast.Attribute) and node.returns.attr == "NoReturn":
            return True
    stack: list[ast.AST] = list(node.body)
    while stack:
        curr = stack.pop()
        if isinstance(curr, ast.Raise) and curr.exc is not None:
            return True
        if not isinstance(curr, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            stack.extend(ast.iter_child_nodes(curr))
    return False


def _is_src_runtime_file(filepath: Path) -> bool:
    """Return True if ``filepath`` resides inside the runtime ``src/`` directory.

    Args:
        filepath (Path): Candidate Python source path.

    Returns:
        bool: True when ``src`` is in ``filepath.parts``.
    """
    return "src" in filepath.parts


def _is_protocol_class(node: ast.ClassDef) -> bool:
    """Return True if ``node`` inherits directly from ``Protocol``.

    Args:
        node (ast.ClassDef): Class definition AST node.

    Returns:
        bool: True when ``Protocol`` appears in ``node.bases``.
    """
    for base in node.bases:
        target = base.value if isinstance(base, ast.Subscript) else base
        if isinstance(target, ast.Name) and target.id == "Protocol":
            return True
        if isinstance(target, ast.Attribute) and target.attr == "Protocol":
            return True
    return False


def _check_class_docstrings(node: ast.ClassDef, filepath: Path) -> list[str]:
    """Validate class docstring and public ``Attributes:`` entries on ``node``.

    Args:
        node (ast.ClassDef): Class AST node.
        filepath (Path): Source file path.

    Returns:
        list[str]: Violation messages for ``node``.
    """
    violations: list[str] = []
    cls_doc = ast.get_docstring(node)
    if not cls_doc or not cls_doc.strip():
        violations.append(f"{filepath}:{node.lineno}: Class '{node.name}' is missing a docstring")
        return violations

    for banned in BANNED_PLACEHOLDERS:
        if banned in cls_doc:
            violations.append(f"{filepath}:{node.lineno}: Class '{node.name}' contains banned placeholder '{banned}'")

    if _is_src_runtime_file(filepath) and not node.name.startswith("_") and not _is_protocol_class(node):
        public_ann_fields = [
            stmt.target.id
            for stmt in node.body
            if isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and not stmt.target.id.startswith("_")
            and stmt.target.id != "model_config"
        ]
        if public_ann_fields:
            if not _ATTRS_SECTION_RE.search(cls_doc):
                violations.append(
                    f"{filepath}:{node.lineno}: Class '{node.name}' is missing 'Attributes:' section for {public_ann_fields}"
                )
            else:
                doc_attrs = _extract_section_entries(cls_doc, "Attributes:")
                for field_name in public_ann_fields:
                    if field_name not in doc_attrs:
                        violations.append(
                            f"{filepath}:{node.lineno}: Class '{node.name}' is missing 'Attributes:' entry for '{field_name}'"
                        )
    return violations


def check_file_docstrings(filepath: Path) -> list[str]:
    """Verify module, class, attribute, function, argument, return, and raises docstrings in ``filepath``.

    Args:
        filepath (Path): Python file to inspect.

    Returns:
        list[str]: List of docstring violation strings.
    """
    source = filepath.read_text(encoding="utf-8")
    try:
        tree = ast.parse(source, filename=str(filepath))
    except SyntaxError as exc:
        return [f"{filepath}:{exc.lineno}: SyntaxError: {exc.msg}"]

    violations: list[str] = []
    mod_doc = ast.get_docstring(tree)
    if not mod_doc or not mod_doc.strip():
        violations.append(f"{filepath}:1: Missing module docstring")
    else:
        for banned in BANNED_PLACEHOLDERS:
            if banned in mod_doc:
                violations.append(f"{filepath}:1: Banned placeholder in module docstring: '{banned}'")

    in_src = _is_src_runtime_file(filepath)

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            violations.extend(_check_class_docstrings(node, filepath))

        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn_doc = ast.get_docstring(node)
            if not fn_doc or not fn_doc.strip():
                violations.append(f"{filepath}:{node.lineno}: Function '{node.name}' is missing a docstring")
                continue

            for banned in BANNED_PLACEHOLDERS:
                if banned in fn_doc:
                    violations.append(
                        f"{filepath}:{node.lineno}: Function '{node.name}' contains banned placeholder '{banned}'"
                    )

            all_args: list[str] = []
            for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
                if arg.arg not in ("self", "cls"):
                    all_args.append(arg.arg)
            if node.args.vararg is not None:
                all_args.append(node.args.vararg.arg)
            if node.args.kwarg is not None:
                all_args.append(node.args.kwarg.arg)

            if all_args:
                if not _ARGS_SECTION_RE.search(fn_doc):
                    violations.append(
                        f"{filepath}:{node.lineno}: Function '{node.name}' is missing 'Args:' section for {all_args}"
                    )
                else:
                    documented_params = _extract_documented_params(fn_doc)
                    for param in all_args:
                        if param not in documented_params:
                            violations.append(
                                f"{filepath}:{node.lineno}: Function '{node.name}' is missing docstring entry for parameter '{param}'"
                            )
                    for extra_param in sorted(documented_params - set(all_args)):
                        violations.append(
                            f"{filepath}:{node.lineno}: Function '{node.name}' documents unknown parameter '{extra_param}'"
                        )

            if (
                node.name != "__init__"
                and (_is_non_none_return(node.returns) or _has_yield_in_body(node))
                and not _RETURNS_SECTION_RE.search(fn_doc)
            ):
                violations.append(
                    f"{filepath}:{node.lineno}: Function '{node.name}' has non-None return annotation "
                    "but is missing 'Returns:' or 'Yields:' section"
                )

            if in_src and _has_direct_raise_in_body(node) and not _RAISES_SECTION_RE.search(fn_doc):
                violations.append(
                    f"{filepath}:{node.lineno}: Function '{node.name}' directly raises an exception "
                    "but is missing 'Raises:' section"
                )

    return violations


def main(argv: Sequence[str] | None = None) -> int:
    """Run docstring verification across target paths.

    Args:
        argv (Sequence[str] | None): Target files or directories to check.

    Returns:
        int: Zero if no violations exist, or 1 if any violations are found.
    """
    args = list(argv) if argv is not None else sys.argv[1:]
    targets = [Path(a) for a in args] if args else [Path("src"), Path("scripts"), Path("tests")]
    all_violations: list[str] = []

    for target in targets:
        if not target.exists():
            all_violations.append(f"{target}: Path does not exist")
            continue
        files = [target] if target.is_file() else sorted(target.rglob("*.py"))
        for py_file in files:
            all_violations.extend(check_file_docstrings(py_file))

    for violation in all_violations:
        print(violation, file=sys.stderr)
    return 1 if all_violations else 0


if __name__ == "__main__":
    sys.exit(main())
