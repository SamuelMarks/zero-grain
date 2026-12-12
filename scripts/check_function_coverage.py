#!/usr/bin/env python3
"""AST-versus-``coverage.json`` validator enforcing 100% function, line, and branch execution coverage."""

from __future__ import annotations

import ast
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from ml_switcheroo_ir import Codec, CodecError, Err, JsonCodec, Ok, Result, is_non_bool_int
from ml_switcheroo_ir.typeclasses.codec import JsonValue


@dataclass(frozen=True, slots=True)
class FunctionCoverageEntry:
    """Decoded per-function coverage entry from ``coverage.json``.

    Attributes:
        name (str): Qualified or local function name recorded by ``coverage.py``.
        executed_lines (tuple[int, ...]): Executed statement line numbers inside the function.
        missing_lines (tuple[int, ...]): Unexecuted statement line numbers inside the function.
        missing_branches (tuple[tuple[int, int], ...]): Unexecuted branch arcs inside the function.
    """

    name: str
    executed_lines: tuple[int, ...]
    missing_lines: tuple[int, ...]
    missing_branches: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class FileCoverageEntry:
    """Decoded per-file coverage entry from ``coverage.json``.

    Attributes:
        executed_lines (tuple[int, ...]): Executed line numbers for the file.
        excluded_lines (tuple[int, ...]): Excluded line numbers for the file.
        missing_lines (tuple[int, ...]): Missing line numbers for the file.
        functions (tuple[FunctionCoverageEntry, ...]): Optional per-function coverage breakdown.
    """

    executed_lines: tuple[int, ...]
    excluded_lines: tuple[int, ...]
    missing_lines: tuple[int, ...]
    functions: tuple[FunctionCoverageEntry, ...]


@dataclass(frozen=True, slots=True)
class CoverageReportData:
    """Decoded top-level ``coverage.json`` report structure.

    Attributes:
        files (tuple[tuple[str, FileCoverageEntry], ...]): Normalized file path to coverage payload pairs.
    """

    files: tuple[tuple[str, FileCoverageEntry], ...]


def _parse_int_tuple(raw: JsonValue, field_path: tuple[str | int, ...]) -> Result[CodecError, tuple[int, ...]]:
    """Decode a JSON array of non-boolean integers into ``tuple[int, ...]``.

    Args:
        raw (JsonValue): Candidate JSON list value.
        field_path (tuple[str | int, ...]): Breadcrumb path for ``CodecError`` diagnostics.

    Returns:
        Result[CodecError, tuple[int, ...]]: ``Ok(tuple[int, ...])`` or ``Err(CodecError)``.
    """
    if raw is None:
        return Ok(())
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return Err(
            CodecError(
                path=field_path,
                expected="JSON array of integers",
                actual_description=repr(raw),
                message="Expected integer array in coverage.json",
            )
        )
    acc: list[int] = []
    for idx, elem in enumerate(raw):
        if not is_non_bool_int(elem):
            return Err(
                CodecError(
                    path=(*field_path, idx),
                    expected="integer",
                    actual_description=repr(elem),
                    message="Non-integer line number in coverage.json",
                )
            )
        acc.append(int(elem))
    return Ok(tuple(acc))


def _parse_branch_pairs(
    raw: JsonValue,
    field_path: tuple[str | int, ...],
) -> Result[CodecError, tuple[tuple[int, int], ...]]:
    """Decode a JSON array of ``[src_line, dst_line]`` branch arc pairs.

    Args:
        raw (JsonValue): Candidate JSON branch array.
        field_path (tuple[str | int, ...]): Breadcrumb path for ``CodecError`` diagnostics.

    Returns:
        Result[CodecError, tuple[tuple[int, int], ...]]: ``Ok(branch_pairs)`` or ``Err(CodecError)``.
    """
    if raw is None:
        return Ok(())
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return Err(
            CodecError(
                path=field_path,
                expected="JSON array of [int, int] branch arcs",
                actual_description=repr(raw),
                message="Expected branch pair array in coverage.json",
            )
        )
    pairs: list[tuple[int, int]] = []
    for idx, item in enumerate(raw):
        if (
            not isinstance(item, Sequence)
            or isinstance(item, (str, bytes))
            or len(item) != 2
            or not is_non_bool_int(item[0])
            or not is_non_bool_int(item[1])
        ):
            return Err(
                CodecError(
                    path=(*field_path, idx),
                    expected="[int, int] branch arc",
                    actual_description=repr(item),
                    message="Invalid branch arc entry in coverage.json",
                )
            )
        pairs.append((int(item[0]), int(item[1])))
    return Ok(tuple(pairs))


def _decode_coverage_report_json(raw: JsonValue) -> Result[CodecError, CoverageReportData]:
    """Decode a ``coverage.json`` ``JsonValue`` into ``CoverageReportData``.

    Args:
        raw (JsonValue): Parsed JSON payload from ``coverage.json``.

    Returns:
        Result[CodecError, CoverageReportData]: ``Ok(CoverageReportData)`` or ``Err(CodecError)``.
    """
    if not isinstance(raw, Mapping):
        return Err(
            CodecError(
                path=(),
                expected="JSON object",
                actual_description=repr(raw),
                message="Top-level coverage.json payload must be a JSON object",
            )
        )
    files_raw = raw.get("files")
    if not isinstance(files_raw, Mapping):
        return Err(
            CodecError(
                path=("files",),
                expected="JSON object mapping file paths to coverage records",
                actual_description=repr(files_raw),
                message="coverage.json missing 'files' object",
            )
        )

    decoded_files: list[tuple[str, FileCoverageEntry]] = []
    for file_key, file_val in files_raw.items():
        if not isinstance(file_val, Mapping):
            return Err(
                CodecError(
                    path=("files", file_key),
                    expected="JSON object",
                    actual_description=repr(file_val),
                    message=f"File coverage entry for {file_key!r} must be an object",
                )
            )
        exec_res = _parse_int_tuple(file_val.get("executed_lines"), ("files", file_key, "executed_lines"))
        if isinstance(exec_res, Err):
            return exec_res
        excl_res = _parse_int_tuple(file_val.get("excluded_lines"), ("files", file_key, "excluded_lines"))
        if isinstance(excl_res, Err):
            return excl_res
        miss_res = _parse_int_tuple(file_val.get("missing_lines"), ("files", file_key, "missing_lines"))
        if isinstance(miss_res, Err):
            return miss_res

        funcs_raw = file_val.get("functions")
        fn_entries: list[FunctionCoverageEntry] = []
        if isinstance(funcs_raw, Mapping):
            for fn_name, fn_val in funcs_raw.items():
                if fn_name == "" or not isinstance(fn_val, Mapping):
                    continue
                fn_exec = _parse_int_tuple(
                    fn_val.get("executed_lines"),
                    ("files", file_key, "functions", fn_name, "executed_lines"),
                )
                if isinstance(fn_exec, Err):
                    return fn_exec
                fn_miss = _parse_int_tuple(
                    fn_val.get("missing_lines"),
                    ("files", file_key, "functions", fn_name, "missing_lines"),
                )
                if isinstance(fn_miss, Err):
                    return fn_miss
                fn_branches = _parse_branch_pairs(
                    fn_val.get("missing_branches"),
                    ("files", file_key, "functions", fn_name, "missing_branches"),
                )
                if isinstance(fn_branches, Err):
                    return fn_branches
                fn_entries.append(
                    FunctionCoverageEntry(
                        name=fn_name,
                        executed_lines=fn_exec.value,
                        missing_lines=fn_miss.value,
                        missing_branches=fn_branches.value,
                    )
                )

        decoded_files.append(
            (
                Path(file_key).as_posix(),
                FileCoverageEntry(
                    executed_lines=exec_res.value,
                    excluded_lines=excl_res.value,
                    missing_lines=miss_res.value,
                    functions=tuple(fn_entries),
                ),
            )
        )
    return Ok(CoverageReportData(files=tuple(decoded_files)))


def _encode_coverage_report_json(report: CoverageReportData) -> JsonValue:
    """Encode ``CoverageReportData`` back into a ``coverage.json``-compatible ``JsonValue``.

    Args:
        report (CoverageReportData): Coverage report ADT to encode.

    Returns:
        JsonValue: JSON object representation.
    """
    files_obj: dict[str, JsonValue] = {}
    for file_key, entry in report.files:
        funcs_obj: dict[str, JsonValue] = {
            fn.name: {
                "executed_lines": list(fn.executed_lines),
                "missing_lines": list(fn.missing_lines),
                "missing_branches": [[a, b] for a, b in fn.missing_branches],
            }
            for fn in entry.functions
        }
        files_obj[file_key] = {
            "executed_lines": list(entry.executed_lines),
            "excluded_lines": list(entry.excluded_lines),
            "missing_lines": list(entry.missing_lines),
            "functions": funcs_obj,
        }
    return {"files": files_obj}


COVERAGE_REPORT_JSON_CODEC: JsonCodec[CoverageReportData] = Codec(
    encode=_encode_coverage_report_json,
    decode=_decode_coverage_report_json,
)


def _is_overload_or_abstract_stub(func_node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Return True when ``func_node`` is a non-executable ``@overload``, ``@abstractmethod``, or protocol stub.

    Args:
        func_node (ast.FunctionDef | ast.AsyncFunctionDef): AST function or method definition node.

    Returns:
        bool: True if ``func_node`` has no runtime executable body statements.
    """
    for dec in func_node.decorator_list:
        if isinstance(dec, ast.Name) and dec.id in ("overload", "abstractmethod"):
            return True
        if isinstance(dec, ast.Attribute) and dec.attr in ("overload", "abstractmethod"):
            return True

    for idx, stmt in enumerate(func_node.body):
        is_doc = (
            idx == 0
            and isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        )
        is_ellipsis = (
            isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and stmt.value.value is Ellipsis
        )
        if not is_doc and not is_ellipsis:
            return False
    return True


def _executable_body_lines(func_node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[int]:
    """Collect direct executable statement line numbers belonging to ``func_node``.

    Args:
        func_node (ast.FunctionDef | ast.AsyncFunctionDef): AST function or method definition node.

    Returns:
        set[int]: Line numbers of executable statements inside ``func_node``'s own body.
    """
    lines: set[int] = set()
    stack: list[ast.AST] = []
    for idx, stmt in enumerate(func_node.body):
        is_doc = (
            idx == 0
            and isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        )
        if not is_doc:
            stack.append(stmt)

    while stack:
        curr = stack.pop()
        if isinstance(curr, ast.stmt):
            lines.add(curr.lineno)
        if isinstance(curr, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        stack.extend(ast.iter_child_nodes(curr))
    return lines


def check_function_coverage(
    cov_json_path: str | Path = "coverage.json",
    target_dirs: Sequence[str] = ("src", "scripts"),
) -> list[str]:
    """Verify every executable function in ``target_dirs`` achieves 100% function coverage.

    Args:
        cov_json_path (str | Path): Path to ``coverage.json`` produced by ``pytest --cov``.
        target_dirs (Sequence[str]): Directories or Python files to audit for 100% function coverage.

    Returns:
        list[str]: Human-readable violation messages for any unexecuted functions or missing files.
    """
    cov_path = Path(cov_json_path)
    if not cov_path.is_file():
        return [f"{cov_path}: coverage JSON file does not exist"]

    try:
        raw_json: JsonValue = json.loads(cov_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"{cov_path}:{exc.lineno}: Invalid JSON in coverage report: {exc.msg}"]

    decoded = COVERAGE_REPORT_JSON_CODEC.decode(raw_json)
    if isinstance(decoded, Err):
        return [f"{cov_path}: Failed to decode coverage JSON: {decoded.error.message}"]

    normalized_files: dict[str, FileCoverageEntry] = dict(decoded.value.files)
    violations: list[str] = []

    for entry in target_dirs:
        root = Path(entry)
        if not root.exists():
            violations.append(f"{root.as_posix()}:1: Target path does not exist")
            continue
        py_files = [root] if root.is_file() else sorted(root.rglob("*.py"))
        for py_file in py_files:
            rel_key = py_file.as_posix()
            rel_suffix = rel_key.lstrip("/")
            matching_covs = [
                cov_val
                for cand_key, cov_val in normalized_files.items()
                if cand_key == rel_key or cand_key.endswith(f"/{rel_suffix}")
            ]
            if not matching_covs:
                violations.append(f"{rel_key}:1: File missing from coverage report")
                continue

            file_cov = matching_covs[0]
            for fn_cov in file_cov.functions:
                if fn_cov.missing_lines:
                    violations.append(
                        f"{rel_key}: Function '{fn_cov.name}' has missing lines {list(fn_cov.missing_lines)}"
                    )
                if fn_cov.missing_branches:
                    violations.append(
                        f"{rel_key}: Function '{fn_cov.name}' has missing branches {list(fn_cov.missing_branches)}"
                    )

            covered = set(file_cov.executed_lines) | set(file_cov.excluded_lines)
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not _is_overload_or_abstract_stub(
                    node
                ):
                    body_lines = _executable_body_lines(node)
                    if body_lines and not (body_lines & covered):
                        violations.append(f"{rel_key}:{node.lineno}: Function '{node.name}' was never executed")
    return violations


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point validating 100% function coverage against ``coverage.json``.

    Args:
        argv (Sequence[str] | None): Optional command-line arguments ``[cov_json_path, *target_dirs]``.

    Returns:
        int: Exit code (``0`` when 100% of functions are covered, ``1`` otherwise).
    """
    args = list(argv) if argv is not None else sys.argv[1:]
    cov_json = args[0] if args else "coverage.json"
    targets: Sequence[str] = tuple(args[1:]) if len(args) > 1 else ("src", "scripts")

    violations = check_function_coverage(cov_json_path=cov_json, target_dirs=targets)
    if violations:
        for violation in violations:
            print(f"  {violation}", file=sys.stderr)
        return 1

    print("100% function coverage check passed!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
