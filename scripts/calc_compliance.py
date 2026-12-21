#!/usr/bin/env python3
"""Calculate API and signature compliance against the centralized v2.0.0 Grain snapshot."""

from __future__ import annotations

import ast
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from ml_ecosystem_snapshots import (
    SNAPSHOT_ENVELOPE_JSON_CODEC,
    prove_envelope_valid,
    upgrade_to_hydrated,
)
from ml_ecosystem_snapshots.cli.resolver import resolve_snapshot_path
from ml_switcheroo_types import JsonValue, Ok, Valid

import zero_grain
import zero_grain.experimental
import zero_grain.python

RELEASE_SNAPSHOT_FILENAME: str = "grain_v0.2.19.json"


def _default_snapshot_path() -> Path:
    """Resolve the centralized ``grain_v0.2.19.json`` snapshot path from ``ml_ecosystem_snapshots``.

    Returns:
        Path: Path to ``grain_v0.2.19.json`` inside ``ml_ecosystem_snapshots``.
    """
    resolved = resolve_snapshot_path(RELEASE_SNAPSHOT_FILENAME)
    if isinstance(resolved, Ok):
        return Path(resolved.value)
    return Path(RELEASE_SNAPSHOT_FILENAME)


def _extract_module_exports(init_file: Path) -> set[str]:
    """Parse ``init_file`` via AST to extract all imported, assigned, method, and ``__all__`` symbol names.

    Args:
        init_file (Path): Path to a Python source or ``__init__.py`` file.

    Returns:
        set[str]: Exported symbol names defined in ``init_file``.
    """
    names: set[str] = set()
    if not init_file.is_file():
        return names
    tree = ast.parse(init_file.read_text(encoding="utf-8"), filename=str(init_file))
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, ast.ClassDef):
            names.add(node.name)
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and not item.name.startswith("_"):
                    names.add(item.name)
                elif (
                    isinstance(item, ast.AnnAssign)
                    and isinstance(item.target, ast.Name)
                    and not item.target.id.startswith("_")
                ):
                    names.add(item.target.id)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                names.add(alias.asname if alias.asname is not None else alias.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
            if isinstance(node.value, (ast.List, ast.Tuple)):
                names.update(
                    elt.value for elt in node.value.elts if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                )
    return names


def _collect_exported_names() -> set[str]:
    """Collect all public symbol names exported by ``zero_grain``, ``zero_grain.python``, and ``experimental``.

    Returns:
        set[str]: Set of exported symbol names.
    """
    names: set[str] = set(dir(zero_grain)) | set(dir(zero_grain.python)) | set(dir(zero_grain.experimental))
    root_dir = Path("src/zero_grain")
    for mod_path in sorted(root_dir.rglob("*.py")):
        names |= _extract_module_exports(mod_path)
    return names


def _extract_expected_names_from_json(raw_data: JsonValue) -> set[str]:
    """Extract expected symbol names via ``ProvenSnapshot`` hydration or raw category fallback.

    Args:
        raw_data (JsonValue): Parsed JSON snapshot payload.

    Returns:
        set[str]: Expected API symbol names.
    """
    decoded = SNAPSHOT_ENVELOPE_JSON_CODEC.decode(raw_data)
    if isinstance(decoded, Ok):
        env_val = prove_envelope_valid(decoded.value)
        if isinstance(env_val, Valid):
            hyd_val = upgrade_to_hydrated(env_val.value)
            if isinstance(hyd_val, Valid):
                return {
                    (ref.api_path.split(".")[-1] if ref.api_path else ref.name)
                    for ref in hyd_val.value.all_refs()
                    if ref.name or ref.api_path
                }

    if not isinstance(raw_data, Mapping):
        return set()
    categories = raw_data.get("categories")
    if not isinstance(categories, Mapping):
        return set()

    expected: set[str] = set()
    for items in categories.values():
        if isinstance(items, Sequence) and not isinstance(items, (str, bytes)):
            for item in items:
                if isinstance(item, Mapping):
                    api_path_val = item.get("api_path")
                    name_val = item.get("name")
                    if isinstance(api_path_val, str) and api_path_val:
                        expected.add(api_path_val.split(".")[-1])
                    elif isinstance(name_val, str) and name_val:
                        expected.add(name_val)
    return expected


def calculate_compliance(
    snapshot_path: Path | None = None,
) -> tuple[int, int, list[str]]:
    """Compare exported ``zero_grain`` symbols against ``snapshot_path`` (defaulting to ``grain_v0.2.19.json``).

    Args:
        snapshot_path (Path | None): Optional override path to a JSON snapshot file.

    Returns:
        tuple[int, int, list[str]]: ``(covered_count, total_count, missing_api_names)``.
    """
    target_path = snapshot_path if snapshot_path is not None else _default_snapshot_path()
    raw_text = target_path.read_text(encoding="utf-8")
    raw_data: JsonValue = json.loads(raw_text)
    expected = _extract_expected_names_from_json(raw_data)

    exported = _collect_exported_names()
    covered = expected & exported
    missing = sorted(expected - exported)
    return len(covered), len(expected), missing


def compute_compliance(
    snapshot_path: Path | None = None,
) -> tuple[int, int, list[str]]:
    """Compute ``(total_count, covered_count, missing_api_names)`` against ``snapshot_path``.

    Args:
        snapshot_path (Path | None): Optional override path to a JSON snapshot file.

    Returns:
        tuple[int, int, list[str]]: ``(total_count, covered_count, missing_api_names)``.
    """
    covered_count, total_count, missing = calculate_compliance(snapshot_path)
    return total_count, covered_count, missing


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for API compliance calculation.

    Args:
        argv (Sequence[str] | None): Optional CLI arguments (first argument overrides snapshot path).

    Returns:
        int: Zero if 100% compliant, 1 otherwise.
    """
    args = list(argv) if argv is not None else sys.argv[1:]
    snap: Path | None = Path(args[0]) if args else None
    total, covered_count, missing = compute_compliance(snap)
    pct = (covered_count / total * 100.0) if total > 0 else 100.0

    print(f"Total APIs: {total}")
    print(f"Covered APIs: {covered_count}")
    print(f"Missing APIs: {missing}")
    print(f"Compliance: {pct:.2f}%")

    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
