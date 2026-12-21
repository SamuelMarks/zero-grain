#!/usr/bin/env python3
"""Verify ``src/`` import boundaries and bidirectional ``requirements.txt`` dependency parity."""

from __future__ import annotations

import ast
import importlib
import re
import sys
import sysconfig
import types
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

_STDLIB_DIR = Path(sysconfig.get_paths()["stdlib"])
_DYNAMIC_STDLIB_NAMES: set[str] = {
    entry.stem.split(".")[0]
    for entry in _STDLIB_DIR.iterdir()
    if (entry.name.startswith("_") and not entry.name.startswith("__"))
    or entry.is_dir()
    or entry.suffix in (".py", ".so", ".pyd")
}

PURE_STD_LIB: frozenset[str] = frozenset(
    set(sys.builtin_module_names)
    | set(sys.stdlib_module_names)
    | _DYNAMIC_STDLIB_NAMES
    | {
        "__future__",
        "typing_extensions",
    }
)

ALLOWED_ECOSYSTEM_PACKAGES: frozenset[str] = frozenset(
    {
        "cdd",
        "ml_ecosystem_snapshots",
        "ml_switcheroo_compiler",
        "ml_switcheroo_ir",
        "ml_switcheroo_types",
        "pydantic",
        "zero_chex",
        "zero_grain",
        "zero_jax",
        "zero_optax",
        "zero_orbax",
    }
)

FORBIDDEN_PACKAGES: frozenset[str] = frozenset({"ml_switcheroo", "zero_flax"})

STD_LIB: frozenset[str] = PURE_STD_LIB | ALLOWED_ECOSYSTEM_PACKAGES

_WHEEL_NAME_RE = re.compile(r"/([a-zA-Z0-9_.-]+?)-\d+\.\d+")
_GIT_REPO_RE = re.compile(r"/([a-zA-Z0-9_.-]+?)(?:\.git)?(?:@|#|$)")
_PEP508_NAME_RE = re.compile(r"^([a-zA-Z0-9_.-]+)")

_PACKAGE_TO_MODULE_ALIASES: dict[str, str] = {
    "cdd_python": "cdd",
    "python_cdd": "cdd",
}


def _normalize_pkg_to_module(raw_pkg: str) -> str:
    """Normalize a distribution or wheel name into its top-level Python import module name.

    Args:
        raw_pkg (str): Raw package or distribution identifier.

    Returns:
        str: Normalized Python import root module name.
    """
    cleaned = raw_pkg.strip().lower().replace("-", "_")
    if cleaned.endswith(".git"):
        cleaned = cleaned[:-4]
    return _PACKAGE_TO_MODULE_ALIASES.get(cleaned, cleaned)


def parse_requirements_modules(
    requirements_path: Path = Path("requirements.txt"),
) -> dict[str, str]:
    """Parse ``requirements_path`` into a map of top-level import module name to requirement line.

    Args:
        requirements_path (Path): Path to ``requirements.txt``.

    Returns:
        dict[str, str]: Mapping from normalized Python module name to raw requirement specification.
    """
    declared: dict[str, str] = {}
    if not requirements_path.is_file():
        return declared
    for raw_line in requirements_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("-"):
            continue
        if ".whl" in line:
            whl_match = _WHEEL_NAME_RE.search(line)
            if whl_match is not None:
                declared[_normalize_pkg_to_module(whl_match.group(1))] = line
                continue
        if "git+" in line or "github.com/" in line:
            git_match = _GIT_REPO_RE.search(line)
            if git_match is not None:
                declared[_normalize_pkg_to_module(git_match.group(1))] = line
                continue
        pep_match = _PEP508_NAME_RE.match(line)
        if pep_match is not None:
            declared[_normalize_pkg_to_module(pep_match.group(1))] = line
    return declared


def _is_permitted_import(top_pkg: str) -> bool:
    """Return True if ``top_pkg`` is an allowed stdlib or approved ecosystem import.

    Args:
        top_pkg (str): Top-level imported module name.

    Returns:
        bool: True when permitted in ``src/``.
    """
    if top_pkg in FORBIDDEN_PACKAGES:
        return False
    return top_pkg in STD_LIB or top_pkg.startswith("zero_")


def check_file(filepath: Path) -> list[str]:
    """Check ``filepath`` for any disallowed non-stdlib imports.

    Args:
        filepath (Path): Python source file to inspect.

    Returns:
        list[str]: List of violation messages.
    """
    try:
        tree = ast.parse(filepath.read_text(encoding="utf-8"), filename=str(filepath))
    except SyntaxError as exc:
        return [f"{filepath}:{exc.lineno}: SyntaxError: {exc.msg}"]

    errors: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_pkg = alias.name.split(".")[0]
                if not _is_permitted_import(top_pkg):
                    errors.append(f"{filepath}:{node.lineno}: Disallowed import '{alias.name}'")
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module is not None:
                top_pkg = node.module.split(".")[0]
                if not _is_permitted_import(top_pkg):
                    errors.append(f"{filepath}:{node.lineno}: Disallowed import from '{node.module}'")
    return errors


def collect_imported_modules(src_root: Path = Path("src")) -> set[str]:
    """Collect all external non-stdlib, non-self top-level module names imported under ``src_root``.

    Args:
        src_root (Path): Root runtime source directory or file.

    Returns:
        set[str]: Set of imported external top-level package names.
    """
    imported: set[str] = set()
    if not src_root.exists():
        return imported
    files = [src_root] if src_root.is_file() else sorted(src_root.rglob("*.py"))
    for filepath in files:
        try:
            tree = ast.parse(filepath.read_text(encoding="utf-8"), filename=str(filepath))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_pkg = alias.name.split(".")[0]
                    if top_pkg not in PURE_STD_LIB and top_pkg != "zero_grain":
                        imported.add(top_pkg)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module is not None:
                top_pkg = node.module.split(".")[0]
                if top_pkg not in PURE_STD_LIB and top_pkg != "zero_grain":
                    imported.add(top_pkg)
    return imported


def check_manifest_used_deps(
    requirements_path: Path = Path("requirements.txt"),
    src_root: Path = Path("src"),
) -> list[str]:
    """Verify bidirectional 'Only depend if you use them' parity between ``src_root`` and ``requirements_path``.

    Args:
        requirements_path (Path): Runtime dependency manifest file.
        src_root (Path): Runtime source directory to audit.

    Returns:
        list[str]: Violation messages for undeclared imports or unused declared dependencies.
    """
    declared = parse_requirements_modules(requirements_path)
    used = collect_imported_modules(src_root)
    violations: list[str] = []

    for pkg in sorted(declared.keys()):
        if pkg in FORBIDDEN_PACKAGES:
            violations.append(f"{requirements_path}: Forbidden package '{pkg}' declared in manifest")
        elif pkg not in ALLOWED_ECOSYSTEM_PACKAGES and not pkg.startswith("zero_"):
            violations.append(f"{requirements_path}: Unapproved non-test dependency '{pkg}' declared in manifest")
        elif pkg not in used:
            violations.append(
                f"{requirements_path}: Unused runtime dependency '{pkg}' ('{declared[pkg]}') has 0 imports in {src_root}"
            )

    for imp in sorted(used):
        if imp not in declared:
            violations.append(
                f"{requirements_path}: Imported external module '{imp}' in {src_root} is missing from {requirements_path}"
            )

    return violations


def verify_runtime_import_closure(
    requirements_path: Path = Path("requirements.txt"),
    forbidden_packages: frozenset[str] = FORBIDDEN_PACKAGES,
    *,
    importer: Callable[[str], types.ModuleType] = importlib.import_module,
    loaded_modules: Mapping[str, types.ModuleType | None] | None = None,
) -> list[str]:
    """Verify every declared runtime dependency and ``zero_grain`` imports without forbidden module leaks.

    Args:
        requirements_path (Path): Runtime dependency manifest file to audit.
        forbidden_packages (frozenset[str]): Top-level package names prohibited from entering ``sys.modules``.
        importer (Callable[[str], types.ModuleType]): Pure module loader callback.
        loaded_modules (Mapping[str, types.ModuleType | None] | None): Optional explicit ``sys.modules`` snapshot.

    Returns:
        list[str]: Human-readable violation messages (empty when the runtime import closure is clean).
    """
    declared_pkgs = sorted(set(parse_requirements_modules(requirements_path).keys()) | {"zero_grain"})
    violations: list[str] = []
    for pkg in declared_pkgs:
        try:
            importer(pkg)
        except ImportError as exc:
            violations.append(f"Runtime import closure failure for '{pkg}': {exc}")

    active_modules: Mapping[str, types.ModuleType | None] = (
        loaded_modules if loaded_modules is not None else sys.modules
    )
    forbidden_loaded = sorted(
        {
            mod_name.split(".")[0]
            for mod_name, mod_obj in active_modules.items()
            if mod_obj is not None and mod_name.split(".")[0] in forbidden_packages
        }
    )
    for root_pkg in forbidden_loaded:
        violations.append(f"Forbidden transitive runtime module loaded: '{root_pkg}'")
    return violations


def main(
    argv: Sequence[str] | None = None,
    *,
    runtime_closure_checker: Callable[[], list[str]] = verify_runtime_import_closure,
) -> int:
    """Verify that all Python files in target directories only import approved modules and match ``requirements.txt``.

    Args:
        argv (Sequence[str] | None): Optional CLI arguments specifying target paths and ``--verify-runtime-closure``.
        runtime_closure_checker (Callable[[], list[str]]): Callback returning runtime import closure violations.

    Returns:
        int: Zero if compliant, or 1 if any disallowed or mismatched dependencies are found.
    """
    raw_args = list(argv) if argv is not None else sys.argv[1:]
    verify_closure = "--verify-runtime-closure" in raw_args
    args = [a for a in raw_args if a != "--verify-runtime-closure"]
    targets = [Path(a) for a in args] if args else [Path("src")]
    exit_code = 0

    for target in targets:
        if not target.exists():
            print(f"{target}: Path does not exist", file=sys.stderr)
            exit_code = 1
            continue
        files = [target] if target.is_file() else sorted(target.rglob("*.py"))
        for filepath in files:
            for error in check_file(filepath):
                print(error, file=sys.stderr)
                exit_code = 1

    if targets == [Path("src")] and Path("requirements.txt").is_file():
        for manifest_err in check_manifest_used_deps(Path("requirements.txt"), Path("src")):
            print(manifest_err, file=sys.stderr)
            exit_code = 1

    if verify_closure:
        for closure_err in runtime_closure_checker():
            print(closure_err, file=sys.stderr)
            exit_code = 1

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
