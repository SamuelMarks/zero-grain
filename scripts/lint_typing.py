#!/usr/bin/env python3
"""AST-based static typing and anti-reflection linter entry point for zero-grain."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

sys.path[:0] = [str(Path.cwd())]

from scripts.check_typing_discipline import main as _check_typing_main  # noqa: E402

__all__ = ["main"]


def main(argv: Sequence[str] | None = None) -> int:
    """Delegate static typing and anti-reflection verification to ``check_typing_discipline.main``.

    Args:
        argv (Sequence[str] | None): Optional CLI arguments specifying target paths.

    Returns:
        int: Zero if compliant, or 1 if any violations are found.
    """
    return _check_typing_main(argv)


if __name__ == "__main__":
    sys.exit(main())
