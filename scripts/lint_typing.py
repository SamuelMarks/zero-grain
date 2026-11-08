"""AST-based static typing and anti-reflection linter for zero-grain."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import sys
from scripts.check_typing_discipline import main

__all__ = ["main"]


_CLI_RESULT: int | None = sys.exit(main()) if __name__ == "__main__" else None
