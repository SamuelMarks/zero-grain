"""Pytest configuration for the zero_grain test suite."""

from __future__ import annotations

import importlib.resources
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest

from zero_grain.shared_memory_array import _cleanup_all_active_segments


@pytest.fixture(autouse=True)
def zero_grain_test_env() -> Iterator[None]:
    """Provide a clean test execution context and remove ephemeral testdata after each test.

    Yields:
        None: Execution control to the running test.
    """
    pkg_root = Path(str(importlib.resources.files("zero_grain"))).resolve()
    try:
        yield
    finally:
        _cleanup_all_active_segments()
        shutil.rmtree(pkg_root / "_src", ignore_errors=True)
        shutil.rmtree(pkg_root / "python" / "_src", ignore_errors=True)
