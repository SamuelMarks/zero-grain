"""Pytest configuration for the zero_grain test suite."""

from __future__ import annotations

import importlib.resources
import shutil
from collections.abc import Iterator, Mapping
from pathlib import Path

import pytest
import zero_jax

from zero_grain._rng import _as_jax_key, _GrainRngs, _split_key_via_jax
from zero_grain._types import ElementTree, FlaxRngStream, JaxArray
from zero_grain.shared_memory_array import _cleanup_all_active_segments


class FrozenDict(Mapping[str, ElementTree]):
    """Lightweight immutable mapping satisfying ``zero_grain._types.FrozenDict``."""

    def __init__(self, mapping: Mapping[str, ElementTree] | None = None) -> None:
        """Initialize ``FrozenDict`` from an optional ``mapping``.

        Args:
            mapping (Mapping[str, ElementTree] | None): Initial key-value entries.
        """
        self._data: dict[str, ElementTree] = dict(mapping) if mapping is not None else {}

    def unfreeze(self) -> dict[str, ElementTree]:
        """Return a mutable shallow dictionary copy of the entries.

        Returns:
            dict[str, ElementTree]: Unfrozen dictionary copy.
        """
        return dict(self._data)

    def __getitem__(self, key: str) -> ElementTree:
        """Return the value stored under ``key``.

        Args:
            key (str): Key to look up.

        Returns:
            ElementTree: Stored entry value.
        """
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        """Return an iterator over keys.

        Returns:
            Iterator[str]: Key iterator.
        """
        return iter(self._data)

    def __len__(self) -> int:
        """Return the number of entries in the frozen mapping.

        Returns:
            int: Entry count.
        """
        return len(self._data)


class State(Mapping[str, ElementTree]):
    """Lightweight state mapping satisfying ``zero_grain._types.FlaxState``."""

    def __init__(self, mapping: Mapping[str, ElementTree] | None = None) -> None:
        """Initialize ``State`` from an optional ``mapping``.

        Args:
            mapping (Mapping[str, ElementTree] | None): Initial state key-value entries.
        """
        self._data: dict[str, ElementTree] = dict(mapping) if mapping is not None else {}

    def flat_state(self) -> dict[str, ElementTree]:
        """Return a shallow dictionary view of the state entries.

        Returns:
            dict[str, ElementTree]: State key-to-value mapping.
        """
        return dict(self._data)

    def update(self, values: Mapping[str, ElementTree]) -> None:
        """Update state entries in place from ``values``.

        Args:
            values (Mapping[str, ElementTree]): Mapping of updated entries.
        """
        self._data.update(values)

    def __getitem__(self, key: str) -> ElementTree:
        """Return the state entry stored under ``key``.

        Args:
            key (str): State entry key.

        Returns:
            ElementTree: Stored entry value.
        """
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        """Return an iterator over top-level state keys.

        Returns:
            Iterator[str]: State key iterator.
        """
        return iter(self._data)

    def __len__(self) -> int:
        """Return the number of top-level entries in the state.

        Returns:
            int: State entry count.
        """
        return len(self._data)


class Variable:
    """Lightweight variable wrapper satisfying ``zero_grain._types.FlaxVariable``."""

    def __init__(self, value: ElementTree, **kwargs: ElementTree) -> None:
        """Initialize ``Variable`` with ``value`` and optional metadata.

        Args:
            value (ElementTree): Wrapped variable payload.
            **kwargs (ElementTree): Optional metadata attributes.
        """
        self._value: ElementTree = value
        self._metadata: dict[str, ElementTree] = dict(kwargs)

    @property
    def value(self) -> ElementTree:
        """Return the wrapped variable payload.

        Returns:
            ElementTree: Current variable payload.
        """
        return self._value

    @value.setter
    def value(self, new_value: ElementTree) -> None:
        """Update the wrapped variable payload in place.

        Args:
            new_value (ElementTree): Replacement variable payload.
        """
        self._value = new_value

    def replace(self, value: ElementTree, **kwargs: ElementTree) -> Variable:
        """Return a new instance of the same runtime variable class with updated ``value``.

        Args:
            value (ElementTree): Replacement variable payload.
            **kwargs (ElementTree): Updated metadata attributes.

        Returns:
            Variable: Reconstructed variable container.
        """
        merged: dict[str, ElementTree] = {**self._metadata, **kwargs}
        cls: type[Variable] = type(self)
        return cls(value, **merged)

    def copy(self) -> Variable:
        """Return a shallow copy of the variable container.

        Returns:
            Variable: Copied variable container.
        """
        cls: type[Variable] = type(self)
        return cls(self._value, **self._metadata)


class Param(Variable):
    """Trainable parameter variable subclass for protocol integration tests."""


class BatchStat(Variable):
    """Batch-statistics variable subclass for protocol mismatch tests."""


class Rngs:
    """Lightweight multi-stream PRNG container satisfying ``zero_grain._types.FlaxRngs``."""

    def __init__(self, seed: int | JaxArray) -> None:
        """Initialize ``default``, ``params``, and ``dropout`` streams from ``seed``.

        Args:
            seed (int | JaxArray): Integer seed or 2-element ``JaxArray`` PRNG key.
        """
        base_key = seed if isinstance(seed, JaxArray) else _as_jax_key(zero_jax.random.PRNGKey(seed & 0xFFFFFFFF))
        keys = _split_key_via_jax(base_key, 3)
        self._inner = _GrainRngs(keys[0], params=keys[1], dropout=keys[2])

    @property
    def default(self) -> FlaxRngStream:
        """Return the ``default`` PRNG stream.

        Returns:
            FlaxRngStream: Default PRNG stream.
        """
        return self._inner.default

    @property
    def params(self) -> FlaxRngStream:
        """Return the ``params`` PRNG stream.

        Returns:
            FlaxRngStream: Parameter initialization PRNG stream.
        """
        return self._inner.params

    @property
    def dropout(self) -> FlaxRngStream:
        """Return the ``dropout`` PRNG stream.

        Returns:
            FlaxRngStream: Dropout PRNG stream.
        """
        return self._inner.dropout

    def __call__(self) -> JaxArray:
        """Draw a fresh PRNG subkey from the ``default`` stream.

        Returns:
            JaxArray: Newly derived 2-element PRNG subkey.
        """
        return self._inner()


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
