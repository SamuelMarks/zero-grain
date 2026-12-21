"""Strongly typed structural protocols, type variables, and CheckedIso bridges for zero-grain."""

from __future__ import annotations

import dataclasses
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Protocol, TypeAlias, TypedDict, TypeGuard, TypeVar, Union, runtime_checkable

from ml_switcheroo_compiler.contracts import CheckedIso
from ml_switcheroo_compiler.core.device import Device as CompilerDevice
from ml_switcheroo_compiler.core.tensor import Tensor as CompilerTensor
from ml_switcheroo_compiler.core.tensor import TensorConfig as CompilerTensorConfig
from ml_switcheroo_types import (
    DEVICE_STR_CODEC,
    DTYPE_STR_CODEC,
    TREE_DEF_EQ,
    TREE_DEF_HASH,
    TREE_DEF_PRETTY,
    UTF8_BYTES_STR_CODEC,
    Codec,
    CodecError,
    DType,
    Err,
    Ok,
    Result,
    TensorShape,
    TreeDef,
    ValidatedShape,
    validate_concrete_shape,
)
from zero_jax._algebra.dialect import ZERO_JAX_TENSOR_ISO
from zero_jax._types import ArrayLikeSpec as JaxArrayLikeSpec
from zero_jax._types import ShapeDim as JaxShapeDim
from zero_jax.numpy import ndarray as JaxArray

from zero_grain._errors import GrainDomainError, UnsupportedArrayConversionFault
from zero_grain._exceptions import raise_grain_boundary

CompilerDType = DType

JAX_COMPILER_TENSOR_ISO: CheckedIso[JaxArray, CompilerTensor] = ZERO_JAX_TENSOR_ISO

ScalarElement: TypeAlias = Union[int, float, bool, str, bytes, complex, None]
NestedNumericList: TypeAlias = Union[int, float, bool, complex, list["NestedNumericList"]]
_PYTHON_SCALAR_DTYPE_NAMES: dict[type[int | float | bool | complex], str] = {
    bool: "bool",
    int: "int64",
    float: "float64",
    complex: "complex128",
}


@runtime_checkable
class SliceProtocol(Protocol):
    """Protocol representing a Python ``slice`` object."""

    def indices(self, length: int) -> tuple[int, int, int]:
        """Compute ``(start, stop, step)`` for a sequence of ``length``.

        Args:
            length (int): Target sequence length.

        Returns:
            tuple[int, int, int]: Concrete ``(start, stop, step)`` indices.
        """


@runtime_checkable
class DTypeProtocol(Protocol):
    """Protocol representing an array data type descriptor."""

    @property
    def name(self) -> str:
        """Return the string name of the data type.

        Returns:
            str: Data type name.
        """


@runtime_checkable
class ObjectDTypeProtocol(DTypeProtocol, Protocol):
    """Protocol representing a NumPy-like data type exposing ``hasobject``."""

    @property
    def hasobject(self) -> bool:
        """Return True if the data type contains Python objects.

        Returns:
            bool: Whether the dtype holds Python object references.
        """


DTypeSpec: TypeAlias = Union[
    DTypeProtocol,
    JaxArrayLikeSpec,
    str,
    type[int],
    type[float],
    type[complex],
    type[bool],
    None,
]


def dtype_name(dtype: DTypeSpec) -> str:
    """Resolve a ``DTypeSpec`` descriptor, string, or Python scalar type into a canonical dtype name.

    Args:
        dtype (DTypeSpec): Data type object, string, scalar type, or None.

    Returns:
        str: Canonical dtype name string.
    """
    if isinstance(dtype, DTypeProtocol):
        return dtype.name
    if isinstance(dtype, type) and dtype in _PYTHON_SCALAR_DTYPE_NAMES:
        return _PYTHON_SCALAR_DTYPE_NAMES[dtype]
    return str(dtype or "float64")


@runtime_checkable
class ArrayFlagsProtocol(Protocol):
    """Protocol representing memory layout flags of an array."""

    @property
    def c_contiguous(self) -> bool:
        """Return True if the array is C-contiguous in memory.

        Returns:
            bool: Whether the array is C-contiguous.
        """


def concrete_shape(raw_shape: Sequence[JaxShapeDim]) -> tuple[int, ...]:
    """Normalize a ``zero_jax`` or ``ArrayProtocol`` shape sequence into concrete ``int`` dimensions.

    Args:
        raw_shape (Sequence[JaxShapeDim]): Raw shape tuple containing concrete or symbolic dimensions.

    Returns:
        tuple[int, ...]: Concrete integer shape tuple.
    """
    return tuple(int(str(d)) for d in raw_shape)


@runtime_checkable
class ArrayProtocol(Protocol):
    """Protocol representing a multidimensional array across NumPy, zero-jax, ZeroArray, and CompilerTensor."""

    @property
    def shape(self) -> tuple[JaxShapeDim, ...]:
        """Return the array dimensions.

        Returns:
            tuple[JaxShapeDim, ...]: Shape tuple.
        """

    @property
    def ndim(self) -> int:
        """Return the number of array dimensions.

        Returns:
            int: Number of dimensions.
        """

    @property
    def dtype(self) -> DTypeSpec:
        """Return the array data type descriptor.

        Returns:
            DTypeSpec: Data type object, string, or scalar type.
        """


FlaxArrayProtocol: TypeAlias = ArrayProtocol


@runtime_checkable
class FrozenDict(Protocol):
    """Structural protocol for immutable Flax-compatible ``FrozenDict`` mappings."""

    def __init__(self, mapping: Mapping[str, ElementTree]) -> None:
        """Initialize the frozen dictionary from ``mapping``.

        Args:
            mapping (Mapping[str, ElementTree]): Source key-to-value mapping.
        """

    def unfreeze(self) -> Mapping[str, ElementTree]:
        """Return a mutable or unfrozen shallow mapping copy of the entries.

        Returns:
            Mapping[str, ElementTree]: Unfrozen key-to-value mapping.
        """

    def items(self) -> Iterable[tuple[str, ElementTree]]:
        """Return an iterable view over ``(key, value)`` pairs.

        Returns:
            Iterable[tuple[str, ElementTree]]: Key-value entry pairs.
        """

    def __getitem__(self, key: str) -> ElementTree:
        """Return the entry value associated with ``key``.

        Args:
            key (str): Mapping key to look up.

        Returns:
            ElementTree: Value stored under ``key``.
        """

    def __iter__(self) -> Iterator[str]:
        """Return an iterator over keys in the frozen mapping.

        Returns:
            Iterator[str]: Key iterator.
        """

    def __len__(self) -> int:
        """Return the number of entries in the frozen mapping.

        Returns:
            int: Entry count.
        """


@runtime_checkable
class FlaxState(Protocol):
    """Structural protocol for Flax NNX-compatible ``State`` mappings."""

    def __init__(self, mapping: Mapping[str, ElementTree]) -> None:
        """Initialize the state container from ``mapping``.

        Args:
            mapping (Mapping[str, ElementTree]): Initial state key-to-value mapping.
        """

    def flat_state(self) -> Mapping[str, ElementTree]:
        """Return a flattened mapping representation of the state entries.

        Returns:
            Mapping[str, ElementTree]: Flattened state mapping.
        """

    def items(self) -> Iterable[tuple[str, ElementTree]]:
        """Return an iterable view over ``(key, value)`` state entries.

        Returns:
            Iterable[tuple[str, ElementTree]]: Key-value state pairs.
        """

    def update(self, values: Mapping[str, ElementTree]) -> None:
        """Update state entries in place from ``values``.

        Args:
            values (Mapping[str, ElementTree]): Mapping of state updates to apply.
        """

    def __getitem__(self, key: str) -> ElementTree:
        """Return the state entry associated with ``key``.

        Args:
            key (str): State entry key.

        Returns:
            ElementTree: Value or nested state stored under ``key``.
        """

    def __iter__(self) -> Iterator[str]:
        """Return an iterator over top-level state keys.

        Returns:
            Iterator[str]: State key iterator.
        """

    def __len__(self) -> int:
        """Return the number of top-level entries in the state mapping.

        Returns:
            int: Top-level entry count.
        """


@runtime_checkable
class FlaxVariableBase(Protocol):
    """Structural protocol for Flax NNX variable wrapper base containers."""

    def __init__(self, value: ElementTree, **kwargs: ElementTree) -> None:
        """Initialize the variable wrapper with ``value`` and optional metadata.

        Args:
            value (ElementTree): Wrapped variable payload.
            **kwargs (ElementTree): Optional variable metadata attributes.
        """

    @property
    def value(self) -> ElementTree:
        """Return the wrapped variable payload.

        Returns:
            ElementTree: Current variable payload.
        """

    def replace(self, value: ElementTree, **kwargs: ElementTree) -> FlaxVariableBase:
        """Return a new variable container with updated ``value`` and metadata.

        Args:
            value (ElementTree): Replacement variable payload.
            **kwargs (ElementTree): Updated metadata attributes.

        Returns:
            FlaxVariableBase: Reconstructed variable container.
        """

    def copy(self) -> FlaxVariableBase:
        """Return a shallow copy of the variable container.

        Returns:
            FlaxVariableBase: Copied variable container.
        """


@runtime_checkable
class FlaxVariable(FlaxVariableBase, Protocol):
    """Structural protocol for Flax NNX ``Variable`` and ``Param`` wrappers."""

    def replace(self, value: ElementTree, **kwargs: ElementTree) -> FlaxVariable:
        """Return a new variable container with updated ``value`` and metadata.

        Args:
            value (ElementTree): Replacement variable payload.
            **kwargs (ElementTree): Updated metadata attributes.

        Returns:
            FlaxVariable: Reconstructed variable container.
        """

    def copy(self) -> FlaxVariable:
        """Return a shallow copy of the variable container.

        Returns:
            FlaxVariable: Copied variable container.
        """


@runtime_checkable
class FlaxRngStream(Protocol):
    """Structural protocol for a stateful Flax-compatible PRNG stream."""

    @property
    def key(self) -> JaxArray:
        """Return the current PRNG key array of the stream.

        Returns:
            JaxArray: Current 2-element PRNG key array.
        """

    def __call__(self) -> JaxArray:
        """Split internal stream state and return a fresh PRNG subkey.

        Returns:
            JaxArray: Newly derived 2-element PRNG subkey.
        """


@runtime_checkable
class FlaxRngs(Protocol):
    """Structural protocol for a multi-stream Flax-compatible ``Rngs`` container."""

    @property
    def default(self) -> FlaxRngStream:
        """Return the default PRNG stream.

        Returns:
            FlaxRngStream: Default PRNG stream instance.
        """

    def __call__(self) -> JaxArray:
        """Draw a fresh PRNG subkey from the default stream.

        Returns:
            JaxArray: Newly derived 2-element PRNG subkey.
        """


@runtime_checkable
class FlaggedArrayProtocol(ArrayProtocol, Protocol):
    """Protocol representing a multidimensional array exposing memory layout ``flags``."""

    @property
    def flags(self) -> ArrayFlagsProtocol:
        """Return the array memory flags.

        Returns:
            ArrayFlagsProtocol: Memory layout flags.
        """


@runtime_checkable
class ToListArrayProtocol(Protocol):
    """Protocol representing an array exposing a ``tolist()`` conversion method."""

    def tolist(self) -> list[ScalarElement] | list[NestedNumericList] | ScalarElement:
        """Convert the array into nested Python lists or a scalar.

        Returns:
            list[ScalarElement] | list[NestedNumericList] | ScalarElement: Nested list or scalar representation.
        """


@runtime_checkable
class BytesExportArrayProtocol(ArrayProtocol, Protocol):
    """Protocol representing an array exposing a ``tobytes()`` byte serialization method."""

    def tobytes(self) -> bytes:
        """Serialize the array buffer to contiguous raw bytes.

        Returns:
            bytes: Raw buffer bytes.
        """


@runtime_checkable
class ZeroArrayProtocol(ArrayProtocol, Protocol):
    """Protocol representing a ``zero_chex.types.ZeroArray`` exposing ``to_list()``."""

    def to_list(self) -> list[int | float | complex | bool]:
        """Return a flat list of scalar elements in the array.

        Returns:
            list[int | float | complex | bool]: Flat scalar values.
        """


class DataclassProtocol(Protocol):
    """Structural protocol representing an initialized ``dataclasses.dataclass`` instance.

    Narrowed exclusively via ``is_dataclass_instance`` using ``dataclasses.is_dataclass``
    without accessing dunder attributes directly.
    """


@runtime_checkable
class MappableDataclassProtocol(Protocol):
    """Protocol for ``zero_chex.dataclass`` instances registered with mappable access."""

    def __init__(self, **kwargs: ElementTree) -> None:
        """Initialize the mappable dataclass from field keyword arguments.

        Args:
            **kwargs (ElementTree): Field names and values.
        """

    def chex_mappable_fields(self) -> tuple[str, ...]:
        """Return the ordered tuple of field names in the dataclass.

        Returns:
            tuple[str, ...]: Ordered field names.
        """

    def chex_field_values(self) -> tuple[ElementTree, ...]:
        """Return the ordered tuple of field values in the dataclass.

        Returns:
            tuple[ElementTree, ...]: Ordered field values.
        """


@runtime_checkable
class SharedMemoryMetadataProtocol(Protocol):
    """Protocol representing shared memory array metadata.

    Attributes:
        name (str): Unique OS shared memory segment identifier.
        shape (tuple[int, ...]): Array shape tuple.
    """

    name: str
    shape: tuple[int, ...]

    def close_and_unlink(self) -> None:
        """Close and unlink the shared memory segment."""


@runtime_checkable
class ArrayConvertibleProtocol(Protocol):
    """Protocol for objects implementing ``to_numpy()`` conversion."""

    def to_numpy(self) -> ArrayProtocol:
        """Convert the instance into an array.

        Returns:
            ArrayProtocol: Resulting array.
        """


@runtime_checkable
class NamedTupleProtocol(Protocol):
    """Protocol for ``collections.namedtuple`` and ``typing.NamedTuple`` instances.

    Attributes:
        _fields (tuple[str, ...]): Ordered field names declared on the ``NamedTuple``.
    """

    _fields: tuple[str, ...]

    def _asdict(self) -> dict[str, ElementTree]:
        """Return an ordered field-to-value mapping for the named tuple.

        Returns:
            dict[str, ElementTree]: Mapping of field names to element values.
        """

    def _make(self, iterable: Iterable[ElementTree]) -> NamedTupleProtocol:
        """Construct a new instance of the same named tuple class from ``iterable``.

        Args:
            iterable (Iterable[ElementTree]): Ordered field values.

        Returns:
            NamedTupleProtocol: Reconstructed named tuple instance.
        """


@runtime_checkable
class RNGGeneratorProtocol(Protocol):
    """Protocol for deterministic random number generators."""

    def random(self) -> float:
        """Return a random floating-point number in ``[0.0, 1.0)``.

        Returns:
            float: Uniformly distributed float in ``[0.0, 1.0)``.
        """

    def uniform(self, low: float = 0.0, high: float = 1.0) -> float:
        """Return a random floating-point number in ``[low, high)``.

        Args:
            low (float): Lower bound of the interval.
            high (float): Upper bound of the interval.

        Returns:
            float: Sampled float value.
        """

    def integers(self, low: int, high: int | None = None) -> int:
        """Return a random integer from ``[0, low)`` or ``[low, high)``.

        Args:
            low (int): Lowest integer (or exclusive upper bound if ``high`` is None).
            high (int | None): Exclusive upper bound when provided.

        Returns:
            int: Sampled integer.
        """

    def permutation(self, x: int | Sequence[int]) -> list[int] | ArrayProtocol:
        """Return a randomly permuted sequence of integers.

        Args:
            x (int | Sequence[int]): Upper bound integer ``n`` or sequence to permute.

        Returns:
            list[int] | ArrayProtocol: Permuted sequence.
        """


@runtime_checkable
class NumpyRandomModuleProtocol(Protocol):
    """Protocol representing ``numpy.random`` module functions."""

    def default_rng(self, seed: int | None = None) -> RNGGeneratorProtocol:
        """Construct a default NumPy Generator.

        Args:
            seed (int | None): Optional integer seed.

        Returns:
            RNGGeneratorProtocol: Initialized generator.
        """


@runtime_checkable
class NumpyModuleProtocol(Protocol):
    """Protocol representing ``numpy`` or ``zero_jax.numpy`` array creation functions.

    Attributes:
        ndarray (type[ArrayProtocol]): Concrete array type constructor.
        random (NumpyRandomModuleProtocol): Random generator namespace.
    """

    ndarray: type[ArrayProtocol]
    random: NumpyRandomModuleProtocol

    def array(
        self,
        obj: Sequence[ElementTree] | ElementTree,
        dtype: DTypeSpec = None,
    ) -> ArrayProtocol:
        """Create an array from ``obj``.

        Args:
            obj (Sequence[ElementTree] | ElementTree): Input sequence or value.
            dtype (DTypeSpec): Optional explicit data type override.

        Returns:
            ArrayProtocol: Constructed array.
        """

    def asarray(
        self,
        obj: Sequence[ElementTree] | ElementTree,
        dtype: DTypeSpec = None,
    ) -> ArrayProtocol:
        """Convert ``obj`` to an array.

        Args:
            obj (Sequence[ElementTree] | ElementTree): Input sequence or value.
            dtype (DTypeSpec): Optional explicit data type override.

        Returns:
            ArrayProtocol: Constructed array.
        """

    def zeros_like(self, a: ArrayProtocol) -> ArrayProtocol:
        """Return an array of zeros with the same shape and type as ``a``.

        Args:
            a (ArrayProtocol): Reference array.

        Returns:
            ArrayProtocol: Zero-filled array.
        """


class _ZeroJaxRandomAdapter:
    """Adapter providing ``default_rng`` for ``_ZeroJaxNumpyAdapter``."""

    def default_rng(self, seed: int | None = None) -> RNGGeneratorProtocol:
        """Construct a ``DeterministicGenerator`` seeded with ``seed``.

        Args:
            seed (int | None): Optional integer seed.

        Returns:
            RNGGeneratorProtocol: Deterministic random generator.
        """
        from zero_grain._rng import DeterministicGenerator

        return DeterministicGenerator(seed=seed)


def _infer_nested_list_and_shape(
    obj: Sequence[ElementTree] | ElementTree,
) -> tuple[NestedNumericList, tuple[int, ...], str]:
    """Convert ``obj`` into nested numeric lists alongside its inferred ``(shape, dtype_name)``.

    Uses ``JAX_COMPILER_TENSOR_ISO`` and public ``CompilerTensor.data`` / ``.tolist()`` accessors
    without reaching into private ``_tensor`` or ``_data`` fields.

    Args:
        obj (Sequence[ElementTree] | ElementTree): Input sequence or scalar value.

    Returns:
        tuple[NestedNumericList, tuple[int, ...], str]: ``(nested_payload, shape, dtype_str)``.
    """
    if isinstance(obj, JaxArray):
        obj_shape = concrete_shape(obj.shape)
        iso_res = JAX_COMPILER_TENSOR_ISO.to_target(obj)
        raw_data = iso_res.value.data if isinstance(iso_res, Ok) else None
        if isinstance(raw_data, (int, float, bool)):
            return raw_data, obj_shape, dtype_name(obj.dtype)
        if isinstance(raw_data, Sequence) and not isinstance(raw_data, (str, bytes)):
            seq_items: list[ElementTree] = [item for item in raw_data if isinstance(item, (int, float, bool, list))]
            seq_res, _, _ = _infer_nested_list_and_shape(seq_items)
            return seq_res, obj_shape, dtype_name(obj.dtype)
        listed_jax = array_to_list(obj)
        return (
            [x for x in listed_jax if isinstance(x, (int, float, bool, complex, list))]
            if isinstance(listed_jax, list)
            else (listed_jax if isinstance(listed_jax, (int, float, bool, complex)) else 0),
            obj_shape,
            dtype_name(obj.dtype),
        )
    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
        if len(obj) == 0:
            return [], (0,), "float64"
        sub_results = [_infer_nested_list_and_shape(item) for item in obj]
        sub_lists: list[NestedNumericList] = [r[0] for r in sub_results]
        first_sub_shape = sub_results[0][1]
        dtypes = {r[2] for r in sub_results}
        merged_dt = "float64" if ("float64" in dtypes or "float32" in dtypes) else sub_results[0][2]
        return sub_lists, (len(obj), *first_sub_shape), merged_dt
    if isinstance(obj, bool):
        return obj, (), "bool"
    if isinstance(obj, int):
        return obj, (), "int64"
    if isinstance(obj, float):
        return obj, (), "float64"
    return 0, (), "int64"


def _make_zero_nested_list(shape: tuple[int, ...], zero_scalar: int | float | bool) -> NestedNumericList:
    """Build a nested list of zeros matching ``shape``.

    Args:
        shape (tuple[int, ...]): Target tensor shape.
        zero_scalar (int | float | bool): Scalar zero value.

    Returns:
        NestedNumericList: Nested zero list or scalar if 0-D.
    """
    if len(shape) <= 1:
        return [zero_scalar for _ in range(shape[0])] if shape else zero_scalar
    sub = _make_zero_nested_list(shape[1:], zero_scalar)
    return [sub for _ in range(shape[0])]


def _pad_nested_list(
    data: NestedNumericList,
    shape: tuple[int, ...],
    pad_width: tuple[tuple[int, int], ...],
    fill: int | float | bool,
) -> NestedNumericList:
    """Recursively pad a nested list along each axis according to ``pad_width``.

    Args:
        data (NestedNumericList): Input nested list or scalar.
        shape (tuple[int, ...]): Shape of ``data``.
        pad_width (tuple[tuple[int, int], ...]): Per-axis ``(before, after)`` padding counts.
        fill (int | float | bool): Constant padding scalar.

    Returns:
        NestedNumericList: Padded nested list matching padded dimensions.
    """
    if not shape or not pad_width or not isinstance(data, list):
        return data
    before, after = pad_width[0]
    rest_shape = shape[1:]
    rest_pad = pad_width[1:]
    padded_rest_shape = tuple(
        dim + (rest_pad[i][0] + rest_pad[i][1] if i < len(rest_pad) else 0) for i, dim in enumerate(rest_shape)
    )
    padded_children: list[NestedNumericList] = [_pad_nested_list(item, rest_shape, rest_pad, fill) for item in data]
    before_rows = [_make_zero_nested_list(padded_rest_shape, fill) for _ in range(max(0, before))]
    after_rows = [_make_zero_nested_list(padded_rest_shape, fill) for _ in range(max(0, after))]
    return [*before_rows, *padded_children, *after_rows]


class _ZeroJaxNumpyAdapter:
    """Adapter wrapping ``zero_jax.numpy`` to satisfy ``NumpyModuleProtocol`` with dtype preservation.

    Attributes:
        ndarray (type[ArrayProtocol]): ``zero_jax.numpy.ndarray`` class reference.
        random (NumpyRandomModuleProtocol): Deterministic random adapter.
    """

    ndarray: type[ArrayProtocol] = JaxArray
    random: NumpyRandomModuleProtocol = _ZeroJaxRandomAdapter()

    def array(
        self,
        obj: Sequence[ElementTree] | ElementTree,
        dtype: DTypeSpec = None,
    ) -> JaxArray:
        """Create a ``zero_jax`` array from ``obj`` without mutating ``sys.modules``.

        Args:
            obj (Sequence[ElementTree] | ElementTree): Input sequence or value.
            dtype (DTypeSpec): Optional explicit data type override.

        Returns:
            JaxArray: Constructed ``zero_jax`` array.
        """
        nested_data, shape, inferred_dt = _infer_nested_list_and_shape(obj)
        resolved_dt_name = dtype_name(dtype) if dtype is not None else inferred_dt
        target_dt = CompilerDType(resolved_dt_name)
        np_mod = sys.modules.get("numpy")
        if isinstance(np_mod, NumpyModuleProtocol):
            raw_arr = np_mod.asarray(nested_data, dtype=resolved_dt_name)
            return JaxArray(CompilerTensor(raw_arr, CompilerTensorConfig(shape, target_dt, CompilerDevice("cpu"))))
        return JaxArray(CompilerTensor(nested_data, CompilerTensorConfig(shape, target_dt, CompilerDevice("cpu"))))

    def asarray(
        self,
        obj: Sequence[ElementTree] | ElementTree,
        dtype: DTypeSpec = None,
    ) -> JaxArray:
        """Convert ``obj`` into a ``zero_jax`` array.

        Args:
            obj (Sequence[ElementTree] | ElementTree): Input sequence or value.
            dtype (DTypeSpec): Optional explicit data type override.

        Returns:
            JaxArray: Constructed ``zero_jax`` array.
        """
        return self.array(obj, dtype=dtype)

    def zeros_like(self, a: ArrayProtocol) -> JaxArray:
        """Return a zero-filled ``zero_jax`` array preserving ``a.shape`` and ``a.dtype``.

        Args:
            a (ArrayProtocol): Reference array.

        Returns:
            JaxArray: Zero-filled ``zero_jax`` array.
        """
        dt_str = dtype_name(a.dtype)
        target_dt = CompilerDType(dt_str)
        c_shape = concrete_shape(a.shape)
        np_mod = sys.modules.get("numpy")
        if isinstance(np_mod, NumpyModuleProtocol):
            return JaxArray(
                CompilerTensor(np_mod.zeros_like(a), CompilerTensorConfig(c_shape, target_dt, CompilerDevice("cpu")))
            )
        zero_scalar: int | float | bool = False if dt_str == "bool" else (0 if "int" in dt_str else 0.0)
        zeros_payload = _make_zero_nested_list(c_shape, zero_scalar)
        return JaxArray(CompilerTensor(zeros_payload, CompilerTensorConfig(c_shape, target_dt, CompilerDevice("cpu"))))

    def stack(self, arrays: Sequence[JaxArray], axis: int = 0) -> JaxArray:
        """Stack ``arrays`` along ``axis`` into a new ``JaxArray``.

        Args:
            arrays (Sequence[JaxArray]): Sequence of ``JaxArray`` instances with matching shapes.
            axis (int): Axis along which to stack.

        Returns:
            JaxArray: Stacked ``zero_jax.numpy.ndarray``.
        """
        stacked = self.array(list(arrays))
        if axis == 0 or stacked.ndim <= 1:
            return stacked
        resolved_axis = axis if axis >= 0 else stacked.ndim + axis
        axes = [*range(1, resolved_axis + 1), 0, *range(resolved_axis + 1, stacked.ndim)]
        return stacked.transpose(*axes)

    def pad(
        self,
        array: JaxArray,
        pad_width: tuple[tuple[int, int], ...],
        constant_values: int | float | bool = 0,
    ) -> JaxArray:
        """Pad ``array`` with ``constant_values`` according to ``pad_width``.

        Args:
            array (JaxArray): Input ``JaxArray`` to pad.
            pad_width (tuple[tuple[int, int], ...]): Per-axis ``(before, after)`` padding widths.
            constant_values (int | float | bool): Constant fill value.

        Returns:
            JaxArray: Padded ``zero_jax.numpy.ndarray``.
        """
        nested_data, shape, inferred_dt = _infer_nested_list_and_shape(array)
        padded_data = _pad_nested_list(nested_data, shape, pad_width, constant_values)
        return self.array(padded_data, dtype=inferred_dt)


_ZERO_JAX_NUMPY_ADAPTER: _ZeroJaxNumpyAdapter = _ZeroJaxNumpyAdapter()


@runtime_checkable
class AbslLoggingModuleProtocol(Protocol):
    """Protocol representing ``absl.logging`` when loaded in ``sys.modules``."""

    def warning(self, msg: str, *args: ScalarElement) -> None:
        """Log a warning message via absl logging.

        Args:
            msg (str): Warning message format string.
            *args (ScalarElement): Format arguments.
        """


class CheckpointStateDict(TypedDict, total=False):
    """Typed dictionary representing serialized ``DataLoaderIterator`` state.

    Attributes:
        version (int): Checkpoint schema version number.
        last_seen_indices (dict[str, int]): Per-worker last consumed record index.
        last_worker_index (int): Last active worker stream index.
        worker_count (int): Configured worker count.
        sampler (str): ``repr`` of the iterator's sampler.
        data_source (str): ``repr`` of the iterator's data source.
    """

    version: int
    last_seen_indices: dict[str, int]
    last_worker_index: int
    worker_count: int
    sampler: str
    data_source: str


ElementTree: TypeAlias = Union[
    ScalarElement,
    ArrayProtocol,
    FlaxArrayProtocol,
    JaxArray,
    ZeroArrayProtocol,
    CompilerTensor,
    ArrayConvertibleProtocol,
    SharedMemoryMetadataProtocol,
    MappableDataclassProtocol,
    DataclassProtocol,
    NamedTupleProtocol,
    FlaxVariableBase,
    Sequence["ElementTree"],
    Mapping[str, "ElementTree"],
    FrozenDict,
    FlaxState,
]

OptaxSchedule: TypeAlias = Callable[[Union[int, CompilerTensor]], Union[float, int, CompilerTensor, ArrayProtocol]]
SeedSpec: TypeAlias = Union[int, ArrayProtocol, FlaxRngs, FlaxRngStream]
WeightSpec: TypeAlias = Union[float, int, OptaxSchedule]

T = TypeVar("T", bound=ElementTree)
T_co = TypeVar("T_co", bound=ElementTree, covariant=True)
T_in = TypeVar("T_in", bound=ElementTree)
T_out = TypeVar("T_out", bound=ElementTree)


def get_numpy_module() -> NumpyModuleProtocol | None:
    """Return the loaded ``numpy`` module if in ``sys.modules``, falling back to ``zero_jax.numpy``.

    Returns:
        NumpyModuleProtocol | None: Loaded NumPy module, ``zero_jax.numpy`` adapter, or None.
    """
    mod = sys.modules.get("numpy")
    if isinstance(mod, NumpyModuleProtocol):
        return mod
    jnp_mod = sys.modules.get("zero_jax.numpy")
    if jnp_mod is None and "zero_jax.numpy" in sys.modules:
        return None
    return _ZERO_JAX_NUMPY_ADAPTER


def array_to_list_result(
    arr: ArrayProtocol,
) -> Result[GrainDomainError, list[ScalarElement] | list[NestedNumericList] | ScalarElement]:
    """Total conversion from ``ArrayProtocol`` into nested Python lists or a scalar wrapped in ``Result``.

    Args:
        arr (ArrayProtocol): Array instance to convert.

    Returns:
        Result[GrainDomainError, list[ScalarElement] | list[NestedNumericList] | ScalarElement]:
            ``Ok`` nested list/scalar representation or ``Err(UnsupportedArrayConversionFault)``.
    """
    if isinstance(arr, ToListArrayProtocol):
        return Ok(arr.tolist())
    if isinstance(arr, ZeroArrayProtocol):
        zero_list: list[ScalarElement] = list(arr.to_list())
        return Ok(zero_list)
    return Err(UnsupportedArrayConversionFault(type_name=str(type(arr))))


def array_to_list(arr: ArrayProtocol) -> list[ScalarElement] | list[NestedNumericList] | ScalarElement:
    """Convert any ``ArrayProtocol`` instance into nested Python lists or a scalar.

    Args:
        arr (ArrayProtocol): Array instance to convert.

    Returns:
        list[ScalarElement] | list[NestedNumericList] | ScalarElement: Nested list or scalar representation.
    """
    return raise_grain_boundary(array_to_list_result(arr))


def is_dataclass_instance(value: ElementTree) -> TypeGuard[DataclassProtocol]:
    """Check whether ``value`` is a dataclass instance (and not a dataclass type).

    Args:
        value (ElementTree): Candidate value to inspect.

    Returns:
        TypeGuard[DataclassProtocol]: True if ``value`` is an initialized dataclass instance.
    """
    return dataclasses.is_dataclass(value) and not isinstance(value, type)


def is_mappable_dataclass_instance(value: ElementTree) -> TypeGuard[MappableDataclassProtocol]:
    """Check whether ``value`` is a ``zero_chex`` ``MappableDataclassProtocol`` dataclass instance.

    Args:
        value (ElementTree): Candidate value to inspect.

    Returns:
        TypeGuard[MappableDataclassProtocol]: True if ``value`` is a dataclass implementing ``MappableDataclassProtocol``.
    """
    return is_dataclass_instance(value) and isinstance(value, MappableDataclassProtocol)


def is_namedtuple_instance(value: ElementTree) -> TypeGuard[NamedTupleProtocol]:
    """Check whether ``value`` is a ``NamedTuple`` instance.

    Args:
        value (ElementTree): Candidate value to inspect.

    Returns:
        TypeGuard[NamedTupleProtocol]: True if ``value`` is a tuple implementing ``NamedTupleProtocol``.
    """
    return isinstance(value, tuple) and isinstance(value, NamedTupleProtocol)


def is_ndarray_instance(value: ElementTree) -> TypeGuard[ArrayProtocol]:
    """Check whether ``value`` is a full ``ArrayProtocol`` instance.

    Args:
        value (ElementTree): Candidate value to inspect.

    Returns:
        TypeGuard[ArrayProtocol]: True if ``value`` satisfies ``ArrayProtocol``.
    """
    return isinstance(value, ArrayProtocol)


__all__ = [
    "AbslLoggingModuleProtocol",
    "ArrayConvertibleProtocol",
    "ArrayFlagsProtocol",
    "ArrayProtocol",
    "BytesExportArrayProtocol",
    "CheckpointStateDict",
    "Codec",
    "CodecError",
    "CompilerDevice",
    "CompilerDType",
    "CompilerTensor",
    "CompilerTensorConfig",
    "DEVICE_STR_CODEC",
    "DTYPE_STR_CODEC",
    "DType",
    "DTypeProtocol",
    "DTypeSpec",
    "DataclassProtocol",
    "ElementTree",
    "FlaggedArrayProtocol",
    "FlaxArrayProtocol",
    "FlaxRngStream",
    "FlaxRngs",
    "FlaxState",
    "FlaxVariable",
    "FlaxVariableBase",
    "FrozenDict",
    "JAX_COMPILER_TENSOR_ISO",
    "JaxArray",
    "JaxArrayLikeSpec",
    "MappableDataclassProtocol",
    "NamedTupleProtocol",
    "NestedNumericList",
    "NumpyModuleProtocol",
    "NumpyRandomModuleProtocol",
    "ObjectDTypeProtocol",
    "OptaxSchedule",
    "RNGGeneratorProtocol",
    "ScalarElement",
    "SeedSpec",
    "SharedMemoryMetadataProtocol",
    "SliceProtocol",
    "T",
    "TREE_DEF_EQ",
    "TREE_DEF_HASH",
    "TREE_DEF_PRETTY",
    "T_co",
    "T_in",
    "T_out",
    "TensorShape",
    "ToListArrayProtocol",
    "TreeDef",
    "UTF8_BYTES_STR_CODEC",
    "ValidatedShape",
    "WeightSpec",
    "ZeroArrayProtocol",
    "_ZERO_JAX_NUMPY_ADAPTER",
    "_infer_nested_list_and_shape",
    "_make_zero_nested_list",
    "array_to_list",
    "array_to_list_result",
    "concrete_shape",
    "dtype_name",
    "get_numpy_module",
    "is_dataclass_instance",
    "is_mappable_dataclass_instance",
    "is_namedtuple_instance",
    "is_ndarray_instance",
    "validate_concrete_shape",
]
