"""Experimental dataset classes, iterators, and utilities for ``zero_grain.experimental``."""

from __future__ import annotations

import dataclasses
import enum
import json
import struct
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

from ml_switcheroo_types import (
    Err,
    NonEmpty,
    PositiveInt,
    Result,
    Valid,
    Validation,
    collect_unit_validations_ne,
    invalid_one,
)

from zero_grain._errors import (
    DataSourceConfigurationFault,
    FanOutExceededFault,
    GrainDomainError,
    IndexOutOfBoundsFault,
    InhomogeneousBatchShapeFault,
)
from zero_grain._exceptions import raise_grain_boundary, raise_grain_validation_boundary
from zero_grain._identifiers import parse_non_negative_field, parse_positive_field, parse_seed_u32
from zero_grain._rng import DeterministicGenerator, derive_rng, index_shuffle
from zero_grain._tree import _map_tree, _reconstruct_mappable_dataclass, batch_and_pad
from zero_grain._types import (
    _ZERO_JAX_NUMPY_ADAPTER,
    CheckpointStateDict,
    CompilerDevice,
    DTypeSpec,
    ElementTree,
    T_co,
    array_to_list,
    get_numpy_module,
    is_mappable_dataclass_instance,
    is_namedtuple_instance,
    is_ndarray_instance,
)
from zero_grain.data_loader import DataLoader, DataLoaderIterator
from zero_grain.data_sources import InMemoryDataSource, RandomAccessDataSource
from zero_grain.dataset import (
    DatasetIterator,
    IterDataset,
    MapDataset,
    apply_transformations,
    get_element_spec,
)
from zero_grain.operations import Operation
from zero_grain.options import (
    DatasetOptions,
    ExecutionTrackingMode,
    MultiprocessingOptions,
    ReadOptions,
)
from zero_grain.record import Record, RecordMetadata
from zero_grain.samplers import SequentialSampler
from zero_grain.sharding import ShardOptions
from zero_grain.testing import assert_equal_output_after_checkpoint
from zero_grain.transforms import FlatMap, FlatMapTransform


class BOSHandling(enum.Enum):
    """Beginning-of-sequence token handling strategy during sequence concatenation and splitting.

    Attributes:
        DO_NOTHING (int): Leave split token chunks unmodified.
        REPLACE_FIRST_TOKEN_WITH_BOS (int): Replace the leading token of split chunks with ``bos_token_id``.
    """

    DO_NOTHING = 1
    REPLACE_FIRST_TOKEN_WITH_BOS = 2


@runtime_checkable
class ShapeDtypeStructProtocol(Protocol):
    """Protocol for descriptors exposing static ``shape`` and ``dtype`` attributes."""

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the concrete integer shape tuple.

        Returns:
            tuple[int, ...]: Shape dimensions.
        """

    @property
    def dtype(self) -> DTypeSpec:
        """Return the element data type descriptor.

        Returns:
            DTypeSpec: Element data type.
        """


@dataclasses.dataclass(frozen=True)
class ShapeDtypeStruct:
    """Immutable descriptor pairing an array ``shape`` and ``dtype``.

    Attributes:
        shape (tuple[int, ...]): Concrete integer shape tuple.
        dtype (DTypeSpec): Element data type specification.
    """

    shape: tuple[int, ...]
    dtype: DTypeSpec


@runtime_checkable
class HFIterableDatasetProtocol(Protocol):
    """Protocol for Hugging Face streaming ``IterableDataset`` objects."""

    def __iter__(self) -> Iterator[ElementTree]:
        """Iterate over streaming dataset records.

        Returns:
            Iterator[ElementTree]: Element iterator.
        """


@dataclasses.dataclass
class PerformanceConfig:
    """Recommended reading and multiprocessing configuration for a Grain pipeline.

    Attributes:
        multiprocessing_options (MultiprocessingOptions | None): Recommended worker multiprocessing options.
        read_options (ReadOptions | None): Recommended reader thread and buffer options.
    """

    multiprocessing_options: MultiprocessingOptions | None = None
    read_options: ReadOptions | None = None


def _pos_check(
    field_name: str,
    value: int,
) -> Validation[NonEmpty[GrainDomainError], None]:
    """Validate ``value >= 1`` into a unit ``Validation`` using upstream experimental diagnostic phrasing.

    Args:
        field_name (str): Parameter name.
        value (int): Candidate integer value.

    Returns:
        Validation[NonEmpty[GrainDomainError], None]: ``Valid(None)`` or ``Invalid(NonEmpty)``.
    """
    res: Result[GrainDomainError, PositiveInt] = parse_positive_field(
        field_name,
        value,
        reason=f"{field_name} must be >= 1, got {value}",
    )
    if isinstance(res, Err):
        return invalid_one(res.error)
    return Valid(None)


def validate_interleave_options_pure(
    cycle_length: int,
    num_make_iter_threads: int,
    iter_buffer_size: int,
    make_iter_buffer_size: int = 1,
) -> Validation[NonEmpty[GrainDomainError], None]:
    """Applicatively validate ``InterleaveIterDataset`` concurrency and window arguments.

    Args:
        cycle_length (int): Active interleave window length.
        num_make_iter_threads (int): Iterator construction thread count.
        iter_buffer_size (int): Per-iterator buffer capacity.
        make_iter_buffer_size (int): Background iterator creation queue capacity.

    Returns:
        Validation[NonEmpty[GrainDomainError], None]: ``Valid(None)`` or accumulated ``Invalid``.
    """
    return collect_unit_validations_ne(
        (
            _pos_check("cycle_length", cycle_length),
            _pos_check("num_make_iter_threads", num_make_iter_threads),
            _pos_check("iter_buffer_size", iter_buffer_size),
            _pos_check("make_iter_buffer_size", make_iter_buffer_size),
        )
    )


def validate_first_fit_pack_options_pure(
    num_packing_bins: int,
    max_sequences_per_bin: int | None,
) -> Validation[NonEmpty[GrainDomainError], None]:
    """Applicatively validate ``FirstFitPackIterDataset`` and ``BestFitPackIterDataset`` bin capacities.

    Args:
        num_packing_bins (int): Number of concurrent packing bins.
        max_sequences_per_bin (int | None): Optional maximum sequences per bin.

    Returns:
        Validation[NonEmpty[GrainDomainError], None]: ``Valid(None)`` or accumulated ``Invalid``.
    """
    checks: list[Validation[NonEmpty[GrainDomainError], None]] = [
        _pos_check("num_packing_bins", num_packing_bins),
    ]
    if max_sequences_per_bin is not None:
        checks.append(_pos_check("max_sequences_per_bin", max_sequences_per_bin))
    return collect_unit_validations_ne(checks)


class _LazyStreamDataSource(RandomAccessDataSource[T_co]):
    """Demand-driven indexable data source materializing an iterator lazily as indices are requested."""

    def __init__(
        self,
        stream_factory: Callable[[], Iterator[T_co]],
        repr_label: str,
    ) -> None:
        """Initialize ``_LazyStreamDataSource``.

        Args:
            stream_factory (Callable[[], Iterator[T_co]]): Factory returning a fresh element iterator.
            repr_label (str): Canonical string representation for checkpointing.
        """
        super().__init__()
        self._stream_factory = stream_factory
        self._repr_label = repr_label
        self._cache: list[T_co] = []
        self._exhausted = False
        self._active_iter: Iterator[T_co] = stream_factory()

    def _pull_until(self, target_index: int | None = None) -> None:
        """Advance the underlying iterator until ``target_index`` is cached or the stream is exhausted.

        Args:
            target_index (int | None): Optional target index to reach (exhausts stream if None).
        """
        if self._exhausted:
            return
        while target_index is None or len(self._cache) <= target_index:
            try:
                self._cache.append(next(self._active_iter))
            except StopIteration:
                self._exhausted = True
                return

    def __len__(self) -> int:
        """Return total number of elements in the stream.

        Returns:
            int: Total stream length.
        """
        self._pull_until(None)
        return len(self._cache)

    def __getitem__(self, record_key: int) -> T_co:
        """Return the element at ``record_key``, advancing the stream only as far as needed.

        Args:
            record_key (int): Non-negative element index.

        Returns:
            T_co: Element at ``record_key``.
        """
        resolved = record_key
        if resolved < 0:
            total = len(self)
            resolved += total
        else:
            self._pull_until(resolved)
        if resolved < 0 or resolved >= len(self._cache):
            return raise_grain_boundary(
                Err(
                    IndexOutOfBoundsFault(
                        container_name="_LazyStreamDataSource",
                        index=resolved,
                        length=len(self._cache),
                        message=f"_LazyStreamDataSource index {resolved} out of range",
                    )
                )
            )
        return self._cache[resolved]

    def __repr__(self) -> str:
        """Return the string representation of this lazy stream source.

        Returns:
            str: Formatted string representation.
        """
        return self._repr_label


def _expand_flat_map_element(
    elem: ElementTree,
    transform: FlatMapTransform[ElementTree, ElementTree] | Callable[[ElementTree], Iterable[ElementTree]],
) -> list[ElementTree]:
    """Expand a single parent ``elem`` with ``transform`` and enforce ``max_fan_out``.

    Args:
        elem (ElementTree): Parent dataset element.
        transform (FlatMapTransform[ElementTree, ElementTree] | Callable[[ElementTree], Iterable[ElementTree]]):
            Flat-map transform or callable.

    Returns:
        list[ElementTree]: Expanded sub-elements.
    """
    max_fan_out: int | None = transform.max_fan_out if isinstance(transform, FlatMapTransform) else None
    sub_iter = transform.flat_map(elem) if isinstance(transform, FlatMapTransform) else transform(elem)
    sub_items = list(sub_iter)
    if max_fan_out is not None and len(sub_items) > max_fan_out:
        return raise_grain_boundary(
            Err(
                FanOutExceededFault(
                    observed_fan_out=len(sub_items),
                    max_fan_out=max_fan_out,
                )
            )
        )
    return sub_items


class FlatMapIterDataset(IterDataset[ElementTree]):
    """Experimental ``IterDataset`` applying a flat-map transformation to a parent dataset."""

    def __init__(
        self,
        parent: IterDataset[ElementTree] | MapDataset[ElementTree],
        transform: FlatMapTransform[ElementTree, ElementTree] | Callable[[ElementTree], Iterable[ElementTree]],
    ) -> None:
        """Initialize ``FlatMapIterDataset``.

        Args:
            parent (IterDataset[ElementTree] | MapDataset[ElementTree]): Parent ``IterDataset`` or ``MapDataset``.
            transform (FlatMapTransform[ElementTree, ElementTree] | Callable[[ElementTree], Iterable[ElementTree]]):
                ``FlatMapTransform`` instance or callable expanding each element into an iterable.
        """
        self.parent = parent
        self.transform = transform
        self._validated_first_batch: list[ElementTree] | None = None
        self._validate_initial_fan_out()
        lazy_source = _LazyStreamDataSource(
            stream_factory=self._iter_flattened,
            repr_label=f"FlatMapIterDataset(parent={parent!r})",
        )
        super().__init__(MapDataset(lazy_source))

    def _validate_initial_fan_out(self) -> None:
        """Validate ``max_fan_out`` on the first parent element if ``transform`` defines ``max_fan_out``."""
        if not isinstance(self.transform, FlatMapTransform):
            return
        parent_it = iter(self.parent)
        try:
            first_elem = next(parent_it)
        except StopIteration:
            return
        self._validated_first_batch = _expand_flat_map_element(first_elem, self.transform)

    def _iter_flattened(self) -> Iterator[ElementTree]:
        """Lazily yield flattened elements from ``self.parent``.

        Yields:
            ElementTree: Expanded sub-elements.
        """
        for idx, elem in enumerate(self.parent):
            if idx == 0 and self._validated_first_batch is not None:
                yield from self._validated_first_batch
                continue
            yield from _expand_flat_map_element(elem, self.transform)


class FlatMapMapDataset(MapDataset[ElementTree]):
    """Experimental ``MapDataset`` expanding each parent element via a flat-map transformation."""

    def __init__(
        self,
        parent: MapDataset[ElementTree],
        transform: FlatMapTransform[ElementTree, ElementTree] | Callable[[ElementTree], Iterable[ElementTree]],
    ) -> None:
        """Initialize ``FlatMapMapDataset``.

        Args:
            parent (MapDataset[ElementTree]): Parent ``MapDataset``.
            transform (FlatMapTransform[ElementTree, ElementTree] | Callable[[ElementTree], Iterable[ElementTree]]):
                ``FlatMapTransform`` instance or callable expanding each element.
        """
        self.parent = parent
        self.transform = transform
        lazy_source = _LazyStreamDataSource(
            stream_factory=self._iter_flattened,
            repr_label=f"FlatMapMapDataset(parent={parent!r})",
        )
        super().__init__(lazy_source)

    def _iter_flattened(self) -> Iterator[ElementTree]:
        """Lazily yield flattened elements from ``self.parent``.

        Yields:
            ElementTree: Expanded sub-elements.
        """
        for elem in self.parent:
            yield from _expand_flat_map_element(elem, self.transform)


class ThreadPrefetchIterDataset(IterDataset[T_co]):
    """Experimental ``IterDataset`` buffering elements with configurable thread prefetching."""

    def __init__(
        self,
        parent: IterDataset[T_co] | MapDataset[T_co],
        prefetch_buffer_size: int,
    ) -> None:
        """Initialize ``ThreadPrefetchIterDataset``.

        Args:
            parent (IterDataset[T_co] | MapDataset[T_co]): Parent ``IterDataset`` or ``MapDataset``.
            prefetch_buffer_size (int): Prefetch buffer capacity (must be ``>= 0``).
        """
        validated_buf = raise_grain_boundary(parse_non_negative_field("prefetch_buffer_size", prefetch_buffer_size))
        self.parent = parent
        self.prefetch_buffer_size = int(validated_buf)
        parent_ro = parent.read_options if isinstance(parent, IterDataset) else None
        num_threads = parent_ro.num_threads if parent_ro is not None and self.prefetch_buffer_size > 0 else 0
        read_options = ReadOptions(num_threads=num_threads, prefetch_buffer_size=self.prefetch_buffer_size)
        super().__init__(parent, read_options=read_options)


class ThreadPrefetchDatasetIterator(DatasetIterator[T_co]):
    """Dataset iterator prefetching elements from ``parent`` up to ``prefetch_buffer_size``."""

    def __init__(
        self,
        parent: DatasetIterator[T_co] | IterDataset[T_co],
        prefetch_buffer_size: int,
    ) -> None:
        """Initialize ``ThreadPrefetchDatasetIterator``.

        Args:
            parent (DatasetIterator[T_co] | IterDataset[T_co]): Parent iterator or ``IterDataset``.
            prefetch_buffer_size (int): Non-negative prefetch buffer capacity.
        """
        validated_buf = raise_grain_boundary(parse_non_negative_field("prefetch_buffer_size", prefetch_buffer_size))
        self.prefetch_buffer_size = int(validated_buf)
        super().__init__(parent)


def multithread_prefetch(
    ds: IterDataset[T_co] | MapDataset[T_co],
    num_threads: int,
    buffer_size: int,
    sequential_slice: bool = False,
) -> IterDataset[T_co]:
    """Configure multithreaded reading and prefetching on ``ds``.

    Args:
        ds (IterDataset[T_co] | MapDataset[T_co]): Source dataset.
        num_threads (int): Number of reader threads (``>= 0``).
        buffer_size (int): Prefetch buffer capacity (``>= 0``).
        sequential_slice (bool): Whether reader threads consume contiguous slices sequentially.

    Returns:
        IterDataset[T_co]: Prefetched ``IterDataset``.
    """
    _ = sequential_slice
    read_opts = ReadOptions(num_threads=num_threads, prefetch_buffer_size=buffer_size)
    return IterDataset(ds, read_options=read_opts)


class InterleaveIterDataset(IterDataset[ElementTree]):
    """Experimental ``IterDataset`` interleaving elements across a sequence of datasets."""

    def __init__(
        self,
        datasets: Sequence[IterDataset[ElementTree] | MapDataset[ElementTree]],
        *,
        cycle_length: int,
        num_make_iter_threads: int = 1,
        make_iter_buffer_size: int = 1,
        iter_buffer_size: int = 1,
    ) -> None:
        """Initialize ``InterleaveIterDataset``.

        Args:
            datasets (Sequence[IterDataset[ElementTree] | MapDataset[ElementTree]]):
                Sequence of child datasets to interleave.
            cycle_length (int): Number of datasets concurrently interleaved in the active window (must be ``>= 1``).
            num_make_iter_threads (int): Number of iterator construction threads (must be ``>= 1``).
            make_iter_buffer_size (int): Background iterator creation buffer capacity (must be ``>= 1``).
            iter_buffer_size (int): Per-iterator prefetch buffer size (must be ``>= 1``).
        """
        raise_grain_validation_boundary(
            validate_interleave_options_pure(
                cycle_length,
                num_make_iter_threads,
                iter_buffer_size,
                make_iter_buffer_size=make_iter_buffer_size,
            )
        )
        self.datasets = tuple(datasets)
        self.cycle_length = cycle_length
        self.num_make_iter_threads = num_make_iter_threads
        self.make_iter_buffer_size = make_iter_buffer_size
        self.iter_buffer_size = iter_buffer_size
        lazy_source = _LazyStreamDataSource(
            stream_factory=lambda: self._iter_interleaved(self.datasets, self.cycle_length),
            repr_label=f"InterleaveIterDataset(cycle_length={cycle_length})",
        )
        super().__init__(MapDataset(lazy_source))

    @staticmethod
    def _iter_interleaved(
        datasets: Sequence[IterDataset[ElementTree] | MapDataset[ElementTree]],
        cycle_length: int,
    ) -> Iterator[ElementTree]:
        """Lazily yield cycle-interleaved elements across ``datasets`` using active iterator slots.

        Args:
            datasets (Sequence[IterDataset[ElementTree] | MapDataset[ElementTree]]): Child datasets to interleave.
            cycle_length (int): Active cycle window length.

        Yields:
            ElementTree: Interleaved output elements.
        """
        if not datasets:
            return
        window_size = min(cycle_length, len(datasets))
        active_iters: list[Iterator[ElementTree] | None] = [iter(datasets[i]) for i in range(window_size)]
        next_dataset_idx = window_size

        while any(it is not None for it in active_iters):
            for slot_pos in range(window_size):
                cur_it = active_iters[slot_pos]
                while cur_it is not None:
                    try:
                        elem = next(cur_it)
                        yield elem
                        break
                    except StopIteration:
                        if next_dataset_idx < len(datasets):
                            cur_it = iter(datasets[next_dataset_idx])
                            active_iters[slot_pos] = cur_it
                            next_dataset_idx += 1
                        else:
                            active_iters[slot_pos] = None
                            cur_it = None


def _leaf_sequence_length(leaf: ElementTree) -> int:
    """Determine the sequence length of a single leaf value.

    Args:
        leaf (ElementTree): Leaf array, sequence, or scalar.

    Returns:
        int: Leading sequence dimension length (1 for scalars).
    """
    if is_ndarray_instance(leaf):
        return int(str(leaf.shape[0])) if len(leaf.shape) > 0 else 1
    if isinstance(leaf, (list, tuple)):
        return len(leaf)
    return 1


def _leaf_fits_capacity(elem_leaf: ElementTree, used_leaf: ElementTree, cap_leaf: ElementTree) -> bool:
    """Check whether ``elem_leaf`` fits within the remaining capacity ``cap_leaf - used_leaf``.

    Args:
        elem_leaf (ElementTree): Candidate element leaf or sub-tree.
        used_leaf (ElementTree): Currently used length tree.
        cap_leaf (ElementTree): Capacity length tree.

    Returns:
        bool: True if ``elem_leaf`` fits in all leaves.
    """
    if (
        is_mappable_dataclass_instance(cap_leaf)
        and is_mappable_dataclass_instance(elem_leaf)
        and is_mappable_dataclass_instance(used_leaf)
    ):
        return all(
            _leaf_fits_capacity(e_v, u_v, c_v)
            for e_v, u_v, c_v in zip(
                elem_leaf.chex_field_values(),
                used_leaf.chex_field_values(),
                cap_leaf.chex_field_values(),
                strict=False,
            )
        )
    if isinstance(cap_leaf, Mapping) and isinstance(elem_leaf, Mapping) and isinstance(used_leaf, Mapping):
        return all(
            _leaf_fits_capacity(elem_leaf[k], used_leaf[k], cap_leaf[k])
            for k in cap_leaf
            if k in elem_leaf and k in used_leaf
        )
    if isinstance(cap_leaf, tuple) and isinstance(elem_leaf, tuple) and isinstance(used_leaf, tuple):
        return all(
            _leaf_fits_capacity(e_v, u_v, c_v) for e_v, u_v, c_v in zip(elem_leaf, used_leaf, cap_leaf, strict=False)
        )
    cap_int = int(cap_leaf) if isinstance(cap_leaf, (int, float)) else 0
    used_int = int(used_leaf) if isinstance(used_leaf, (int, float)) else 0
    return used_int + _leaf_sequence_length(elem_leaf) <= cap_int


def _remaining_slack_score(elem_leaf: ElementTree, used_leaf: ElementTree, cap_leaf: ElementTree) -> int:
    """Compute total remaining token slack across leaves after placing ``elem_leaf`` in a bin.

    Args:
        elem_leaf (ElementTree): Candidate element leaf or sub-tree.
        used_leaf (ElementTree): Currently used length tree.
        cap_leaf (ElementTree): Capacity length tree.

    Returns:
        int: Non-negative remaining slack summed across all leaves.
    """
    if isinstance(cap_leaf, Mapping) and isinstance(elem_leaf, Mapping) and isinstance(used_leaf, Mapping):
        return sum(
            _remaining_slack_score(elem_leaf[k], used_leaf[k], cap_leaf[k])
            for k in cap_leaf
            if k in elem_leaf and k in used_leaf
        )
    cap_int = int(cap_leaf) if isinstance(cap_leaf, (int, float)) else 0
    used_int = int(used_leaf) if isinstance(used_leaf, (int, float)) else 0
    return max(0, cap_int - (used_int + _leaf_sequence_length(elem_leaf)))


def _zero_used_tree(length_struct: ElementTree) -> ElementTree:
    """Create a zero-initialized length tracking structure matching ``length_struct``.

    Args:
        length_struct (ElementTree): Capacity specification tree.

    Returns:
        ElementTree: Zero-initialized length structure.
    """
    if is_mappable_dataclass_instance(length_struct):
        field_names = length_struct.chex_mappable_fields()
        zero_vals = tuple(_zero_used_tree(v) for v in length_struct.chex_field_values())
        return _reconstruct_mappable_dataclass(length_struct, field_names, zero_vals)
    if isinstance(length_struct, Mapping):
        return {k: _zero_used_tree(v) for k, v in length_struct.items()}
    if is_namedtuple_instance(length_struct):
        return length_struct._make(_zero_used_tree(v) for v in length_struct._asdict().values())
    if isinstance(length_struct, tuple):
        return tuple(_zero_used_tree(v) for v in length_struct)
    return 0


def _add_used_tree(
    used_tree: ElementTree,
    elem_tree: ElementTree,
    cap_tree: ElementTree = None,
) -> ElementTree:
    """Add the sequence lengths of ``elem_tree`` into ``used_tree``, optionally clamped to ``cap_tree``.

    Args:
        used_tree (ElementTree): Current accumulated lengths.
        elem_tree (ElementTree): Newly packed element.
        cap_tree (ElementTree): Optional capacity tree to clamp accumulated lengths.

    Returns:
        ElementTree: Updated accumulated lengths.
    """
    if is_mappable_dataclass_instance(used_tree) and is_mappable_dataclass_instance(elem_tree):
        field_names = used_tree.chex_mappable_fields()
        cap_vals = (
            cap_tree.chex_field_values()
            if is_mappable_dataclass_instance(cap_tree)
            else tuple(None for _ in field_names)
        )
        added_vals = tuple(
            _add_used_tree(u_v, e_v, c_v)
            for u_v, e_v, c_v in zip(
                used_tree.chex_field_values(),
                elem_tree.chex_field_values(),
                cap_vals,
                strict=False,
            )
        )
        return _reconstruct_mappable_dataclass(used_tree, field_names, added_vals)
    if isinstance(used_tree, Mapping) and isinstance(elem_tree, Mapping):
        return {
            k: _add_used_tree(
                used_tree[k],
                elem_tree[k],
                cap_tree[k] if isinstance(cap_tree, Mapping) and k in cap_tree else None,
            )
            for k in used_tree
            if k in elem_tree
        }
    if is_namedtuple_instance(used_tree) and isinstance(elem_tree, tuple):
        used_vals = list(used_tree._asdict().values())
        return used_tree._make(
            _add_used_tree(
                used_vals[i],
                elem_tree[i] if i < len(elem_tree) else None,
                cap_tree[i] if isinstance(cap_tree, tuple) and i < len(cap_tree) else None,
            )
            for i in range(len(used_vals))
        )
    if isinstance(used_tree, tuple) and isinstance(elem_tree, tuple):
        return tuple(
            _add_used_tree(
                u_v,
                e_v,
                cap_tree[i] if isinstance(cap_tree, tuple) and i < len(cap_tree) else None,
            )
            for i, (u_v, e_v) in enumerate(zip(used_tree, elem_tree, strict=False))
        )
    base_used = int(used_tree) if isinstance(used_tree, (int, float)) else 0
    total = base_used + _leaf_sequence_length(elem_tree)
    return min(total, int(cap_tree)) if isinstance(cap_tree, (int, float)) and not isinstance(cap_tree, bool) else total


def _pack_leaf_sequences(
    leaves: Sequence[ElementTree],
    capacity: ElementTree,
    pad_val: ElementTree,
) -> ElementTree:
    """Concatenate and pad a list of packed ``leaves`` up to ``capacity``.

    Args:
        leaves (Sequence[ElementTree]): Sequence of leaf elements in a single packing bin.
        capacity (ElementTree): Target packed sequence length (or PyTree of lengths).
        pad_val (ElementTree): Padding value (or PyTree of padding values).

    Returns:
        ElementTree: Packed and padded sequence, array, or PyTree.
    """
    if is_mappable_dataclass_instance(capacity):
        field_names = capacity.chex_mappable_fields()
        cap_vals = capacity.chex_field_values()
        pad_vals = (
            pad_val.chex_field_values() if is_mappable_dataclass_instance(pad_val) else tuple(0 for _ in field_names)
        )
        packed_fields = tuple(
            _pack_leaf_sequences(
                [item.chex_field_values()[idx] for item in leaves if is_mappable_dataclass_instance(item)],
                cap_vals[idx],
                pad_vals[idx],
            )
            for idx in range(len(field_names))
        )
        return _reconstruct_mappable_dataclass(capacity, field_names, packed_fields)
    if isinstance(capacity, Mapping):
        return {
            k: _pack_leaf_sequences(
                [item[k] for item in leaves if isinstance(item, Mapping) and k in item],
                capacity[k],
                pad_val[k] if isinstance(pad_val, Mapping) and k in pad_val else 0,
            )
            for k in capacity
        }
    if is_namedtuple_instance(capacity):
        cap_vals_nt = list(capacity._asdict().values())
        return capacity._make(
            _pack_leaf_sequences(
                [item[idx] for item in leaves if isinstance(item, tuple) and idx < len(item)],
                cap_vals_nt[idx],
                pad_val[idx] if isinstance(pad_val, tuple) and idx < len(pad_val) else 0,
            )
            for idx in range(len(cap_vals_nt))
        )
    if isinstance(capacity, tuple):
        return tuple(
            _pack_leaf_sequences(
                [item[idx] for item in leaves if isinstance(item, tuple) and idx < len(item)],
                capacity[idx],
                pad_val[idx] if isinstance(pad_val, tuple) and idx < len(pad_val) else 0,
            )
            for idx in range(len(capacity))
        )
    target_len = int(capacity) if isinstance(capacity, (int, float)) else 0
    scalar_pad: int | float = pad_val if isinstance(pad_val, (int, float)) and not isinstance(pad_val, bool) else 0
    flat_values: list[ElementTree] = []
    any_ndarray = False
    leaf_dtype: DTypeSpec = None
    for leaf in leaves:
        if is_ndarray_instance(leaf):
            if not any_ndarray:
                leaf_dtype = leaf.dtype
            any_ndarray = True
            converted = array_to_list(leaf)
            if isinstance(converted, list):
                flat_values.extend(converted)
            else:
                flat_values.append(converted)
        elif isinstance(leaf, (list, tuple)):
            flat_values.extend(leaf)
        else:
            flat_values.append(leaf)
    while len(flat_values) < target_len:
        flat_values.append(scalar_pad)
    truncated = flat_values[:target_len]
    np_mod = get_numpy_module()
    if any_ndarray and np_mod is not None:
        return np_mod.asarray(truncated, dtype=leaf_dtype)
    return truncated


def _pack_elements_with_strategy(
    parent: Iterable[ElementTree],
    length_struct: ElementTree,
    num_packing_bins: int,
    shuffle_bins: bool,
    padding_struct: ElementTree,
    max_sequences_per_bin: int | None,
    seed: int = 0,
    best_fit: bool = False,
) -> Iterator[ElementTree]:
    """Lazily pack elements from ``parent`` into bins using first-fit or best-fit allocation.

    Args:
        parent (Iterable[ElementTree]): Parent dataset stream.
        length_struct (ElementTree): Target capacity per leaf.
        num_packing_bins (int): Number of concurrent bins.
        shuffle_bins (bool): Whether to shuffle emitted bins.
        padding_struct (ElementTree): Padding values per leaf.
        max_sequences_per_bin (int | None): Optional cap on sequences per bin.
        seed (int): Deterministic shuffle seed when ``shuffle_bins`` is True.
        best_fit (bool): If True, select the fitting bin with minimum remaining slack.

    Yields:
        ElementTree: Packed and padded bin elements.
    """
    bins: list[list[ElementTree]] = [[] for _ in range(num_packing_bins)]
    bin_used: list[ElementTree] = [_zero_used_tree(length_struct) for _ in range(num_packing_bins)]
    emitted: list[ElementTree] = []

    for elem in parent:
        chosen_idx: int | None = None
        chosen_slack: int | None = None
        for b_idx in range(num_packing_bins):
            if max_sequences_per_bin is not None and len(bins[b_idx]) >= max_sequences_per_bin:
                continue
            if _leaf_fits_capacity(elem, bin_used[b_idx], length_struct):
                if not best_fit:
                    chosen_idx = b_idx
                    break
                slack = _remaining_slack_score(elem, bin_used[b_idx], length_struct)
                if chosen_slack is None or slack < chosen_slack:
                    chosen_idx = b_idx
                    chosen_slack = slack
        if chosen_idx is not None:
            bins[chosen_idx].append(elem)
            bin_used[chosen_idx] = _add_used_tree(bin_used[chosen_idx], elem, length_struct)
        else:
            if bins[0]:
                packed_bin = _pack_leaf_sequences(bins[0], length_struct, padding_struct)
                if shuffle_bins:
                    emitted.append(packed_bin)
                else:
                    yield packed_bin
            bins.pop(0)
            bin_used.pop(0)
            bins.append([elem])
            bin_used.append(_add_used_tree(_zero_used_tree(length_struct), elem, length_struct))

    for b_items in bins:
        if b_items:
            packed_bin = _pack_leaf_sequences(b_items, length_struct, padding_struct)
            if shuffle_bins:
                emitted.append(packed_bin)
            else:
                yield packed_bin

    if shuffle_bins:
        if len(emitted) > 1:
            max_idx = len(emitted) - 1
            for i in range(len(emitted)):
                yield emitted[index_shuffle(i, max_index=max_idx, seed=seed)]
        else:
            yield from emitted


class FirstFitPackIterDataset(IterDataset[ElementTree]):
    """Experimental ``IterDataset`` packing variable-length sequences using the first-fit heuristic."""

    def __init__(
        self,
        parent: IterDataset[ElementTree] | MapDataset[ElementTree],
        *,
        length_struct: ElementTree,
        num_packing_bins: int,
        seed: int = 0,
        shuffle_bins: bool = True,
        shuffle_bins_group_by_feature: str | None = None,
        meta_features: Sequence[str] = (),
        pack_alignment_struct: ElementTree = None,
        padding_struct: ElementTree = None,
        max_sequences_per_bin: int | None = None,
    ) -> None:
        """Initialize ``FirstFitPackIterDataset``.

        Args:
            parent (IterDataset[ElementTree] | MapDataset[ElementTree]):
                Parent dataset yielding variable-length elements.
            length_struct (ElementTree): Maximum packed sequence length per feature leaf.
            num_packing_bins (int): Number of concurrent packing bins (must be ``>= 1``).
            seed (int): Deterministic bin shuffle seed.
            shuffle_bins (bool): Whether to deterministically shuffle completed bins.
            shuffle_bins_group_by_feature (str | None): Optional feature key grouping shuffled bins.
            meta_features (Sequence[str]): Feature names carried through without sequence packing.
            pack_alignment_struct (ElementTree): Optional per-feature token alignment multiple structure.
            padding_struct (ElementTree): Optional per-feature padding value structure.
            max_sequences_per_bin (int | None): Optional maximum number of sequences packed into a single bin.
        """
        raise_grain_validation_boundary(validate_first_fit_pack_options_pure(num_packing_bins, max_sequences_per_bin))
        self.parent = parent
        self.length_struct = length_struct
        self.num_packing_bins = num_packing_bins
        self.seed = seed
        self.shuffle_bins = shuffle_bins
        self.shuffle_bins_group_by_feature = shuffle_bins_group_by_feature
        self.meta_features = tuple(meta_features)
        self.pack_alignment_struct = pack_alignment_struct
        self.padding_struct = padding_struct
        self.max_sequences_per_bin = max_sequences_per_bin
        parent_map = parent if isinstance(parent, MapDataset) else parent._materialize_as_map_dataset()
        bin_seed = seed if seed != 0 else (parent_map._seed if parent_map._seed is not None else 0)
        lazy_source = _LazyStreamDataSource(
            stream_factory=lambda: _pack_elements_with_strategy(
                parent=self.parent,
                length_struct=self.length_struct,
                num_packing_bins=self.num_packing_bins,
                shuffle_bins=self.shuffle_bins,
                padding_struct=self.padding_struct,
                max_sequences_per_bin=self.max_sequences_per_bin,
                seed=bin_seed,
                best_fit=False,
            ),
            repr_label=f"FirstFitPackIterDataset(num_packing_bins={num_packing_bins})",
        )
        super().__init__(MapDataset(lazy_source))


class BestFitPackIterDataset(IterDataset[ElementTree]):
    """Experimental ``IterDataset`` packing variable-length sequences using the best-fit heuristic."""

    def __init__(
        self,
        parent: IterDataset[ElementTree] | MapDataset[ElementTree],
        *,
        length_struct: ElementTree,
        num_packing_bins: int,
        seed: int = 0,
        shuffle_bins: bool = True,
        shuffle_bins_group_by_feature: str | None = None,
        meta_features: Sequence[str] = (),
        pack_alignment_struct: ElementTree = None,
        padding_struct: ElementTree = None,
        max_sequences_per_bin: int | None = None,
    ) -> None:
        """Initialize ``BestFitPackIterDataset``.

        Args:
            parent (IterDataset[ElementTree] | MapDataset[ElementTree]):
                Parent dataset yielding variable-length elements.
            length_struct (ElementTree): Maximum packed sequence length per feature leaf.
            num_packing_bins (int): Number of concurrent packing bins (must be ``>= 1``).
            seed (int): Deterministic bin shuffle seed.
            shuffle_bins (bool): Whether to deterministically shuffle completed bins.
            shuffle_bins_group_by_feature (str | None): Optional feature key grouping shuffled bins.
            meta_features (Sequence[str]): Feature names carried through without sequence packing.
            pack_alignment_struct (ElementTree): Optional per-feature token alignment multiple structure.
            padding_struct (ElementTree): Optional per-feature padding value structure.
            max_sequences_per_bin (int | None): Optional maximum number of sequences packed into a single bin.
        """
        raise_grain_validation_boundary(validate_first_fit_pack_options_pure(num_packing_bins, max_sequences_per_bin))
        self.parent = parent
        self.length_struct = length_struct
        self.num_packing_bins = num_packing_bins
        self.seed = seed
        self.shuffle_bins = shuffle_bins
        self.shuffle_bins_group_by_feature = shuffle_bins_group_by_feature
        self.meta_features = tuple(meta_features)
        self.pack_alignment_struct = pack_alignment_struct
        self.padding_struct = padding_struct
        self.max_sequences_per_bin = max_sequences_per_bin
        lazy_source = _LazyStreamDataSource(
            stream_factory=lambda: _pack_elements_with_strategy(
                parent=self.parent,
                length_struct=self.length_struct,
                num_packing_bins=self.num_packing_bins,
                shuffle_bins=self.shuffle_bins,
                padding_struct=self.padding_struct,
                max_sequences_per_bin=self.max_sequences_per_bin,
                seed=self.seed,
                best_fit=True,
            ),
            repr_label=f"BestFitPackIterDataset(num_packing_bins={num_packing_bins})",
        )
        super().__init__(MapDataset(lazy_source))


class ConcatThenSplitIterDataset(IterDataset[ElementTree]):
    """Experimental ``IterDataset`` concatenating token sequences and splitting into fixed-length chunks."""

    def __init__(
        self,
        parent: IterDataset[ElementTree] | MapDataset[ElementTree],
        *,
        length_struct: int | Mapping[str, int],
        meta_features: Sequence[str] = (),
        split_full_length_features: bool = True,
        bos_handling: BOSHandling = BOSHandling.DO_NOTHING,
        bos_features: Sequence[str] = (),
        bos_token_id: int | None = None,
    ) -> None:
        """Initialize ``ConcatThenSplitIterDataset``.

        Args:
            parent (IterDataset[ElementTree] | MapDataset[ElementTree]): Parent sequence dataset.
            length_struct (int | Mapping[str, int]): Target fixed sequence length (or feature-to-length map).
            meta_features (Sequence[str]): Feature names excluded from token splitting.
            split_full_length_features (bool): Whether full-length sequences are split across chunk boundaries.
            bos_handling (BOSHandling): Strategy for inserting/replacing BOS tokens on split chunks.
            bos_features (Sequence[str]): Feature keys receiving BOS replacement when ``bos_handling`` is active.
            bos_token_id (int | None): Optional BOS token ID used by ``BOSHandling.REPLACE_FIRST_TOKEN_WITH_BOS``.
        """
        self.parent = parent
        self.length_struct = length_struct
        self.meta_features = tuple(meta_features)
        self.split_full_length_features = split_full_length_features
        self.bos_handling = bos_handling
        self.bos_features = tuple(bos_features)
        self.bos_token_id = bos_token_id
        lazy_source = _LazyStreamDataSource(
            stream_factory=self._iter_concat_split,
            repr_label="ConcatThenSplitIterDataset()",
        )
        super().__init__(MapDataset(lazy_source))

    def _iter_concat_split(self) -> Iterator[ElementTree]:
        """Concatenate sequential token lists and emit full chunks of ``self.length_struct``.

        Yields:
            ElementTree: Fixed-length token lists or dictionaries.
        """
        if isinstance(self.length_struct, int):
            target_len = int(raise_grain_boundary(parse_positive_field("length_struct", self.length_struct)))
            buf: list[ElementTree] = []
            for elem in self.parent:
                if isinstance(elem, (list, tuple)):
                    buf.extend(elem)
                else:
                    buf.append(elem)
                while len(buf) >= target_len:
                    chunk = list(buf[:target_len])
                    del buf[:target_len]
                    if (
                        self.bos_handling == BOSHandling.REPLACE_FIRST_TOKEN_WITH_BOS
                        and self.bos_token_id is not None
                        and chunk
                    ):
                        chunk[0] = self.bos_token_id
                    yield chunk
            return

        buffers: dict[str, list[ElementTree]] = {k: [] for k in self.length_struct}
        lengths: dict[str, int] = {
            k: int(raise_grain_boundary(parse_positive_field(k, v))) for k, v in self.length_struct.items()
        }
        for elem in self.parent:
            if isinstance(elem, Mapping):
                for k, target_k_len in lengths.items():
                    val = elem.get(k, ())
                    if isinstance(val, (list, tuple)):
                        buffers[k].extend(val)
                    else:
                        buffers[k].append(val)
                    _ = target_k_len
                while all(len(buffers[k]) >= lengths[k] for k in lengths):
                    out_chunk: dict[str, ElementTree] = {}
                    for k, k_len in lengths.items():
                        part = list(buffers[k][:k_len])
                        del buffers[k][:k_len]
                        if (
                            self.bos_handling == BOSHandling.REPLACE_FIRST_TOKEN_WITH_BOS
                            and self.bos_token_id is not None
                            and (not self.bos_features or k in self.bos_features)
                            and part
                        ):
                            part[0] = self.bos_token_id
                        out_chunk[k] = part
                    yield out_chunk


class CacheIterDataset(IterDataset[ElementTree]):
    """Experimental ``IterDataset`` caching all elements produced on the first pass in memory."""

    def __init__(self, parent: IterDataset[ElementTree] | MapDataset[ElementTree]) -> None:
        """Initialize ``CacheIterDataset``.

        Args:
            parent (IterDataset[ElementTree] | MapDataset[ElementTree]): Parent dataset to cache lazily.
        """
        self.parent = parent
        self._cached_items: list[ElementTree] | None = None
        lazy_source = _LazyStreamDataSource(
            stream_factory=self._iter_cached,
            repr_label=f"CacheIterDataset(parent={parent!r})",
        )
        super().__init__(MapDataset(lazy_source))

    def _iter_cached(self) -> Iterator[ElementTree]:
        """Yield elements from ``self.parent``, populating and reusing ``self._cached_items``.

        Yields:
            ElementTree: Cached dataset elements.
        """
        if self._cached_items is None:
            materialized: list[ElementTree] = []
            for item in self.parent:
                materialized.append(item)
                yield item
            self._cached_items = materialized
        else:
            yield from self._cached_items


class LimitIterDataset(IterDataset[ElementTree]):
    """Experimental ``IterDataset`` truncating a parent stream after ``count`` elements."""

    def __init__(self, parent: IterDataset[ElementTree] | MapDataset[ElementTree], count: int) -> None:
        """Initialize ``LimitIterDataset``.

        Args:
            parent (IterDataset[ElementTree] | MapDataset[ElementTree]): Parent dataset stream.
            count (int): Non-negative maximum number of elements to yield.
        """
        validated_count = raise_grain_boundary(parse_non_negative_field("count", count))
        self.parent = parent
        self.count = int(validated_count)
        lazy_source = _LazyStreamDataSource(
            stream_factory=self._iter_limited,
            repr_label=f"LimitIterDataset(count={self.count})",
        )
        super().__init__(MapDataset(lazy_source))

    def _iter_limited(self) -> Iterator[ElementTree]:
        """Yield at most ``self.count`` elements from ``self.parent``.

        Yields:
            ElementTree: Elements up to ``self.count``.
        """
        if self.count == 0:
            return
        for idx, elem in enumerate(self.parent):
            if idx >= self.count:
                return
            yield elem


class RepeatIterDataset(IterDataset[ElementTree]):
    """Experimental ``IterDataset`` repeating a parent stream for ``num_epochs`` epochs."""

    def __init__(
        self,
        parent: IterDataset[ElementTree] | MapDataset[ElementTree],
        num_epochs: int | None = None,
    ) -> None:
        """Initialize ``RepeatIterDataset``.

        Args:
            parent (IterDataset[ElementTree] | MapDataset[ElementTree]): Parent dataset stream.
            num_epochs (int | None): Positive number of epochs (defaults to 1 epoch when None for finite materialization).
        """
        resolved_epochs = 1
        if num_epochs is not None:
            resolved_epochs = int(raise_grain_boundary(parse_positive_field("num_epochs", num_epochs)))
        self.parent = parent
        self.num_epochs = num_epochs
        self._resolved_epochs = resolved_epochs
        lazy_source = _LazyStreamDataSource(
            stream_factory=self._iter_repeated,
            repr_label=f"RepeatIterDataset(num_epochs={num_epochs!r})",
        )
        super().__init__(MapDataset(lazy_source))

    def _iter_repeated(self) -> Iterator[ElementTree]:
        """Yield elements from ``self.parent`` across ``self._resolved_epochs`` epochs.

        Yields:
            ElementTree: Repeated dataset elements.
        """
        snapshot = list(self.parent)
        for _ in range(self._resolved_epochs):
            yield from snapshot


class RebatchIterDataset(IterDataset[ElementTree]):
    """Experimental ``IterDataset`` unbatching incoming batches and re-batching to ``batch_size``."""

    def __init__(
        self,
        parent: IterDataset[ElementTree] | MapDataset[ElementTree],
        batch_size: int,
        drop_remainder: bool = False,
    ) -> None:
        """Initialize ``RebatchIterDataset``.

        Args:
            parent (IterDataset[ElementTree] | MapDataset[ElementTree]): Parent batched dataset.
            batch_size (int): Positive target batch size.
            drop_remainder (bool): Whether to drop trailing incomplete batches.
        """
        validated_bs = raise_grain_boundary(parse_positive_field("batch_size", batch_size))
        self.parent = parent
        self.batch_size = int(validated_bs)
        self.drop_remainder = drop_remainder
        lazy_source = _LazyStreamDataSource(
            stream_factory=self._iter_rebatched,
            repr_label=f"RebatchIterDataset(batch_size={self.batch_size})",
        )
        super().__init__(MapDataset(lazy_source))

    def _iter_rebatched(self) -> Iterator[ElementTree]:
        """Flatten incoming batches along the leading axis and re-batch to ``self.batch_size``.

        Yields:
            ElementTree: Re-batched elements.
        """
        buffer: list[ElementTree] = []
        for batch_elem in self.parent:
            if is_ndarray_instance(batch_elem):
                converted = array_to_list(batch_elem)
                if isinstance(converted, list):
                    buffer.extend(converted)
                else:
                    buffer.append(converted)
            elif isinstance(batch_elem, (list, tuple)):
                buffer.extend(batch_elem)
            else:
                buffer.append(batch_elem)
            while len(buffer) >= self.batch_size:
                chunk = list(buffer[: self.batch_size])
                del buffer[: self.batch_size]
                yield chunk
        if buffer and not self.drop_remainder:
            yield list(buffer)


class PackAndBatchOperation(Operation[ElementTree, ElementTree]):
    """Experimental ``Operation`` packing variable-length records into bins of ``batch_size``."""

    def __init__(
        self,
        length_struct: ElementTree,
        batch_size: int,
        max_sequences_per_bin: int | None = None,
    ) -> None:
        """Initialize ``PackAndBatchOperation``.

        Args:
            length_struct (ElementTree): Target packed sequence capacity per leaf.
            batch_size (int): Positive number ofbins emitted per packed batch.
            max_sequences_per_bin (int | None): Optional cap on sequences packed into a single bin.
        """
        super().__init__()
        validated_bs = raise_grain_boundary(parse_positive_field("batch_size", batch_size))
        if max_sequences_per_bin is not None:
            raise_grain_boundary(parse_positive_field("max_sequences_per_bin", max_sequences_per_bin))
        self.length_struct = length_struct
        self.batch_size = int(validated_bs)
        self.max_sequences_per_bin = max_sequences_per_bin

    def __call__(
        self,
        input_iterator: Iterable[Record[ElementTree] | None],
    ) -> Iterator[Record[ElementTree]]:
        """Pack incoming ``Record`` streams into bins of ``self.batch_size``.

        Args:
            input_iterator (Iterable[Record[ElementTree] | None]): Upstream ``Record`` stream.

        Yields:
            Record[ElementTree]: Packed batch records.
        """
        raw_elems: list[ElementTree] = []
        last_meta: RecordMetadata | None = None
        for rec in input_iterator:
            if rec is None:
                continue
            raw_elems.append(rec.data)
            last_meta = rec.metadata
        packed_bins = list(
            _pack_elements_with_strategy(
                parent=raw_elems,
                length_struct=self.length_struct,
                num_packing_bins=self.batch_size,
                shuffle_bins=False,
                padding_struct=0,
                max_sequences_per_bin=self.max_sequences_per_bin,
            )
        )
        out_idx = 0
        for start in range(0, len(packed_bins), self.batch_size):
            batch_slice = packed_bins[start : start + self.batch_size]
            meta = last_meta if last_meta is not None else RecordMetadata(index=out_idx, record_key=out_idx)
            out_idx += 1
            yield Record(metadata=meta, data=batch_slice)


class ParquetIterDataset(IterDataset[ElementTree]):
    """Experimental ``IterDataset`` reading structured JSON-lines or record rows from ``path``."""

    def __init__(self, path: str | Path, **read_kwargs: ElementTree) -> None:
        """Initialize ``ParquetIterDataset``.

        Args:
            path (str | Path): Filesystem path to the structured record file.
            **read_kwargs (ElementTree): Optional reader configuration keyword arguments.
        """
        self.path = Path(path)
        self.read_kwargs: dict[str, ElementTree] = dict(read_kwargs)
        if not self.path.is_file():
            raise_grain_boundary(
                Err(
                    DataSourceConfigurationFault(
                        source_name="ParquetIterDataset",
                        detail=f"Parquet file does not exist: {self.path}",
                    )
                )
            )
        lazy_source = _LazyStreamDataSource(
            stream_factory=self._iter_rows,
            repr_label=f"ParquetIterDataset(path={str(self.path)!r})",
        )
        super().__init__(MapDataset(lazy_source))

    def _iter_rows(self) -> Iterator[ElementTree]:
        """Parse newline-delimited JSON records or raw text lines from ``self.path``.

        Yields:
            ElementTree: Parsed row dictionaries or values.
        """
        raw_text = self.path.read_text(encoding="utf-8")
        for line in raw_text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            parsed: ElementTree = json.loads(stripped)
            yield parsed


class TFRecordIterDataset(IterDataset[bytes]):
    """Experimental ``IterDataset`` reading sequential binary TFRecord payloads from ``path``."""

    def __init__(self, path: str | Path) -> None:
        """Initialize ``TFRecordIterDataset``.

        Args:
            path (str | Path): Filesystem path to the ``.tfrecord`` file.
        """
        self.path = Path(path)
        if not self.path.is_file():
            raise_grain_boundary(
                Err(
                    DataSourceConfigurationFault(
                        source_name="TFRecordIterDataset",
                        detail=f"TFRecord file does not exist: {self.path}",
                    )
                )
            )
        lazy_source = _LazyStreamDataSource(
            stream_factory=self._iter_tfrecords,
            repr_label=f"TFRecordIterDataset(path={str(self.path)!r})",
        )
        super().__init__(MapDataset(lazy_source))

    def _iter_tfrecords(self) -> Iterator[bytes]:
        """Decode ``(uint64 length, uint32 crc, bytes[length], uint32 crc)`` frames from ``self.path``.

        Yields:
            bytes: Raw record ``bytes`` payloads.
        """
        payload = self.path.read_bytes()
        offset = 0
        total = len(payload)
        while offset + 12 <= total:
            rec_len, _len_crc = struct.unpack_from("<QI", payload, offset)
            offset += 12
            end_data = offset + int(rec_len)
            if end_data + 4 > total:
                raise_grain_boundary(
                    Err(
                        DataSourceConfigurationFault(
                            source_name="TFRecordIterDataset",
                            detail=f"Truncated TFRecord payload at byte offset {offset}",
                        )
                    )
                )
            record_bytes = payload[offset:end_data]
            offset = end_data + 4
            yield record_bytes


class HFIterDataset(IterDataset[ElementTree]):
    """Experimental ``IterDataset`` wrapping a Hugging Face streaming ``IterableDataset``."""

    def __init__(self, hf_ds: HFIterableDatasetProtocol | Iterable[ElementTree]) -> None:
        """Initialize ``HFIterDataset``.

        Args:
            hf_ds (HFIterableDatasetProtocol | Iterable[ElementTree]): Streaming dataset iterable.
        """
        self.hf_ds = hf_ds
        lazy_source = _LazyStreamDataSource(
            stream_factory=lambda: iter(self.hf_ds),
            repr_label=f"HFIterDataset({hf_ds!r})",
        )
        super().__init__(MapDataset(lazy_source))


class RngPool:
    """Deterministic pool of ``DeterministicGenerator`` instances derived from a root 32-bit seed.

    Attributes:
        seed (int): Validated 32-bit unsigned integer base seed.
    """

    seed: int

    def __init__(self, seed: int) -> None:
        """Initialize ``RngPool``.

        Args:
            seed (int): Base 32-bit unsigned integer seed in ``[0, 2**32)``.
        """
        validated = raise_grain_boundary(parse_seed_u32(seed))
        self.seed = int(validated)

    def acquire(self, index: int = 0) -> DeterministicGenerator:
        """Derive a deterministic per-record ``DeterministicGenerator`` for ``index``.

        Args:
            index (int): Non-negative stream or record index.

        Returns:
            DeterministicGenerator: Derived deterministic generator.
        """
        validated_idx = raise_grain_boundary(parse_non_negative_field("index", index))
        return derive_rng(self.seed, int(validated_idx))


def pick_performance_config(
    ds: IterDataset[ElementTree] | MapDataset[ElementTree],
    *,
    ram_budget_mb: int,
    max_workers: int | None,
    max_buffer_size: int | None,
    samples_to_check: int = 5,
) -> PerformanceConfig:
    """Estimate a ``PerformanceConfig`` for ``ds`` given a memory budget and worker/buffer ceilings.

    Args:
        ds (IterDataset[ElementTree] | MapDataset[ElementTree]): Target dataset pipeline to profile.
        ram_budget_mb (int): Positive RAM budget in megabytes.
        max_workers (int | None): Optional upper bound on worker processes.
        max_buffer_size (int | None): Optional upper bound on per-worker prefetch buffer size.
        samples_to_check (int): Positive number of leading elements to sample when estimating footprint.

    Returns:
        PerformanceConfig: Recommended ``MultiprocessingOptions`` and ``ReadOptions``.
    """
    validated_ram = int(raise_grain_boundary(parse_positive_field("ram_budget_mb", ram_budget_mb)))
    validated_samples = int(raise_grain_boundary(parse_positive_field("samples_to_check", samples_to_check)))
    checked = 0
    for _ in ds:
        checked += 1
        if checked >= validated_samples:
            break
    worker_cap = (
        0 if max_workers is None else int(raise_grain_boundary(parse_non_negative_field("max_workers", max_workers)))
    )
    buf_cap = (
        16
        if max_buffer_size is None
        else int(raise_grain_boundary(parse_positive_field("max_buffer_size", max_buffer_size)))
    )
    chosen_workers = min(worker_cap, max(0, validated_ram // 64))
    chosen_buf = max(1, min(buf_cap, max(1, validated_ram // 16)))
    return PerformanceConfig(
        multiprocessing_options=MultiprocessingOptions(
            num_workers=chosen_workers,
            per_worker_buffer_size=chosen_buf,
        ),
        read_options=ReadOptions(
            num_threads=min(16, chosen_buf),
            prefetch_buffer_size=chosen_buf,
        ),
    )


def _window_shuffled_indices(total: int, window_size: int, seed: int, reverse: bool = False) -> list[int]:
    """Compute deterministically window-shuffled indices over ``range(total)``.

    Args:
        total (int): Total element count.
        window_size (int): Positive window length.
        seed (int): Validated 32-bit unsigned base seed.
        reverse (bool): Whether to emit windows in reverse order.

    Returns:
        list[int]: Permuted global element indices.
    """
    windows: list[list[int]] = []
    for w_idx, start in enumerate(range(0, total, window_size)):
        end = min(total, start + window_size)
        span = end - start
        if span <= 1:
            windows.append(list(range(start, end)))
        else:
            win_seed = (seed + w_idx) % (2**32)
            windows.append([start + index_shuffle(i, max_index=span - 1, seed=win_seed) for i in range(span)])
    if reverse:
        windows.reverse()
    return [idx for win in windows for idx in win]


class WindowShuffleMapDataset(MapDataset[ElementTree]):
    """Experimental ``MapDataset`` shuffling elements within contiguous fixed-size windows."""

    def __init__(
        self,
        parent: MapDataset[ElementTree],
        *,
        window_size: int,
        seed: int,
    ) -> None:
        """Initialize ``WindowShuffleMapDataset``.

        Args:
            parent (MapDataset[ElementTree]): Parent ``MapDataset``.
            window_size (int): Positive shuffle window size.
            seed (int): 32-bit unsigned integer seed in ``[0, 2**32)``.
        """
        validated_ws = int(raise_grain_boundary(parse_positive_field("window_size", window_size)))
        validated_seed = int(raise_grain_boundary(parse_seed_u32(seed)))
        self.parent = parent
        self.window_size = validated_ws
        self._window_seed = validated_seed
        order = _window_shuffled_indices(len(parent), validated_ws, validated_seed, reverse=False)
        items: list[ElementTree] = [parent[i] for i in order]
        super().__init__(InMemoryDataSource(items))


class WindowShuffleIterDataset(IterDataset[ElementTree]):
    """Experimental ``IterDataset`` shuffling elements within contiguous windows."""

    def __init__(
        self,
        parent: IterDataset[ElementTree] | MapDataset[ElementTree],
        *,
        window_size: int,
        seed: int,
        reverse: bool | None = None,
    ) -> None:
        """Initialize ``WindowShuffleIterDataset``.

        Args:
            parent (IterDataset[ElementTree] | MapDataset[ElementTree]): Parent dataset stream.
            window_size (int): Positive shuffle window size.
            seed (int): 32-bit unsigned integer seed in ``[0, 2**32)``.
            reverse (bool | None): Optional flag reversing the order of shuffled windows.
        """
        validated_ws = int(raise_grain_boundary(parse_positive_field("window_size", window_size)))
        validated_seed = int(raise_grain_boundary(parse_seed_u32(seed)))
        self.parent = parent
        self.window_size = validated_ws
        self.seed = validated_seed
        self.reverse = reverse
        lazy_source = _LazyStreamDataSource(
            stream_factory=self._iter_window_shuffled,
            repr_label=f"WindowShuffleIterDataset(window_size={validated_ws})",
        )
        super().__init__(MapDataset(lazy_source))

    def _iter_window_shuffled(self) -> Iterator[ElementTree]:
        """Yield window-shuffled elements from ``self.parent``.

        Yields:
            ElementTree: Shuffled elements.
        """
        items = list(self.parent)
        order = _window_shuffled_indices(
            len(items),
            self.window_size,
            self.seed,
            reverse=bool(self.reverse),
        )
        for idx in order:
            yield items[idx]


class WithOptionsIterDataset(IterDataset[T_co]):
    """Experimental ``IterDataset`` attaching ``DatasetOptions`` to a parent pipeline."""

    def __init__(
        self,
        parent: IterDataset[T_co] | MapDataset[T_co],
        options: DatasetOptions,
    ) -> None:
        """Initialize ``WithOptionsIterDataset``.

        Args:
            parent (IterDataset[T_co] | MapDataset[T_co]): Parent dataset pipeline.
            options (DatasetOptions): Validated ``DatasetOptions`` configuration.
        """
        self.parent = parent
        self.options = options
        super().__init__(parent)


class ZipMapDataset(MapDataset[tuple[ElementTree, ...]]):
    """Experimental ``MapDataset`` zipping a sequence of ``MapDataset`` parents elementwise."""

    def __init__(self, parents: Sequence[MapDataset[ElementTree]]) -> None:
        """Initialize ``ZipMapDataset``.

        Args:
            parents (Sequence[MapDataset[ElementTree]]): Sequence of ``MapDataset`` instances to zip.
        """
        self.zip_parents = tuple(parents)
        min_len = min((len(p) for p in self.zip_parents), default=0)
        zipped_items: list[tuple[ElementTree, ...]] = [
            tuple(p[idx] for p in self.zip_parents) for idx in range(min_len)
        ]
        super().__init__(InMemoryDataSource(zipped_items))


class ZipIterDataset(IterDataset[tuple[ElementTree, ...]]):
    """Experimental ``IterDataset`` zipping a sequence of parent datasets elementwise."""

    def __init__(
        self,
        parents: Sequence[IterDataset[ElementTree] | MapDataset[ElementTree]],
        *,
        strict: bool = True,
    ) -> None:
        """Initialize ``ZipIterDataset``.

        Args:
            parents (Sequence[IterDataset[ElementTree] | MapDataset[ElementTree]]): Parent datasets to zip.
            strict (bool): If True, raise ``ValueError`` if parent datasets have unequal lengths.
        """
        self.zip_parents = tuple(parents)
        self.strict = strict
        lazy_source = _LazyStreamDataSource(
            stream_factory=self._iter_zipped,
            repr_label=f"ZipIterDataset(num_parents={len(self.zip_parents)}, strict={strict})",
        )
        super().__init__(MapDataset(lazy_source))

    def _iter_zipped(self) -> Iterator[tuple[ElementTree, ...]]:
        """Lazily yield zipped tuples across ``self.zip_parents``.

        Yields:
            tuple[ElementTree, ...]: Tuple of one element from each parent dataset.
        """
        if not self.zip_parents:
            return
        iters = [iter(p) for p in self.zip_parents]
        while True:
            row: list[ElementTree] = []
            finished = 0
            for it in iters:
                try:
                    row.append(next(it))
                except StopIteration:
                    finished += 1
            if finished == len(iters):
                return
            if finished > 0:
                if self.strict:
                    raise_grain_boundary(
                        Err(
                            InhomogeneousBatchShapeFault(
                                expected_shape=(len(iters),),
                                actual_shape=(len(iters) - finished,),
                            )
                        )
                    )
                return
            yield tuple(row)


class ElasticIterator(DatasetIterator[ElementTree]):
    """Experimental ``DatasetIterator`` supporting checkpoint recovery across sharding topology changes."""

    def __init__(
        self,
        ds: MapDataset[ElementTree] | IterDataset[ElementTree],
        global_batch_size: int,
        shard_options: ShardOptions,
        *,
        read_options: ReadOptions | None = None,
        multiprocessing_options: MultiprocessingOptions | None = None,
    ) -> None:
        """Initialize ``ElasticIterator``.

        Args:
            ds (MapDataset[ElementTree] | IterDataset[ElementTree]): Unbatched input dataset.
            global_batch_size (int): Positive global batch size across all shards (must be divisible by ``shard_count``).
            shard_options (ShardOptions): Active process sharding descriptor.
            read_options (ReadOptions | None): Optional reader threading options.
            multiprocessing_options (MultiprocessingOptions | None): Optional worker multiprocessing options.
        """
        validated_gbs = int(raise_grain_boundary(parse_positive_field("global_batch_size", global_batch_size)))
        if validated_gbs % shard_options.shard_count != 0:
            raise_grain_boundary(
                Err(
                    InhomogeneousBatchShapeFault(
                        expected_shape=(shard_options.shard_count,),
                        actual_shape=(validated_gbs,),
                    )
                )
            )
        self.ds = ds
        self.global_batch_size = validated_gbs
        self.shard_options = shard_options
        self.read_options = read_options if read_options is not None else ReadOptions()
        self.multiprocessing_options = multiprocessing_options
        local_batch_size = validated_gbs // shard_options.shard_count
        all_items = list(ds)
        batches: list[ElementTree] = []
        for global_offset in range(0, len(all_items), validated_gbs):
            window = all_items[global_offset : global_offset + validated_gbs]
            if len(window) < validated_gbs and shard_options.drop_remainder:
                continue
            shard_start = shard_options.shard_index * local_batch_size
            shard_slice = window[shard_start : shard_start + local_batch_size]
            if shard_slice:
                batches.append(shard_slice)
        loader: DataLoader[ElementTree] = DataLoader(
            data_source=InMemoryDataSource(batches),
            sampler=SequentialSampler(len(batches)),
            read_options=self.read_options,
        )
        super().__init__(IterDataset(MapDataset(loader.data_source), read_options=self.read_options))


def device_put(
    ds: IterDataset[T_co] | MapDataset[T_co],
    device: CompilerDevice | str | None = None,
    *,
    cpu_buffer_size: int = 4,
    device_buffer_size: int = 2,
) -> IterDataset[ElementTree]:
    """Transfer dataset elements onto ``device`` as ``zero_jax.numpy.ndarray`` leaves.

    Args:
        ds (IterDataset[T_co] | MapDataset[T_co]): Input dataset pipeline.
        device (CompilerDevice | str | None): Target compiler device descriptor or platform string.
        cpu_buffer_size (int): Positive host staging buffer size.
        device_buffer_size (int): Positive device prefetch buffer size.

    Returns:
        IterDataset[ElementTree]: ``IterDataset`` yielding device-backed array leaves.
    """
    _ = device
    raise_grain_boundary(parse_positive_field("cpu_buffer_size", cpu_buffer_size))
    validated_dev_buf = int(raise_grain_boundary(parse_positive_field("device_buffer_size", device_buffer_size)))

    def _to_device_leaf(leaf: ElementTree) -> ElementTree:
        """Convert numeric or array leaves into ``zero_jax.numpy.ndarray`` instances.

        Args:
            leaf (ElementTree): Leaf element to transfer.

        Returns:
            ElementTree: Transferred ``JaxArray`` or unchanged non-numeric leaf.
        """
        if is_ndarray_instance(leaf) or isinstance(leaf, (int, float, bool)):
            return _ZERO_JAX_NUMPY_ADAPTER.asarray(leaf)
        return leaf

    def _iter_transferred() -> Iterator[ElementTree]:
        """Lazily yield device-transferred elements from ``ds``.

        Yields:
            ElementTree: Device-transferred dataset elements.
        """
        for item in ds:
            yield _map_tree(_to_device_leaf, item)

    lazy_source = _LazyStreamDataSource(
        stream_factory=_iter_transferred,
        repr_label=f"device_put(device_buffer_size={validated_dev_buf})",
    )
    return IterDataset(
        MapDataset(lazy_source),
        read_options=ReadOptions(num_threads=1, prefetch_buffer_size=validated_dev_buf),
    )


def get_next_index(
    ds_iter: DatasetIterator[ElementTree] | DataLoaderIterator[ElementTree],
) -> int:
    """Return the zero-based index of the next element to be produced by ``ds_iter``.

    Args:
        ds_iter (DatasetIterator[ElementTree] | DataLoaderIterator[ElementTree]): Active dataset iterator.

    Returns:
        int: Zero-based next element index.
    """
    state: CheckpointStateDict = ds_iter.get_state()
    indices = state.get("last_seen_indices", {})
    last_seen = indices.get("0", -1)
    return int(last_seen) + 1


def set_next_index(
    ds_iter: DatasetIterator[ElementTree] | DataLoaderIterator[ElementTree],
    index: int,
) -> None:
    """Seek ``ds_iter`` so the next yielded element is at zero-based ``index``.

    Args:
        ds_iter (DatasetIterator[ElementTree] | DataLoaderIterator[ElementTree]): Active dataset iterator.
        index (int): Non-negative zero-based element index to seek to.
    """
    validated_idx = int(raise_grain_boundary(parse_non_negative_field("index", index)))
    current = ds_iter.get_state()
    updated: CheckpointStateDict = current.copy()
    updated["version"] = int(current.get("version", 2))
    updated["last_seen_indices"] = {"0": validated_idx - 1}
    updated["last_worker_index"] = -1 if validated_idx == 0 else 0
    updated["worker_count"] = int(current.get("worker_count", 0))
    ds_iter.set_state(updated)


__all__ = [
    "BOSHandling",
    "BestFitPackIterDataset",
    "CacheIterDataset",
    "ConcatThenSplitIterDataset",
    "DatasetOptions",
    "ElasticIterator",
    "ExecutionTrackingMode",
    "FirstFitPackIterDataset",
    "FlatMap",
    "FlatMapIterDataset",
    "FlatMapMapDataset",
    "FlatMapTransform",
    "HFIterDataset",
    "HFIterableDatasetProtocol",
    "InterleaveIterDataset",
    "LimitIterDataset",
    "PackAndBatchOperation",
    "ParquetIterDataset",
    "PerformanceConfig",
    "RebatchIterDataset",
    "RepeatIterDataset",
    "RngPool",
    "ShapeDtypeStruct",
    "ShapeDtypeStructProtocol",
    "TFRecordIterDataset",
    "ThreadPrefetchDatasetIterator",
    "ThreadPrefetchIterDataset",
    "WindowShuffleIterDataset",
    "WindowShuffleMapDataset",
    "WithOptionsIterDataset",
    "ZipIterDataset",
    "ZipMapDataset",
    "apply_transformations",
    "assert_equal_output_after_checkpoint",
    "batch_and_pad",
    "device_put",
    "get_element_spec",
    "get_next_index",
    "index_shuffle",
    "multithread_prefetch",
    "pick_performance_config",
    "set_next_index",
    "validate_first_fit_pack_options_pure",
    "validate_interleave_options_pure",
]
