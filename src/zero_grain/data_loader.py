"""DataLoader, DataLoaderIterator, and ``load`` convenience API for zero-grain."""

from __future__ import annotations

import pickle
from collections.abc import Callable, Iterator, Sequence
from typing import Generic, Literal, TypeAlias, Union, overload

import zero_jax
from ml_switcheroo_ir import Err, Ok, Result

from zero_grain._errors import (
    CheckpointStateMismatchFault,
    DataSourceConfigurationFault,
    GrainDomainError,
    WorkerSerializationFault,
    WorkerTerminationFault,
)
from zero_grain._exceptions import raise_grain_boundary, raise_grain_validation_boundary
from zero_grain._identifiers import WorkerId, as_non_negative_int, parse_non_negative_field
from zero_grain._types import CheckpointStateDict, ElementTree, JaxArray, T_co, T_in, T_out
from zero_grain.checkpoint import (
    CHECKPOINT_STATE_PRETTY,
    CheckpointState,
    checkpoint_state_to_dict,
    validate_checkpoint_state_pure,
)
from zero_grain.data_sources import InMemoryArrayDataSource, InMemoryDataSource, RandomAccessDataSource
from zero_grain.operations import (
    BatchOperation,
    FilterOperation,
    FlatMapOperation,
    MapOperation,
    MapWithIndexOperation,
    Operation,
    RandomMapOperation,
)
from zero_grain.options import DataLoaderOptions, LoadOptions, ReadOptions
from zero_grain.record import Record, RecordMetadata
from zero_grain.samplers import IndexSampler, Sampler, SequentialSampler
from zero_grain.sharding import NoSharding, ShardOptions, even_split
from zero_grain.transforms import (
    Batch,
    FilterTransform,
    FlatMapTransform,
    MapTransform,
    MapWithIndexTransform,
    RandomMapTransform,
)

TransformationSpec: TypeAlias = Union[
    Batch[T_in, T_out],
    MapTransform[T_in, T_out],
    RandomMapTransform[T_in, T_out],
    FilterTransform[T_in],
    FlatMapTransform[T_in, T_out],
    MapWithIndexTransform[T_in, T_out],
    Operation[T_in, T_out],
    Callable[[T_in], T_out],
]


def normalize_operation(
    transform: TransformationSpec[ElementTree, ElementTree],
) -> Operation[ElementTree, ElementTree]:
    """Convert a ``Transform``, ``Operation``, or callable into an ``Operation``.

    Args:
        transform (TransformationSpec[ElementTree, ElementTree]): Transform specification to normalize.

    Returns:
        Operation[ElementTree, ElementTree]: Executable pipeline ``Operation``.
    """
    if isinstance(transform, Operation):
        return transform
    if isinstance(transform, Batch):
        return BatchOperation(
            batch_size=transform.batch_size,
            drop_remainder=transform.drop_remainder,
            batch_fn=transform.batch_fn,
            as_jax_array=transform.as_jax_array,
        )
    if isinstance(transform, MapTransform):
        return MapOperation(map_function=transform)
    if isinstance(transform, MapWithIndexTransform):
        return MapWithIndexOperation(map_function=transform)
    if isinstance(transform, RandomMapTransform):
        return RandomMapOperation(random_map_function=transform)
    if isinstance(transform, FilterTransform):
        return FilterOperation(condition_function=transform)
    if isinstance(transform, FlatMapTransform):
        return FlatMapOperation(flat_map_function=transform)
    return MapOperation(map_function=transform)


class DataLoader(Generic[T_co]):
    """Composable data loader applying a ``Sampler`` and ``operations`` over a ``data_source``.

    Attributes:
        data_source (RandomAccessDataSource[T_co] | Sequence[T_co]): Underlying indexable data source.
        sampler (Sampler | Sequence[int]): Record metadata sampler.
        operations (tuple[Operation[ElementTree, ElementTree], ...]): Normalized pipeline operations.
        worker_count (int): Configured worker stream count.
        worker_buffer_size (int): Per-worker prefetch buffer size.
        shard_options (ShardOptions | None): Sharding configuration.
        read_options (ReadOptions | None): Reader thread and prefetch options.
        enable_profiling (bool): Whether profiling is enabled.
        sequential_slice (bool): Whether workers read contiguous sequential slices.
    """

    def __init__(
        self,
        data_source: RandomAccessDataSource[T_co] | Sequence[T_co] | None = None,
        sampler: Sampler | Sequence[int] | None = None,
        operations: Sequence[TransformationSpec[ElementTree, ElementTree]] = (),
        worker_count: int | None = 0,
        worker_buffer_size: int = 1,
        shard_options: ShardOptions | None = None,
        read_options: ReadOptions | None = None,
        enable_profiling: bool = False,
        options: DataLoaderOptions | None = None,
        sequential_slice: bool = False,
    ) -> None:
        """Initialize ``DataLoader``.

        Args:
            data_source (RandomAccessDataSource[T_co] | Sequence[T_co] | None):
                Source providing indexed access to records.
            sampler (Sampler | Sequence[int] | None):
                Sampler generating ``RecordMetadata`` indices.
            operations (Sequence[TransformationSpec[ElementTree, ElementTree]]):
                Ordered sequence of transforms or operations.
            worker_count (int | None): Number of parallel worker streams (must be ``>= 0``).
            worker_buffer_size (int): Per-worker prefetch buffer size.
            shard_options (ShardOptions | None): Sharding configuration.
            read_options (ReadOptions | None): Reader thread and buffer options.
            enable_profiling (bool): Whether profiling is enabled.
            options (DataLoaderOptions | None): Optional legacy ``DataLoaderOptions``.
            sequential_slice (bool): Whether workers read contiguous sequential slices.
        """
        effective_workers = worker_count if worker_count is not None else 0
        if options is not None and not effective_workers:
            effective_workers = options.worker_count
        validated_workers = raise_grain_boundary(parse_non_negative_field("worker_count", effective_workers))

        effective_read_options = (
            options.read_options if (read_options is None and options is not None) else read_options
        )

        self.data_source: RandomAccessDataSource[T_co] | Sequence[T_co] = (
            data_source if data_source is not None else InMemoryDataSource([])
        )
        if sampler is not None:
            self.sampler: Sampler | Sequence[int] = sampler
        else:
            ds_len = len(self.data_source)
            self.sampler = (
                SequentialSampler(num_records=ds_len, shard_options=shard_options) if ds_len > 0 else Sampler()
            )
        self.operations: tuple[Operation[ElementTree, ElementTree], ...] = tuple(
            normalize_operation(op) for op in operations
        )
        self.worker_count = int(validated_workers)
        self.worker_buffer_size = worker_buffer_size
        self.shard_options = shard_options
        self.read_options = effective_read_options
        self.enable_profiling = enable_profiling
        self.sequential_slice = sequential_slice

    def __iter__(self) -> DataLoaderIterator[T_co]:
        """Create a new ``DataLoaderIterator`` over this ``DataLoader``.

        Returns:
            DataLoaderIterator[T_co]: Fresh iterator instance.
        """
        if self.worker_count > 0:
            for op in self.operations:
                try:
                    pickle.dumps(op)
                except (pickle.PickleError, ValueError, TypeError, AttributeError):
                    return raise_grain_boundary(
                        Err(
                            WorkerSerializationFault(
                                operation_repr=repr(op),
                                reason="I shall not be pickled",
                            )
                        )
                    )
        return DataLoaderIterator(self)


class _LazySamplerSequence:
    """Lazy O(1)-memory indexable view over ``SequentialSampler`` or ``IndexSampler`` shard records."""

    def __init__(self, sampler: SequentialSampler | IndexSampler) -> None:
        """Initialize ``_LazySamplerSequence``.

        Args:
            sampler (SequentialSampler | IndexSampler): Backing sampler instance.
        """
        self._sampler = sampler
        self._start = sampler.shard_options.shard_index
        self._step = sampler.shard_options.shard_count
        self._max_index = len(sampler)
        if self._max_index <= self._start:
            self._length = 0
        else:
            self._length = (self._max_index - 1 - self._start) // self._step + 1

    def __len__(self) -> int:
        """Return the number of records in the active shard.

        Returns:
            int: Shard record count.
        """
        return self._length

    def __getitem__(self, index: int) -> RecordMetadata:
        """Return the ``RecordMetadata`` at shard position ``index``.

        Args:
            index (int): Non-negative shard-relative index.

        Returns:
            RecordMetadata: Resolved metadata at ``index``.
        """
        return self._sampler[self._start + index * self._step]


class _WorkerStream:
    """Internal per-worker pipeline execution stream tracking consumed sampler positions.

    Attributes:
        worker_idx (int): Worker index in ``[0, worker_total)``.
        worker_total (int): Total number of worker streams.
        data_source (RandomAccessDataSource[ElementTree] | Sequence[ElementTree]): Backing data source.
        sampler_records (Sequence[RecordMetadata] | _LazySamplerSequence): Sampler metadata sequence.
        operations (Sequence[Operation[ElementTree, ElementTree]]): Pipeline operations.
        last_seen_index (int): Most recent sampler index consumed by this worker.
        sequential_slice (bool): Whether contiguous sequential slicing is enabled.
    """

    def __init__(
        self,
        worker_idx: int,
        worker_total: int,
        data_source: RandomAccessDataSource[ElementTree] | Sequence[ElementTree],
        sampler_records: Sequence[RecordMetadata] | _LazySamplerSequence,
        operations: Sequence[Operation[ElementTree, ElementTree]],
        initial_last_seen: int,
        sequential_slice: bool = False,
    ) -> None:
        """Initialize ``_WorkerStream``.

        Args:
            worker_idx (int): Worker index in ``[0, worker_total)``.
            worker_total (int): Total number of worker streams.
            data_source (RandomAccessDataSource[ElementTree] | Sequence[ElementTree]): Backing data source.
            sampler_records (Sequence[RecordMetadata] | _LazySamplerSequence): Full sequence of sampler metadata items.
            operations (Sequence[Operation[ElementTree, ElementTree]]): Normalized pipeline operations.
            initial_last_seen (int): Initial ``last_seen_indices`` value for this worker.
            sequential_slice (bool): Whether this worker reads a contiguous slice of ``sampler_records``.
        """
        self.worker_idx = worker_idx
        self.worker_total = worker_total
        self.data_source = data_source
        self.sampler_records = sampler_records
        self.operations = operations
        self.last_seen_index = initial_last_seen
        self.sequential_slice = sequential_slice
        self._emitted_count = 0
        self._iter: Iterator[Record[ElementTree]] = self._build_pipeline(min_sampler_index=initial_last_seen)

    def _build_pipeline(
        self,
        min_sampler_index: int,
    ) -> Iterator[Record[ElementTree]]:
        """Construct the chained generator pipeline starting after ``min_sampler_index``.

        Args:
            min_sampler_index (int): Sampler index up to which records have already been consumed.

        Returns:
            Iterator[Record[ElementTree]]: Chained record iterator for this worker.
        """

        def _source_gen() -> Iterator[Record[ElementTree]]:
            """Yield source records assigned to this worker after ``min_sampler_index``.

            Yields:
                Record[ElementTree]: Source records for this worker.
            """
            total_records = len(self.sampler_records)
            if self.sequential_slice and self.worker_total > 1:
                start_pos, end_pos = even_split(
                    total_records,
                    ShardOptions(
                        shard_index=self.worker_idx,
                        shard_count=self.worker_total,
                        drop_remainder=False,
                    ),
                )
                step_pos = 1
            else:
                start_pos = self.worker_idx
                end_pos = total_records
                step_pos = self.worker_total
            pos = start_pos
            while pos < end_pos:
                meta = self.sampler_records[pos]
                meta_idx = meta.index if meta.index is not None else pos
                if meta_idx > min_sampler_index:
                    self.last_seen_index = meta_idx
                    key = meta.record_key if meta.record_key is not None else meta_idx
                    raw_data: ElementTree = self.data_source[key]
                    record_meta = RecordMetadata(
                        index=meta_idx,
                        record_key=key,
                        rng=meta.rng,
                    )
                    yield Record[ElementTree](metadata=record_meta, data=raw_data)
                pos += step_pos

        stream: Iterator[Record[ElementTree]] = _source_gen()
        for op in self.operations:
            stream = op(stream)
        return stream

    def next_element(self) -> ElementTree:
        """Advance this worker stream by one output element.

        Returns:
            ElementTree: Next transformed element from this worker.
        """
        try:
            rec = next(self._iter)
        except SystemExit as exc:
            exit_code: int | str | None = exc.code
            return raise_grain_boundary(Err(WorkerTerminationFault(exit_code=exit_code)))
        self._emitted_count += 1
        return rec.data


@overload
def _project_loader_output(val: ElementTree, loader: DataLoader[T_co]) -> T_co:
    """Project a pipeline output element onto ``loader``'s static output type ``T_co``.

    Args:
        val (ElementTree): Pipeline output element.
        loader (DataLoader[T_co]): Parent typed ``DataLoader`` witness.

    Returns:
        T_co: Projected output element.
    """


@overload
def _project_loader_output(val: ElementTree, loader: None) -> ElementTree:
    """Identity overload when ``loader`` witness is ``None``.

    Args:
        val (ElementTree): Pipeline output element.
        loader (None): Empty witness sentinel.

    Returns:
        ElementTree: Unmodified output element.
    """


def _project_loader_output(val: ElementTree, loader: DataLoader[ElementTree] | None) -> ElementTree:
    """Return ``val`` using ``loader`` as its static ``DataLoader[T_co]`` witness.

    Args:
        val (ElementTree): Pipeline output element.
        loader (DataLoader[ElementTree] | None): Parent ``DataLoader`` instance or ``None``.

    Returns:
        ElementTree: Pipeline output element.
    """
    _ = loader
    return val


class DataLoaderIterator(Generic[T_co]):
    """Stateful, checkpointable iterator over a ``DataLoader``.

    Attributes:
        data_loader (DataLoader[T_co]): Parent ``DataLoader`` instance.
        validate_state (bool): Whether restored checkpoint states are validated against configuration.
        worker_count (int): Configured worker count.
        sampler (Sampler | Sequence[int]): Active sampler.
        data_source (RandomAccessDataSource[T_co] | Sequence[T_co]): Backing data source.
    """

    def __init__(
        self,
        data_loader: DataLoader[T_co] | None = None,
        state: CheckpointStateDict | None = None,
        validate_state: bool = True,
    ) -> None:
        """Initialize ``DataLoaderIterator``.

        Args:
            data_loader (DataLoader[T_co] | None): Parent ``DataLoader`` to iterate.
            state (CheckpointStateDict | None): Optional initial checkpoint state to restore.
            validate_state (bool): Whether to validate ``state`` on restoration.
        """
        self.data_loader: DataLoader[T_co] = data_loader if data_loader is not None else DataLoader()
        self.validate_state = validate_state
        self.worker_count = self.data_loader.worker_count
        self.sampler = self.data_loader.sampler
        self.data_source: RandomAccessDataSource[T_co] | Sequence[T_co] = self.data_loader.data_source
        self._prefetch_started = False

        self._sampler_records: Sequence[RecordMetadata] | _LazySamplerSequence = self._materialize_sampler()
        self._effective_workers = max(1, self.worker_count)
        self._last_worker_index = -1
        self._next_worker_turn = 0
        self._step_offset = 0
        self._workers: list[_WorkerStream] = []
        self._reset_workers(initial_indices=None)

        if state is not None:
            self.set_state(state)

    def _materialize_sampler(self) -> Sequence[RecordMetadata] | _LazySamplerSequence:
        """Return a lazy or materialized sequence of ``RecordMetadata`` entries from ``self.sampler``.

        Returns:
            Sequence[RecordMetadata] | _LazySamplerSequence: Ordered sequence of ``RecordMetadata`` items.
        """
        if type(self.sampler) in (SequentialSampler, IndexSampler) and isinstance(
            self.sampler, (SequentialSampler, IndexSampler)
        ):
            return _LazySamplerSequence(self.sampler)
        records: list[RecordMetadata] = []
        for item in self.sampler:
            if isinstance(item, RecordMetadata):
                records.append(item)
            else:
                records.append(RecordMetadata(index=int(item), record_key=int(item)))
        return records

    def _default_last_seen_indices(self) -> dict[str, int]:
        """Compute the initial ``last_seen_indices`` dictionary before iteration starts.

        Returns:
            dict[str, int]: Worker index string mapped to initial seen index.
        """
        if self.worker_count <= 0:
            return {"0": -1}
        return {str(i): -self.worker_count + i for i in range(self.worker_count)}

    def _reset_workers(
        self,
        initial_indices: dict[str, int] | None,
    ) -> None:
        """Initialize or reset the internal ``_WorkerStream`` instances.

        Args:
            initial_indices (dict[str, int] | None): Optional per-worker starting indices.
        """
        defaults = self._default_last_seen_indices()
        indices = initial_indices if initial_indices is not None else defaults
        self._effective_workers = max(1, self.worker_count)
        self._workers = [
            _WorkerStream(
                worker_idx=w_idx,
                worker_total=self._effective_workers,
                data_source=self.data_source,
                sampler_records=self._sampler_records,
                operations=self.data_loader.operations,
                initial_last_seen=indices.get(str(w_idx), defaults.get(str(w_idx), -1)),
                sequential_slice=self.data_loader.sequential_slice,
            )
            for w_idx in range(self._effective_workers)
        ]

    def __iter__(self) -> DataLoaderIterator[T_co]:
        """Return ``self`` as an iterator.

        Returns:
            DataLoaderIterator[T_co]: Self iterator reference.
        """
        return self

    def __next__(self) -> T_co:
        """Return the next transformed element from the pipeline stream.

        Returns:
            T_co: Next dataset element.

        Raises:
            StopIteration: When all worker streams are exhausted.
        """
        if not self._sampler_records:
            raise StopIteration

        num_w = len(self._workers)
        for offset in range(num_w):
            w_idx = (self._next_worker_turn + offset) % num_w
            try:
                val = self._workers[w_idx].next_element()
            except StopIteration:
                continue
            self._next_worker_turn = (w_idx + 1) % num_w
            if self.worker_count > 0:
                self._last_worker_index = w_idx
            self._step_offset += 1
            return _project_loader_output(val, self.data_loader)
        raise StopIteration

    def start_prefetch(self) -> None:
        """Start background prefetching (no-op in synchronous execution mode)."""
        self._prefetch_started = True

    def _capture_checkpoint_state(self) -> CheckpointState:
        """Capture the current iterator checkpoint state as a frozen ``CheckpointState`` ADT.

        Returns:
            CheckpointState: Frozen algebraic checkpoint state.
        """
        has_flatmap = any(isinstance(op, FlatMapOperation) for op in self.data_loader.operations)
        defaults = self._default_last_seen_indices()
        pairs: list[tuple[WorkerId, int]] = []
        for w_idx, worker in enumerate(self._workers):
            if has_flatmap:
                seen_val = worker._emitted_count - 1 if worker._emitted_count > 0 else defaults.get(str(w_idx), -1)
            else:
                seen_val = worker.last_seen_index
            pairs.append((WorkerId(as_non_negative_int(w_idx)), seen_val))
        return CheckpointState(
            version=as_non_negative_int(2),
            last_seen_indices=tuple(pairs),
            last_worker_index=self._last_worker_index,
            worker_count=as_non_negative_int(self.worker_count),
            sampler_repr=repr(self.sampler),
            data_source_repr=repr(self.data_source),
        )

    def get_state(self) -> CheckpointStateDict:
        """Capture the current iterator checkpoint state.

        Returns:
            CheckpointStateDict: Dictionary suitable for ``set_state`` restoration.
        """
        return checkpoint_state_to_dict(self._capture_checkpoint_state())

    def _validate_checkpoint_state(self, state: CheckpointStateDict) -> None:
        """Validate ``state`` against this iterator's configuration when ``validate_state`` is True.

        Args:
            state (CheckpointStateDict): State dictionary to validate.
        """
        if not self.validate_state:
            return
        expected = self._capture_checkpoint_state()
        raw_wc = state.get("worker_count", self.worker_count)
        if raw_wc < 0:
            raise_grain_boundary(
                Err(
                    CheckpointStateMismatchFault(
                        field_name="worker_count",
                        expected=self.worker_count,
                        actual=raw_wc,
                        message=(
                            f"Checkpoint worker_count {raw_wc} does not match "
                            f"DataLoader worker_count {self.worker_count}"
                        ),
                    )
                )
            )
        candidate = CheckpointState(
            version=as_non_negative_int(state.get("version", 2)),
            last_seen_indices=(),
            last_worker_index=state.get("last_worker_index", -1),
            worker_count=as_non_negative_int(raw_wc),
            sampler_repr=state.get("sampler", ""),
            data_source_repr=state.get("data_source", ""),
        )
        raise_grain_validation_boundary(
            validate_checkpoint_state_pure(candidate, expected, check_worker_count="worker_count" in state)
        )

    def set_state(self, state: CheckpointStateDict) -> None:
        """Restore the iterator to a previously captured checkpoint ``state``.

        Args:
            state (CheckpointStateDict): Checkpoint dictionary from ``get_state()``.
        """
        self._validate_checkpoint_state(state)
        last_indices = state.get("last_seen_indices", {})
        if not last_indices:
            return
        last_worker = state.get("last_worker_index", -1)
        has_flatmap = any(isinstance(op, FlatMapOperation) for op in self.data_loader.operations)
        max_seen = max(last_indices.values())
        if max_seen < 0:
            self._last_worker_index = -1
            self._next_worker_turn = 0
            self._step_offset = 0
            self._reset_workers(initial_indices=None)
            return

        if has_flatmap:
            self._reset_workers(initial_indices=None)
            total_steps = 0
            for w_idx, worker in enumerate(self._workers):
                w_seen = last_indices.get(str(w_idx), -1)
                w_target = w_seen + 1 if w_seen >= 0 else 0
                for _ in range(w_target):
                    try:
                        worker.next_element()
                        total_steps += 1
                    except StopIteration:
                        break
            self._last_worker_index = last_worker
            self._next_worker_turn = (
                (last_worker + 1) % self.worker_count if (self.worker_count > 0 and last_worker >= 0) else 0
            )
            self._step_offset = total_steps
            return

        self._last_worker_index = last_worker
        self._next_worker_turn = (
            (last_worker + 1) % self.worker_count if (self.worker_count > 0 and last_worker >= 0) else 0
        )
        self._step_offset = max_seen + 1
        self._reset_workers(initial_indices=dict(last_indices))

    def __str__(self) -> str:
        """Return the formatted checkpoint state string matching ``PyGrainDatasetIterator``.

        Returns:
            str: Multi-line JSON-formatted iterator state string.
        """
        return CHECKPOINT_STATE_PRETTY.render(self._capture_checkpoint_state())


PyGrainDatasetIterator = DataLoaderIterator
_EagerDataLoaderIterator = DataLoaderIterator


@overload
def load(
    data_source: RandomAccessDataSource[T_co] | Sequence[T_co] | None = None,
    *,
    num_epochs: int | None = None,
    shuffle: bool = False,
    seed: int | None = None,
    shard_options: ShardOptions | None = None,
    transformations: Sequence[TransformationSpec[ElementTree, ElementTree]] = (),
    batch_size: int | None = None,
    drop_remainder: bool = False,
    worker_count: int | None = 0,
    read_options: ReadOptions | None = None,
    options: LoadOptions | None = None,
    source: RandomAccessDataSource[T_co] | Sequence[T_co] | None = None,
    as_jax_array: Literal[False] = False,
) -> DataLoader[T_co]:
    """Construct a source-typed ``DataLoader[T_co]`` when ``as_jax_array`` is ``False``.

    Args:
        data_source (RandomAccessDataSource[T_co] | Sequence[T_co] | None):
            Input random-access data source or sequence.
        num_epochs (int | None): Number of epochs to iterate.
        shuffle (bool): Whether to shuffle records within each epoch.
        seed (int | None): Seed used when ``shuffle=True``.
        shard_options (ShardOptions | None): Sharding configuration (defaults to ``NoSharding()``).
        transformations (Sequence[TransformationSpec[ElementTree, ElementTree]]): Sequence of transforms to apply.
        batch_size (int | None): Optional batch size to append a ``BatchOperation``.
        drop_remainder (bool): Whether to drop trailing incomplete batches.
        worker_count (int | None): Number of worker processes.
        read_options (ReadOptions | None): Reader threading and buffer options.
        options (LoadOptions | None): Optional legacy ``LoadOptions`` container.
        source (RandomAccessDataSource[T_co] | Sequence[T_co] | None):
            Optional legacy keyword alias for ``data_source``.
        as_jax_array (Literal[False]): Disable JAX array batch coercion.

    Returns:
        DataLoader[T_co]: Configured ``DataLoader`` instance.
    """


@overload
def load(
    data_source: RandomAccessDataSource[ElementTree] | Sequence[ElementTree] | None = None,
    *,
    num_epochs: int | None = None,
    shuffle: bool = False,
    seed: int | None = None,
    shard_options: ShardOptions | None = None,
    transformations: Sequence[TransformationSpec[ElementTree, ElementTree]] = (),
    batch_size: int | None = None,
    drop_remainder: bool = False,
    worker_count: int | None = 0,
    read_options: ReadOptions | None = None,
    options: LoadOptions | None = None,
    source: RandomAccessDataSource[ElementTree] | Sequence[ElementTree] | None = None,
    as_jax_array: bool = False,
) -> DataLoader[ElementTree]:
    """Construct a ``DataLoader[ElementTree]`` when ``as_jax_array`` is ``True`` or dynamic ``bool``.

    Args:
        data_source (RandomAccessDataSource[ElementTree] | Sequence[ElementTree] | None):
            Input random-access data source or sequence.
        num_epochs (int | None): Number of epochs to iterate.
        shuffle (bool): Whether to shuffle records within each epoch.
        seed (int | None): Seed used when ``shuffle=True``.
        shard_options (ShardOptions | None): Sharding configuration (defaults to ``NoSharding()``).
        transformations (Sequence[TransformationSpec[ElementTree, ElementTree]]): Sequence of transforms to apply.
        batch_size (int | None): Optional batch size to append a ``BatchOperation``.
        drop_remainder (bool): Whether to drop trailing incomplete batches.
        worker_count (int | None): Number of worker processes.
        read_options (ReadOptions | None): Reader threading and buffer options.
        options (LoadOptions | None): Optional legacy ``LoadOptions`` container.
        source (RandomAccessDataSource[ElementTree] | Sequence[ElementTree] | None):
            Optional legacy keyword alias for ``data_source``.
        as_jax_array (bool): Whether ``BatchOperation`` stacks leaves directly into ``zero_jax.numpy.ndarray``.

    Returns:
        DataLoader[ElementTree]: Configured ``DataLoader`` instance.
    """


def load(
    data_source: RandomAccessDataSource[ElementTree] | Sequence[ElementTree] | None = None,
    *,
    num_epochs: int | None = None,
    shuffle: bool = False,
    seed: int | None = None,
    shard_options: ShardOptions | None = None,
    transformations: Sequence[TransformationSpec[ElementTree, ElementTree]] = (),
    batch_size: int | None = None,
    drop_remainder: bool = False,
    worker_count: int | None = 0,
    read_options: ReadOptions | None = None,
    options: LoadOptions | None = None,
    source: RandomAccessDataSource[ElementTree] | Sequence[ElementTree] | None = None,
    as_jax_array: bool = False,
) -> DataLoader[ElementTree]:
    """Construct a ``DataLoader`` for ``data_source``.

    Args:
        data_source (RandomAccessDataSource[ElementTree] | Sequence[ElementTree] | None):
            Input random-access data source or sequence.
        num_epochs (int | None): Number of epochs to iterate.
        shuffle (bool): Whether to shuffle records within each epoch.
        seed (int | None): Seed used when ``shuffle=True``.
        shard_options (ShardOptions | None): Sharding configuration (defaults to ``NoSharding()``).
        transformations (Sequence[TransformationSpec[ElementTree, ElementTree]]): Sequence of transforms to apply.
        batch_size (int | None): Optional batch size to append a ``BatchOperation``.
        drop_remainder (bool): Whether to drop trailing incomplete batches.
        worker_count (int | None): Number of worker processes.
        read_options (ReadOptions | None): Reader threading and buffer options.
        options (LoadOptions | None): Optional legacy ``LoadOptions`` container.
        source (RandomAccessDataSource[ElementTree] | Sequence[ElementTree] | None):
            Optional legacy keyword alias for ``data_source``.
        as_jax_array (bool): Whether ``BatchOperation`` stacks leaves directly into ``zero_jax.numpy.ndarray``.

    Returns:
        DataLoader[ElementTree]: Configured ``DataLoader`` instance.
    """
    resolved_sharding = shard_options if shard_options is not None else NoSharding()
    if options is not None:
        num_epochs = options.num_epochs if num_epochs is None else num_epochs
        shuffle = options.shuffle or shuffle
        seed = options.seed if seed is None else seed
        batch_size = options.batch_size if batch_size is None else batch_size
        drop_remainder = options.drop_remainder or drop_remainder
        worker_count = options.worker_count if not worker_count else worker_count
        read_options = options.read_options if read_options is None else read_options

    chosen_source = data_source if data_source is not None else source
    effective_source: RandomAccessDataSource[ElementTree] | Sequence[ElementTree] = (
        chosen_source if chosen_source is not None else InMemoryDataSource([])
    )
    source_len = len(effective_source)
    sampler: Sampler = (
        IndexSampler(
            num_records=source_len,
            shard_options=resolved_sharding,
            shuffle=shuffle,
            num_epochs=num_epochs,
            seed=seed,
        )
        if source_len > 0
        else Sampler()
    )
    ops_list: list[TransformationSpec[ElementTree, ElementTree]] = list(transformations)
    if batch_size is not None:
        ops_list.append(
            BatchOperation(
                batch_size=batch_size,
                drop_remainder=drop_remainder,
                as_jax_array=as_jax_array,
            )
        )
    return DataLoader(
        data_source=effective_source,
        sampler=sampler,
        operations=ops_list,
        worker_count=worker_count,
        shard_options=resolved_sharding,
        read_options=read_options,
    )


def _validate_synthetic_batch_args_pure(
    num_records: int,
    batch_size: int,
    num_classes: int | None,
) -> Result[GrainDomainError, None]:
    """Validate ``synthetic_batch_loader`` parameters purely into ``Result[GrainDomainError, None]``.

    Args:
        num_records (int): Requested total synthetic record count (must be ``>= 0``).
        batch_size (int): Requested batch size (must be ``>= 1``).
        num_classes (int | None): Optional discrete class count (must be ``>= 1`` when provided).

    Returns:
        Result[GrainDomainError, None]: ``Ok(None)`` or ``Err(DataSourceConfigurationFault)``.
    """
    if isinstance(num_records, bool) or num_records < 0:
        return Err(
            DataSourceConfigurationFault(
                source_name="SyntheticBatchDataSource",
                detail=f"num_records must be a non-negative integer, got {num_records!r}.",
            )
        )
    if isinstance(batch_size, bool) or batch_size <= 0:
        return Err(
            DataSourceConfigurationFault(
                source_name="synthetic_batch_loader",
                detail=f"batch_size must be a positive integer, got {batch_size!r}.",
            )
        )
    if num_classes is not None and (isinstance(num_classes, bool) or num_classes <= 0):
        return Err(
            DataSourceConfigurationFault(
                source_name="SyntheticBatchDataSource",
                detail=f"num_classes must be a positive integer when specified, got {num_classes!r}.",
            )
        )
    return Ok(None)


class SyntheticBatchDataSource(InMemoryArrayDataSource[dict[str, JaxArray]]):
    """Deterministic PRNG-seeded ``InMemoryArrayDataSource`` holding ``{'inputs': ..., 'targets': ...}`` columns."""

    def __init__(
        self,
        num_records: int,
        input_shape: tuple[int, ...],
        *,
        num_classes: int | None = None,
        target_shape: tuple[int, ...] | None = None,
        seed: int = 0,
    ) -> None:
        """Initialize ``SyntheticBatchDataSource`` from ``zero_jax.random.PRNGKey(seed)``.

        Args:
            num_records (int): Total number of synthetic records ``N >= 0``.
            input_shape (tuple[int, ...]): Per-record input feature tensor shape ``(...)``.
            num_classes (int | None): Optional discrete label count for ``int32`` classification targets.
            target_shape (tuple[int, ...] | None): Optional per-record target tensor shape.
            seed (int): Deterministic integer PRNG seed.
        """
        raise_grain_boundary(_validate_synthetic_batch_args_pure(num_records, 1, num_classes))
        full_in_shape = (num_records, *input_shape)
        if num_records == 0:
            inputs = zero_jax.numpy.zeros(full_in_shape, dtype="float32")
            if num_classes is not None:
                tgt_tail = target_shape if target_shape is not None else ()
                targets = zero_jax.numpy.zeros((0, *tgt_tail), dtype="int32")
            else:
                tgt_tail = target_shape if target_shape is not None else input_shape
                targets = zero_jax.numpy.zeros((0, *tgt_tail), dtype="float32")
        else:
            root_key = zero_jax.random.PRNGKey(seed)
            keys = zero_jax.random.split(root_key, 2)
            k_in = keys[0]
            k_tgt = keys[1]
            inputs = zero_jax.random.normal(k_in, full_in_shape, dtype="float32")
            if num_classes is not None:
                tgt_tail = target_shape if target_shape is not None else ()
                targets = zero_jax.random.randint(k_tgt, (num_records, *tgt_tail), 0, num_classes, dtype="int32")
            else:
                tgt_tail = target_shape if target_shape is not None else input_shape
                targets = zero_jax.random.normal(k_tgt, (num_records, *tgt_tail), dtype="float32")
        super().__init__({"inputs": inputs, "targets": targets})


class SyntheticBatchLoader(DataLoader[dict[str, JaxArray]]):
    """Deterministic PRNG-seeded ``DataLoader`` yielding ``{'inputs': ndarray, 'targets': ndarray}`` batches."""


def synthetic_batch_loader(
    num_records: int,
    batch_size: int,
    input_shape: tuple[int, ...],
    *,
    num_classes: int | None = None,
    target_shape: tuple[int, ...] | None = None,
    seed: int = 0,
    shuffle: bool = False,
    drop_remainder: bool = True,
) -> SyntheticBatchLoader:
    """Construct a deterministic PRNG-backed ``SyntheticBatchLoader`` yielding ``{'inputs', 'targets'}`` batches.

    Args:
        num_records (int): Total synthetic dataset record count ``N >= 0``.
        batch_size (int): Positive mini-batch size ``B >= 1``.
        input_shape (tuple[int, ...]): Per-example input feature shape ``(...)``.
        num_classes (int | None): Optional discrete class count for ``int32`` classification targets.
        target_shape (tuple[int, ...] | None): Optional per-example target shape.
        seed (int): Deterministic PRNG seed for data generation and optional shuffling.
        shuffle (bool): Whether to deterministically shuffle record indices per epoch.
        drop_remainder (bool): Whether to drop trailing incomplete batches smaller than ``batch_size``.

    Returns:
        SyntheticBatchLoader: Configured ``SyntheticBatchLoader`` yielding ``dict[str, zero_jax.numpy.ndarray]``.
    """
    raise_grain_boundary(_validate_synthetic_batch_args_pure(num_records, batch_size, num_classes))
    source = SyntheticBatchDataSource(
        num_records=num_records,
        input_shape=input_shape,
        num_classes=num_classes,
        target_shape=target_shape,
        seed=seed,
    )
    sampler: Sampler = (
        IndexSampler(
            num_records=num_records,
            shard_options=NoSharding(),
            shuffle=shuffle,
            num_epochs=1,
            seed=seed,
        )
        if num_records > 0
        else Sampler()
    )
    batch_op: Operation[ElementTree, ElementTree] = BatchOperation(
        batch_size=batch_size,
        drop_remainder=drop_remainder,
        as_jax_array=True,
    )
    return SyntheticBatchLoader(
        data_source=source,
        sampler=sampler,
        operations=(batch_op,),
        worker_count=0,
        shard_options=NoSharding(),
    )


__all__ = [
    "DataLoader",
    "DataLoaderIterator",
    "PyGrainDatasetIterator",
    "SyntheticBatchDataSource",
    "SyntheticBatchLoader",
    "TransformationSpec",
    "_EagerDataLoaderIterator",
    "load",
    "normalize_operation",
    "synthetic_batch_loader",
]
