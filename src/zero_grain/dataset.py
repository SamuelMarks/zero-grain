"""MapDataset, IterDataset, and DatasetIterator abstractions backed by the closed DatasetStage ADT."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Generic, TypeAlias, Union, overload

import zero_chex
from ml_switcheroo_ir import (
    Err,
    Ok,
    PositiveInt,
    Result,
    is_non_bool_int,
)

from zero_grain._errors import (
    GrainDomainError,
    IndexOutOfBoundsFault,
    MixingWeightsFault,
)
from zero_grain._exceptions import raise_grain_boundary
from zero_grain._identifiers import (
    EpochCount,
    as_non_negative_int,
    parse_epoch_count,
    parse_positive_field,
)
from zero_grain._rng import _resolve_seed_int
from zero_grain._stages import (
    BatchStage,
    DatasetStage,
    MixStage,
    OpsStage,
    RepeatStage,
    ShuffleStage,
    SliceStage,
    SourceStage,
    evaluate_stage_at,
    extract_stage_filter_options,
    stage_cumulative_ops,
    stage_length,
    stage_needs_graph_evaluation,
)
from zero_grain._tree import spec_like
from zero_grain._types import (
    _ZERO_JAX_NUMPY_ADAPTER,
    ArrayProtocol,
    CheckpointStateDict,
    CompilerTensor,
    ElementTree,
    JaxArray,
    OptaxSchedule,
    RNGGeneratorProtocol,
    SeedSpec,
    SliceProtocol,
    T_co,
    T_out,
    WeightSpec,
    array_to_list,
)
from zero_grain.data_loader import (
    DataLoader,
    DataLoaderIterator,
    TransformationSpec,
    normalize_operation,
)
from zero_grain.data_sources import (
    InMemoryDataSource,
    RandomAccessDataSource,
    RangeDataSource,
)
from zero_grain.operations import (
    BatchOperation,
    FilterOperation,
    MapOperation,
    MapWithIndexOperation,
    Operation,
    RandomMapOperation,
)
from zero_grain.options import DatasetOptions, MultiprocessingOptions, ReadOptions
from zero_grain.samplers import IndexSampler, Sampler
from zero_grain.transforms import (
    FilterTransform,
    MapTransform,
    MapWithIndexTransform,
    RandomMapTransform,
)


class DatasetSelectionMap:
    """Selection map mapping global dataset indices across mixed or interleaved datasets.

    Attributes:
        args (tuple[ElementTree, ...]): Positional initialization arguments.
        kwargs (dict[str, ElementTree]): Keyword initialization arguments.
    """

    def __init__(
        self,
        *args: ElementTree,
        **kwargs: ElementTree,
    ) -> None:
        """Initialize ``DatasetSelectionMap``.

        Args:
            *args (ElementTree): Optional positional length or parent lengths.
            **kwargs (ElementTree): Optional keyword arguments (supports ``parent_lengths``).
        """
        self.args = args
        self.kwargs = kwargs
        kw_lengths = kwargs.get("parent_lengths")
        if isinstance(kw_lengths, (list, tuple)):
            self._parent_lengths: tuple[int, ...] = tuple(int(x) for x in kw_lengths if is_non_bool_int(x))
        elif len(args) == 1 and isinstance(args[0], (list, tuple)):
            self._parent_lengths = tuple(int(x) for x in args[0] if is_non_bool_int(x))
        elif len(args) >= 1 and all(is_non_bool_int(x) for x in args):
            self._parent_lengths = tuple(int(x) for x in args if is_non_bool_int(x))
        else:
            self._parent_lengths = ()
        if any(ln < 0 for ln in self._parent_lengths):
            raise_grain_boundary(
                Err(
                    MixingWeightsFault(
                        num_weights=0,
                        num_parents=len(self._parent_lengths),
                        detail="parent_lengths must be non-negative",
                    )
                )
            )
        self._mapping: list[tuple[int, int]] = self._build_interleaved_mapping(self._parent_lengths)

    @staticmethod
    def _build_interleaved_mapping(lengths: Sequence[int]) -> list[tuple[int, int]]:
        """Build a round-robin ``(parent_index, element_index)`` table across ``lengths``.

        Args:
            lengths (Sequence[int]): Sequence of parent dataset lengths.

        Returns:
            list[tuple[int, int]]: Ordered index mapping table.
        """
        if not lengths:
            return []
        if len(lengths) == 1:
            return [(0, i) for i in range(max(0, lengths[0]))]
        max_len = max(lengths)
        table: list[tuple[int, int]] = []
        for elem_idx in range(max_len):
            for parent_idx, p_len in enumerate(lengths):
                if elem_idx < p_len:
                    table.append((parent_idx, elem_idx))
        return table

    def length(self) -> int:
        """Return total mapped element count (``StageSelectionProtocol``).

        Returns:
            int: Length of the selection map.
        """
        return len(self._mapping)

    def select(self, index: int) -> tuple[int, int]:
        """Map global ``index`` to ``(dataset_index, dataset_element_index)`` (``StageSelectionProtocol``).

        Args:
            index (int): Global element index.

        Returns:
            tuple[int, int]: Pair of ``(dataset_index, element_index)``.
        """
        if not self._mapping:
            if index < 0:
                return raise_grain_boundary(
                    Err(
                        IndexOutOfBoundsFault(
                            container_name="DatasetSelectionMap",
                            index=index,
                            length=0,
                            message=f"DatasetSelectionMap index {index} out of range",
                        )
                    )
                )
            return (0, index)
        total = len(self._mapping)
        resolved = index + total if index < 0 else index
        if resolved < 0 or resolved >= total:
            return raise_grain_boundary(
                Err(
                    IndexOutOfBoundsFault(
                        container_name="DatasetSelectionMap",
                        index=resolved,
                        length=total,
                        message=f"DatasetSelectionMap index {resolved} out of range for length {total}",
                    )
                )
            )
        return self._mapping[resolved]

    def __len__(self) -> int:
        """Return the total number of mapped elements.

        Returns:
            int: Length of the selection map.
        """
        return self.length()

    def __getitem__(self, index: int) -> tuple[int, int]:
        """Map global ``index`` to ``(dataset_index, dataset_element_index)``.

        Args:
            index (int): Global element index.

        Returns:
            tuple[int, int]: Pair of ``(dataset_index, element_index)``.
        """
        return self.select(index)


WeightsInputSpec: TypeAlias = Union[
    Sequence[WeightSpec],
    Callable[[int], Sequence[Union[float, int, CompilerTensor, ArrayProtocol]]],
]


def extract_weight_float_result(
    raw_val: float | int | CompilerTensor | ArrayProtocol,
) -> Result[GrainDomainError, float]:
    """Purely validate finiteness and non-negativity of a weight scalar or tensor into ``Result``.

    Args:
        raw_val (float | int | CompilerTensor | ArrayProtocol): Weight scalar or tensor.

    Returns:
        Result[GrainDomainError, float]: ``Ok(weight_float)`` or ``Err(MixingWeightsFault)``.
    """
    if isinstance(raw_val, CompilerTensor):
        extracted = array_to_list(JaxArray(raw_val))
        scalar_val = extracted[0] if isinstance(extracted, list) and len(extracted) > 0 else extracted
        f_val = float(scalar_val) if isinstance(scalar_val, (int, float)) else 0.0
    elif isinstance(raw_val, ArrayProtocol):
        extracted = array_to_list(raw_val)
        scalar_val = extracted[0] if isinstance(extracted, list) and len(extracted) > 0 else extracted
        f_val = float(scalar_val) if isinstance(scalar_val, (int, float)) else 0.0
    else:
        f_val = float(raw_val)
    if not math.isfinite(f_val):
        return Err(
            MixingWeightsFault(
                num_weights=1,
                num_parents=1,
                detail=f"weight must be finite, got {f_val}",
            )
        )
    if f_val < 0.0:
        return Err(
            MixingWeightsFault(
                num_weights=1,
                num_parents=1,
                detail="weights must be non-negative",
            )
        )
    return Ok(f_val)


def _extract_weight_float(raw_val: float | int | CompilerTensor | ArrayProtocol) -> float:
    """Validate and convert a raw or scheduled weight value into a Python ``float``.

    Validates finiteness via ``zero_chex.assert_tree_all_finite`` and non-negativity
    via ``extract_weight_float_result`` + ``zero_chex.assert_scalar_non_negative``.

    Args:
        raw_val (float | int | CompilerTensor | ArrayProtocol): Weight scalar or tensor.

    Returns:
        float: Validated non-negative finite weight float.
    """
    chex_val: float | int | CompilerTensor | JaxArray = (
        _ZERO_JAX_NUMPY_ADAPTER.asarray(raw_val) if isinstance(raw_val, ArrayProtocol) else raw_val
    )
    zero_chex.assert_tree_all_finite(chex_val, exception_type=ValueError)
    f_val = raise_grain_boundary(extract_weight_float_result(raw_val))
    zero_chex.assert_scalar_non_negative(
        f_val,
        custom_message="weights must be non-negative",
        exception_type=ValueError,
    )
    return f_val


def evaluate_weights_at_step_result(
    weights_spec: WeightsInputSpec | ElementTree | None,
    step: int,
    num_parents: int,
    *,
    strict_length: bool = True,
) -> Result[GrainDomainError, tuple[float, ...]]:
    """Purely evaluate static or scheduled mixing weights at ``step`` into ``Result``.

    Args:
        weights_spec (WeightsInputSpec | ElementTree | None): Static weights, schedules, or callable.
        step (int): Dataset step index.
        num_parents (int): Expected number of parent datasets.
        strict_length (bool): Whether mismatched ``len(weights) != num_parents`` returns ``Err``.

    Returns:
        Result[GrainDomainError, tuple[float, ...]]:
            ``Ok`` normalized weight tuple summing to ``1.0`` (or ``()``), or ``Err(MixingWeightsFault)``.
    """
    if weights_spec is None:
        return Ok(tuple(1.0 / num_parents for _ in range(num_parents)) if num_parents > 0 else ())
    raw_items: list[float | int | CompilerTensor | ArrayProtocol] = []
    if callable(weights_spec):
        seq_res = weights_spec(step)
        raw_items = list(seq_res)
    elif isinstance(weights_spec, (list, tuple)):
        for item in weights_spec:
            if callable(item):
                sched_fn: OptaxSchedule = item
                raw_items.append(sched_fn(step))
            elif isinstance(item, (int, float, ArrayProtocol)):
                raw_items.append(item)
    if not raw_items:
        return Ok(tuple(1.0 / num_parents for _ in range(num_parents)) if num_parents > 0 else ())
    if num_parents > 0 and len(raw_items) != num_parents:
        if strict_length:
            return Err(
                MixingWeightsFault(
                    num_weights=len(raw_items),
                    num_parents=num_parents,
                    detail=f"weights length {len(raw_items)} must match parent_lengths length {num_parents}",
                )
            )
        return Ok(tuple(1.0 / num_parents for _ in range(num_parents)))
    floats: list[float] = []
    for item_val in raw_items:
        w_res = extract_weight_float_result(item_val)
        if isinstance(w_res, Err):
            return w_res
        floats.append(w_res.value)
    weight_sum = sum(floats)
    if weight_sum <= 0.0:
        return Err(
            MixingWeightsFault(
                num_weights=len(floats),
                num_parents=num_parents,
                detail="sum of weights must be positive",
            )
        )
    return Ok(tuple(w / weight_sum for w in floats))


def _evaluate_weights_at_step(
    weights_spec: WeightsInputSpec | ElementTree | None,
    step: int,
    num_parents: int,
    *,
    strict_length: bool = True,
) -> tuple[float, ...]:
    """Evaluate static or scheduled mixing weights at ``step``.

    Args:
        weights_spec (WeightsInputSpec | ElementTree | None): Static weights, schedules, or callable.
        step (int): Dataset step index.
        num_parents (int): Expected number of parent datasets.
        strict_length (bool): Whether to raise ``ValueError`` if ``len(weights) != num_parents``.

    Returns:
        tuple[float, ...]: Normalized weights summing to 1.0 at ``step``.
    """
    return raise_grain_boundary(
        evaluate_weights_at_step_result(
            weights_spec,
            step=step,
            num_parents=num_parents,
            strict_length=strict_length,
        )
    )


class SelectionWithReplacementMap(DatasetSelectionMap):
    """Selection map sampling across multiple parent datasets with replacement according to static or scheduled weights.

    Attributes:
        weights (tuple[float, ...]): Normalized initial step-0 parent weights.
    """

    def __init__(
        self,
        *args: ElementTree,
        **kwargs: ElementTree | WeightsInputSpec,
    ) -> None:
        """Initialize ``SelectionWithReplacementMap``.

        Args:
            *args (ElementTree): Optional positional parent lengths or weights.
            **kwargs (ElementTree | WeightsInputSpec): Optional keyword arguments (``parent_lengths``, ``weights``, ``total_size``).
        """
        base_kwargs: dict[str, ElementTree] = {}
        raw_pl = kwargs.get("parent_lengths")
        if isinstance(raw_pl, (list, tuple)):
            base_kwargs["parent_lengths"] = [int(x) for x in raw_pl if is_non_bool_int(x)]
        super().__init__(*args, **base_kwargs)
        raw_weights = kwargs.get("weights")
        self._weights_spec: WeightsInputSpec | ElementTree | None = raw_weights
        num_parents = len(self._parent_lengths)
        if raw_weights is not None or num_parents > 0:
            self.weights: tuple[float, ...] = _evaluate_weights_at_step(raw_weights, 0, num_parents)
        else:
            self.weights = ()

        raw_total = kwargs.get("total_size")
        if is_non_bool_int(raw_total):
            total_size = max(0, int(raw_total))
        else:
            total_size = sum(max(0, ln) for ln in self._parent_lengths)

        self._mapping = self._build_weighted_replacement_mapping(
            self._parent_lengths,
            raw_weights if raw_weights is not None else self.weights,
            total_size,
        )

    @staticmethod
    def _build_weighted_replacement_mapping(
        lengths: Sequence[int],
        weights: WeightsInputSpec | Sequence[float] | ElementTree | None,
        total_size: int,
    ) -> list[tuple[int, int]]:
        """Construct a deterministic Deficit-Round-Robin schedule with replacement across ``lengths``.

        Evaluates any curriculum schedules at each step ``step_idx`` to shift sampling proportions.

        Args:
            lengths (Sequence[int]): Parent dataset lengths.
            weights (WeightsInputSpec | Sequence[float] | ElementTree | None): Static or scheduled parent weights.
            total_size (int): Total number of elements to schedule.

        Returns:
            list[tuple[int, int]]: Sequence of ``(parent_index, element_index)`` pairs.
        """
        if not lengths or total_size <= 0:
            return []
        num_parents = len(lengths)
        counts = [0 for _ in range(num_parents)]
        deficits = [0.0 for _ in range(num_parents)]
        schedule: list[tuple[int, int]] = []
        for step_idx in range(total_size):
            step_weights = _evaluate_weights_at_step(
                weights,
                step_idx,
                num_parents,
                strict_length=False,
            )
            norm_weights = list(step_weights)
            best_parent = 0
            best_score = -math.inf
            for p_idx in range(num_parents):
                if lengths[p_idx] <= 0:
                    continue
                deficits[p_idx] += norm_weights[p_idx]
                if deficits[p_idx] > best_score:
                    best_score = deficits[p_idx]
                    best_parent = p_idx
            if lengths[best_parent] <= 0:
                break
            deficits[best_parent] -= 1.0
            elem_idx = counts[best_parent] % lengths[best_parent]
            counts[best_parent] += 1
            schedule.append((best_parent, elem_idx))
        return schedule


class _BoundMapDatasetSourceMethod:
    """Callable classmethod wrapper for ``MapDataset.source``."""

    def __init__(self, owner: type[MapDataset[ElementTree]]) -> None:
        """Initialize ``_BoundMapDatasetSourceMethod``.

        Args:
            owner (type[MapDataset[ElementTree]]): ``MapDataset`` class or subclass.
        """
        self._owner = owner

    def __call__(
        self,
        source: RandomAccessDataSource[T_co] | Sequence[T_co],
    ) -> MapDataset[T_co]:
        """Create a ``MapDataset`` wrapping ``source``.

        Args:
            source (RandomAccessDataSource[T_co] | Sequence[T_co]): Backing data source or sequence.

        Returns:
            MapDataset[T_co]: Source-backed ``MapDataset``.
        """
        if self._owner is FilterDataset:
            return FilterDataset(source)
        if self._owner is BatchDataset:
            return BatchDataset(source)
        return MapDataset(source)


class _MapDatasetSourceDescriptor:
    """Dual class/instance descriptor providing ``MapDataset.source(src)`` and ``instance.source``."""

    @overload
    def __get__(
        self,
        instance: None,
        owner: type[MapDataset[ElementTree]],
    ) -> _BoundMapDatasetSourceMethod:
        """Return the bound classmethod when accessed on the ``MapDataset`` class.

        Args:
            instance (None): None when accessed on the class.
            owner (type[MapDataset[ElementTree]]): Owning ``MapDataset`` class.

        Returns:
            _BoundMapDatasetSourceMethod: Callable classmethod constructing a ``MapDataset``.
        """

    @overload
    def __get__(
        self,
        instance: MapDataset[ElementTree],
        owner: type[MapDataset[ElementTree]] | None = None,
    ) -> RandomAccessDataSource[ElementTree] | Sequence[ElementTree]:
        """Return the backing data source when accessed on a ``MapDataset`` instance.

        Args:
            instance (MapDataset[ElementTree]): ``MapDataset`` instance.
            owner (type[MapDataset[ElementTree]] | None): Owning class.

        Returns:
            RandomAccessDataSource[ElementTree] | Sequence[ElementTree]: Instance data source.
        """

    def __get__(
        self,
        instance: MapDataset[ElementTree] | None,
        owner: type[MapDataset[ElementTree]] | None = None,
    ) -> _BoundMapDatasetSourceMethod | RandomAccessDataSource[ElementTree] | Sequence[ElementTree]:
        """Dispatch between ``MapDataset.source(...)`` and ``instance.source``.

        Args:
            instance (MapDataset[ElementTree] | None): ``MapDataset`` instance or None.
            owner (type[MapDataset[ElementTree]] | None): Owning ``MapDataset`` class.

        Returns:
            _BoundMapDatasetSourceMethod | RandomAccessDataSource[ElementTree] | Sequence[ElementTree]:
                Bound classmethod or instance data source.
        """
        if instance is None:
            resolved_owner: type[MapDataset[ElementTree]] = owner if owner is not None else MapDataset
            return _BoundMapDatasetSourceMethod(resolved_owner)
        return instance._backing_source

    def __set__(
        self,
        instance: MapDataset[ElementTree],
        value: RandomAccessDataSource[ElementTree] | Sequence[ElementTree],
    ) -> None:
        """Store the backing data source on ``instance``.

        Args:
            instance (MapDataset[ElementTree]): Target ``MapDataset`` instance.
            value (RandomAccessDataSource[ElementTree] | Sequence[ElementTree]): Backing data source.
        """
        instance._backing_source = value


class MapDataset(Generic[T_co]):
    """Random-access dataset supporting lazy functional transformations over a closed ``DatasetStage`` ADT.

    Attributes:
        parents (tuple[MapDataset[ElementTree], ...]): Immediate parent ``MapDataset`` instances.
        operations (tuple[Operation[ElementTree, ElementTree], ...]): Cumulative operation chain up to this stage.
        source (_MapDatasetSourceDescriptor): Descriptor supporting ``MapDataset.source(...)`` and ``ds.source``.
    """

    _backing_source: RandomAccessDataSource[ElementTree] | Sequence[ElementTree]

    def __init__(
        self,
        parents: (
            MapDataset[ElementTree] | RandomAccessDataSource[T_co] | Sequence[T_co] | Sequence[MapDataset[ElementTree]]
        ) = (),
        selection_map: DatasetSelectionMap | None = None,
        *,
        _stage: DatasetStage | None = None,
        _seed: int | None = None,
        _shuffled: bool = False,
        _slice_range: range | None = None,
        _num_epochs: int | None = 1,
    ) -> None:
        """Initialize ``MapDataset``.

        Args:
            parents (MapDataset[ElementTree] | RandomAccessDataSource[T_co] | Sequence[T_co] | Sequence[MapDataset[ElementTree]]):
                Parent dataset(s) or underlying data source.
            selection_map (DatasetSelectionMap | None): Optional multi-parent index selection map.
            _stage (DatasetStage | None): Optional pre-constructed closed ``DatasetStage`` ADT witness.
            _seed (int | None): Internal flat-lowering seed metadata.
            _shuffled (bool): Internal flat-lowering shuffle flag.
            _slice_range (range | None): Internal flat-lowering source slice range.
            _num_epochs (int | None): Internal flat-lowering cumulative epoch count.
        """
        self._seed: int | None = _seed
        self._shuffled: bool = _shuffled
        self._slice_range: range | None = _slice_range
        self._num_epochs: int | None = _num_epochs
        self._selection_map: DatasetSelectionMap | None = selection_map

        if isinstance(parents, MapDataset):
            self.parents: tuple[MapDataset[ElementTree], ...] = (parents,)
            self._backing_source = parents._backing_source
            if _seed is None:
                self._seed = parents._seed
            if not _shuffled:
                self._shuffled = parents._shuffled
            if _slice_range is None:
                self._slice_range = parents._slice_range
            if _num_epochs == 1 and parents._num_epochs is not None:
                self._num_epochs = parents._num_epochs
            default_stage: DatasetStage = OpsStage(
                parent=parents.stage,
                local_ops=(),
                cumulative_ops=parents.operations,
                seed=self._seed,
            )
        elif isinstance(parents, RandomAccessDataSource):
            self.parents = ()
            self._backing_source = parents
            epochs_val = raise_grain_boundary(
                parse_epoch_count(self._num_epochs if self._num_epochs is not None else 1)
            )
            default_stage = SourceStage(source=parents, num_epochs=epochs_val, slice_range=self._slice_range)
        elif len(parents) > 0 and isinstance(parents[0], MapDataset):
            parent_tuple = tuple(p for p in parents if isinstance(p, MapDataset))
            self.parents = parent_tuple
            first_parent = parent_tuple[0]
            self._backing_source = first_parent._backing_source
            if len(parent_tuple) > 1 or selection_map is not None:
                resolved_sel = (
                    selection_map
                    if selection_map is not None
                    else DatasetSelectionMap(parent_lengths=[len(p) for p in parent_tuple])
                )
                self._selection_map = resolved_sel
                default_stage = MixStage(
                    parents=tuple(p.stage for p in parent_tuple),
                    selection_map=resolved_sel,
                )
            else:
                self._seed = first_parent._seed
                self._shuffled = first_parent._shuffled
                self._slice_range = first_parent._slice_range
                self._num_epochs = first_parent._num_epochs
                default_stage = OpsStage(
                    parent=first_parent.stage,
                    local_ops=(),
                    cumulative_ops=first_parent.operations,
                    seed=self._seed,
                )
        else:
            self.parents = ()
            seq_items: list[T_co] = [item for item in parents if not isinstance(item, MapDataset)]
            in_mem_src: RandomAccessDataSource[ElementTree] = InMemoryDataSource(seq_items)
            self._backing_source = in_mem_src
            epochs_val = raise_grain_boundary(
                parse_epoch_count(self._num_epochs if self._num_epochs is not None else 1)
            )
            default_stage = SourceStage(source=in_mem_src, num_epochs=epochs_val, slice_range=self._slice_range)

        self._stage: DatasetStage = _stage if _stage is not None else default_stage
        self.operations: tuple[Operation[ElementTree, ElementTree], ...] = stage_cumulative_ops(self._stage)

    @property
    def stage(self) -> DatasetStage:
        """Return the closed algebraic ``DatasetStage`` witness representing this dataset node.

        Returns:
            DatasetStage: Immutable stage sum-type node.
        """
        return self._stage

    def _derive_stage(
        self,
        new_stage: DatasetStage,
        *,
        seed: int | None = None,
        shuffled: bool | None = None,
        slice_range: range | None = None,
        num_epochs: int | None = None,
    ) -> MapDataset[T_out]:
        """Construct a derived child ``MapDataset`` wrapping ``new_stage``.

        Args:
            new_stage (DatasetStage): Child algebraic ``DatasetStage`` witness.
            seed (int | None): Optional updated RNG seed.
            shuffled (bool | None): Optional updated shuffle flag.
            slice_range (range | None): Optional updated collapsed source slice range.
            num_epochs (int | None): Optional updated cumulative epoch count.

        Returns:
            MapDataset[T_out]: Derived child ``MapDataset``.
        """
        child: MapDataset[T_out] = MapDataset(
            self,
            _stage=new_stage,
            _seed=seed if seed is not None else self._seed,
            _shuffled=shuffled if shuffled is not None else self._shuffled,
            _slice_range=slice_range if slice_range is not None else self._slice_range,
            _num_epochs=num_epochs if num_epochs is not None else self._num_epochs,
        )
        return child

    @classmethod
    def range(
        cls,
        start: int,
        stop: int | None = None,
        step: int = 1,
    ) -> MapDataset[int]:
        """Create a ``MapDataset`` yielding integers from ``range(start, stop, step)``.

        Args:
            start (int): Start value (or stop value if ``stop`` is None).
            stop (int | None): Exclusive stop value.
            step (int): Step increment.

        Returns:
            MapDataset[int]: Range-backed ``MapDataset``.
        """
        if stop is None:
            actual_start = 0
            actual_stop = start
        else:
            actual_start = start
            actual_stop = stop
        return MapDataset(RangeDataSource(actual_start, actual_stop, step))

    @classmethod
    def source_dataset(
        cls,
        source: RandomAccessDataSource[T_co] | Sequence[T_co],
    ) -> MapDataset[T_co]:
        """Create a ``MapDataset`` wrapping ``source``.

        Args:
            source (RandomAccessDataSource[T_co] | Sequence[T_co]): Backing data source.

        Returns:
            MapDataset[T_co]: Source-backed ``MapDataset``.
        """
        return cls(source)

    source: _MapDatasetSourceDescriptor = _MapDatasetSourceDescriptor()

    @classmethod
    def mix(
        cls,
        datasets: Sequence[MapDataset[T_co]],
        weights: WeightsInputSpec | None = None,
    ) -> MixedMapDataset[T_co]:
        """Mix multiple ``MapDataset`` instances deterministically according to static or scheduled ``weights``.

        Args:
            datasets (Sequence[MapDataset[T_co]]): Sequence of parent ``MapDataset`` objects.
            weights (WeightsInputSpec | None): Optional sampling weights or schedules per dataset.

        Returns:
            MixedMapDataset[T_co]: Mixed ``MapDataset``.
        """
        return MixedMapDataset(datasets, weights=weights)

    @classmethod
    def select_from_datasets(
        cls,
        datasets: Sequence[MapDataset[T_co]],
        selection_map: DatasetSelectionMap,
    ) -> MapDataset[T_co]:
        """Select elements across ``datasets`` according to ``selection_map``.

        Args:
            datasets (Sequence[MapDataset[T_co]]): Sequence of parent ``MapDataset`` objects.
            selection_map (DatasetSelectionMap): Index mapping from global index to ``(dataset_idx, elem_idx)``.

        Returns:
            MapDataset[T_co]: Combined ``MapDataset`` indexed via ``selection_map``.
        """
        if not datasets:
            return cls()
        return cls(datasets, selection_map=selection_map)

    def _base_len(self) -> int:
        """Return the single-epoch length after applying any active slice.

        Returns:
            int: Single-epoch element count.
        """
        if self._slice_range is not None:
            return len(self._slice_range)
        return len(self._backing_source)

    def __len__(self) -> int:
        """Return the number of elements in the dataset at this pipeline stage.

        Returns:
            int: Dataset length.
        """
        return int(stage_length(self._stage))

    def _get_item_with_epoch(self, index: int, epoch_offset: int = 0) -> ElementTree:
        """Evaluate the element at ``index`` propagating ``epoch_offset`` for repeated shuffles.

        Args:
            index (int): Non-negative logical index in ``[0, len(self))``.
            epoch_offset (int): Upstream repeat epoch index.

        Returns:
            ElementTree: Evaluated element (or ``None`` if filtered out).
        """
        return raise_grain_boundary(evaluate_stage_at(self._stage, index=index, epoch_offset=epoch_offset))

    @overload
    def __getitem__(self, index: int) -> ElementTree:
        """Return the transformed element at integer ``index``.

        Args:
            index (int): Zero-based element index.

        Returns:
            ElementTree: Transformed element at ``index``.
        """

    @overload
    def __getitem__(self, index: SliceProtocol) -> MapDataset[T_co]:
        """Return a sliced ``MapDataset`` for ``index``.

        Args:
            index (SliceProtocol): Python slice object.

        Returns:
            MapDataset[T_co]: Sliced ``MapDataset``.
        """

    def __getitem__(self, index: int | SliceProtocol) -> ElementTree | MapDataset[T_co]:
        """Return the transformed element at ``index`` or a sliced ``MapDataset``.

        Args:
            index (int | SliceProtocol): Zero-based element index or slice object.

        Returns:
            ElementTree | MapDataset[T_co]: Transformed element at ``index`` or sliced ``MapDataset``.
        """
        if isinstance(index, SliceProtocol):
            return self.slice(index)
        total = len(self)
        resolved = index + total if index < 0 else index
        if resolved < 0 or resolved >= total:
            return raise_grain_boundary(
                Err(
                    IndexOutOfBoundsFault(
                        container_name="MapDataset",
                        index=resolved,
                        length=total,
                        message=f"MapDataset index {resolved} out of range for length {total}",
                    )
                )
            )
        return self._get_item_with_epoch(resolved, epoch_offset=0)

    def __iter__(self) -> DatasetIterator[T_co]:
        """Return an iterator over the dataset elements.

        Returns:
            DatasetIterator[T_co]: Iterator over this dataset.
        """
        return iter(self.to_iter_dataset())

    def seed(self, seed: SeedSpec) -> MapDataset[T_co]:
        """Return a child ``MapDataset`` configured with default RNG ``seed``.

        Args:
            seed (SeedSpec): Integer seed, ``zero_jax.random.PRNGKey``, ``Rngs``, or ``RngStream``.

        Returns:
            MapDataset[T_co]: Dataset with updated seed.
        """
        resolved = _resolve_seed_int(seed)
        return self._derive_stage(
            OpsStage(
                parent=self._stage,
                local_ops=(),
                cumulative_ops=self.operations,
                seed=resolved,
            ),
            seed=resolved,
        )

    def shuffle(self, seed: SeedSpec | None = None) -> MapDataset[T_co]:
        """Return a shuffled view of the dataset.

        Args:
            seed (SeedSpec | None): Optional shuffle seed, ``PRNGKey``, ``Rngs``, or ``RngStream``.

        Returns:
            MapDataset[T_co]: Shuffled dataset.
        """
        resolved = _resolve_seed_int(seed) if seed is not None else self._seed
        return self._derive_stage(
            ShuffleStage(parent=self._stage, shuffle_seed=resolved),
            shuffled=True,
            seed=resolved,
        )

    def map(
        self,
        transform: (
            Callable[[ElementTree], ElementTree]
            | MapTransform[ElementTree, ElementTree]
            | Operation[ElementTree, ElementTree]
        ),
    ) -> MapDataset[T_out]:
        """Apply a map transformation to each element.

        Args:
            transform (Callable[[ElementTree], ElementTree] | MapTransform[ElementTree, ElementTree] | Operation[ElementTree, ElementTree]):
                Map transform or callable.

        Returns:
            MapDataset[T_out]: Transformed ``MapDataset``.
        """
        op: Operation[ElementTree, ElementTree] = (
            transform if isinstance(transform, Operation) else MapOperation(transform)
        )
        cum_ops = (*self.operations, op)
        return self._derive_stage(
            OpsStage(
                parent=self._stage,
                local_ops=(op,),
                cumulative_ops=cum_ops,
                seed=self._seed,
            )
        )

    def map_with_index(
        self,
        transform: (
            Callable[[int, ElementTree], ElementTree]
            | MapWithIndexTransform[ElementTree, ElementTree]
            | MapWithIndexOperation[ElementTree, ElementTree]
        ),
    ) -> MapDataset[T_out]:
        """Apply an index-aware map transformation to each element.

        Args:
            transform (Callable[[int, ElementTree], ElementTree] | MapWithIndexTransform[ElementTree, ElementTree] | MapWithIndexOperation[ElementTree, ElementTree]):
                Index-aware transform or callable.

        Returns:
            MapDataset[T_out]: Transformed ``MapDataset``.
        """
        op: Operation[ElementTree, ElementTree] = (
            transform if isinstance(transform, Operation) else MapWithIndexOperation(transform)
        )
        cum_ops = (*self.operations, op)
        return self._derive_stage(
            OpsStage(
                parent=self._stage,
                local_ops=(op,),
                cumulative_ops=cum_ops,
                seed=self._seed,
            )
        )

    def random_map(
        self,
        transform: (
            Callable[[ElementTree, RNGGeneratorProtocol], ElementTree]
            | RandomMapTransform[ElementTree, ElementTree]
            | RandomMapOperation[ElementTree, ElementTree]
        ),
        seed: SeedSpec | None = None,
    ) -> MapDataset[T_out]:
        """Apply a stochastic transformation to each element.

        Args:
            transform (Callable[[ElementTree, RNGGeneratorProtocol], ElementTree] | RandomMapTransform[ElementTree, ElementTree] | RandomMapOperation[ElementTree, ElementTree]):
                Random map transform or callable.
            seed (SeedSpec | None): Optional seed, ``PRNGKey``, ``Rngs``, or ``RngStream`` override.

        Returns:
            MapDataset[T_out]: Transformed ``MapDataset``.
        """
        op: Operation[ElementTree, ElementTree] = (
            transform if isinstance(transform, Operation) else RandomMapOperation(transform)
        )
        resolved = _resolve_seed_int(seed) if seed is not None else self._seed
        cum_ops = (*self.operations, op)
        return self._derive_stage(
            OpsStage(
                parent=self._stage,
                local_ops=(op,),
                cumulative_ops=cum_ops,
                seed=resolved,
            ),
            seed=resolved,
        )

    def filter(
        self,
        transform: (Callable[[ElementTree], bool] | FilterTransform[ElementTree] | FilterOperation[ElementTree]),
        *,
        dataset_options: DatasetOptions | None = None,
    ) -> FilterDataset[T_co]:
        """Filter elements matching ``transform``.

        Args:
            transform (Callable[[ElementTree], bool] | FilterTransform[ElementTree] | FilterOperation[ElementTree]):
                Predicate callable, ``FilterTransform``, or ``FilterOperation``.
            dataset_options (DatasetOptions | None):
                Optional ``DatasetOptions`` configuring filter drop threshold warnings and errors.

        Returns:
            FilterDataset[T_co]: Filtered dataset.
        """
        op: Operation[ElementTree, ElementTree] = (
            transform
            if isinstance(transform, Operation)
            else FilterOperation(transform, dataset_options=dataset_options)
        )
        cum_ops = (*self.operations, op)
        filt_stage = OpsStage(
            parent=self._stage,
            local_ops=(op,),
            cumulative_ops=cum_ops,
            seed=self._seed,
            dataset_options=dataset_options,
        )
        child: FilterDataset[T_co] = FilterDataset(
            self,
            dataset_options=dataset_options,
            _stage=filt_stage,
        )
        return child

    def batch(
        self,
        batch_size: int,
        drop_remainder: bool = False,
        batch_fn: Callable[[Sequence[ElementTree]], ElementTree] | None = None,
        *,
        as_jax_array: bool = False,
    ) -> BatchDataset[T_out]:
        """Batch consecutive elements into groups of ``batch_size``.

        Args:
            batch_size (int): Number of elements per batch.
            drop_remainder (bool): Whether to drop incomplete final batches.
            batch_fn (Callable[[Sequence[ElementTree]], ElementTree] | None): Custom collation function.
            as_jax_array (bool): Whether to stack leaves directly into ``zero_jax.numpy.ndarray`` tensors.

        Returns:
            BatchDataset[T_out]: Batched dataset.
        """
        op: BatchOperation[ElementTree] = BatchOperation(
            batch_size=batch_size,
            drop_remainder=drop_remainder,
            batch_fn=batch_fn,
            as_jax_array=as_jax_array,
        )
        child: BatchDataset[T_out] = BatchDataset(
            self,
            batch_size=batch_size,
            drop_remainder=drop_remainder,
            batch_op=op,
        )
        return child

    def slice(self, sl: SliceProtocol) -> MapDataset[T_co]:
        """Return a lazily sliced view of the dataset.

        Args:
            sl (SliceProtocol): Python slice object.

        Returns:
            MapDataset[T_co]: Sliced ``MapDataset``.
        """
        parent_len = len(self)
        start, stop, step = sl.indices(parent_len)
        step_range = range(start, stop, step)
        if (
            not _needs_graph_evaluation(self)
            and (self._num_epochs is None or self._num_epochs == 1)
            and not self._shuffled
        ):
            current_range = self._slice_range if self._slice_range is not None else range(len(self._backing_source))
            s0, s1, s2 = sl.indices(len(current_range))
            new_source_range: range | None = current_range[s0:s1:s2]
        else:
            new_source_range = self._slice_range
        return self._derive_stage(
            SliceStage(
                parent=self._stage,
                step_slice=step_range,
                collapsed_source_range=new_source_range,
            ),
            slice_range=new_source_range,
        )

    def repeat(
        self,
        num_epochs: int | None = None,
        *,
        reassemble_every_epoch: bool = True,
    ) -> MapDataset[T_co]:
        """Repeat the dataset lazily for ``num_epochs`` epochs.

        Args:
            num_epochs (int | None): Number of epochs to repeat (defaults to 1 if None).
            reassemble_every_epoch (bool): Whether to re-seed upstream shuffles each epoch.

        Returns:
            MapDataset[T_co]: Repeated ``MapDataset``.
        """
        raw_epochs = num_epochs if num_epochs is not None else 1
        validated_epochs: EpochCount = raise_grain_boundary(parse_epoch_count(raw_epochs))
        current_epochs = self._num_epochs if self._num_epochs is not None else 1
        return self._derive_stage(
            RepeatStage(
                parent=self._stage,
                step_epochs=validated_epochs,
                reassemble_every_epoch=reassemble_every_epoch,
            ),
            num_epochs=current_epochs * int(validated_epochs),
        )

    def to_iter_dataset(
        self,
        read_options: ReadOptions | None = None,
        *,
        allow_nones: bool = False,
    ) -> IterDataset[T_co]:
        """Convert this ``MapDataset`` into an ``IterDataset``.

        Args:
            read_options (ReadOptions | None): Optional reading options.
            allow_nones (bool): Whether to yield ``None`` values produced by filter stages.

        Returns:
            IterDataset[T_co]: Iterable dataset wrapper.
        """
        return IterDataset(self, read_options=read_options, allow_nones=allow_nones)

    def mp_prefetch(
        self,
        options: MultiprocessingOptions | None = None,
        *,
        worker_init_fn: Callable[[int, int], None] | None = None,
        sequential_slice: bool = False,
    ) -> IterDataset[T_co]:
        """Convert this ``MapDataset`` to a multiprocessing-prefetched ``IterDataset``.

        Args:
            options (MultiprocessingOptions | None): Multiprocessing worker and buffer options.
            worker_init_fn (Callable[[int, int], None] | None): Optional worker initialization callback.
            sequential_slice (bool): Whether workers read sequential slices.

        Returns:
            IterDataset[T_co]: Prefetched ``IterDataset``.
        """
        resolved_opts = options if options is not None else MultiprocessingOptions()
        return IterDataset(
            self,
            multiprocessing_options=resolved_opts,
            worker_init_fn=worker_init_fn,
            sequential_slice=sequential_slice,
        )


class FilterDataset(MapDataset[T_co]):
    """``MapDataset`` subclass representing a filtered dataset stage.

    Attributes:
        dataset_options (DatasetOptions | None): Optional filter ratio warning/error threshold options.
    """

    def __init__(
        self,
        parents: (
            MapDataset[ElementTree] | RandomAccessDataSource[T_co] | Sequence[T_co] | Sequence[MapDataset[ElementTree]]
        ) = (),
        *,
        dataset_options: DatasetOptions | None = None,
        _stage: DatasetStage | None = None,
    ) -> None:
        """Initialize ``FilterDataset``.

        Args:
            parents (MapDataset[ElementTree] | RandomAccessDataSource[T_co] | Sequence[T_co] | Sequence[MapDataset[ElementTree]]):
                Parent dataset or data source.
            dataset_options (DatasetOptions | None):
                Optional ``DatasetOptions`` configuring filter drop threshold warnings and errors.
            _stage (DatasetStage | None): Optional pre-constructed ``OpsStage`` filter witness.
        """
        super().__init__(parents, _stage=_stage)
        self.dataset_options = dataset_options


class BatchDataset(MapDataset[T_co]):
    """``MapDataset`` subclass representing a batched dataset stage.

    Attributes:
        batch_size (int): Number of elements per batch.
        drop_remainder (bool): Whether incomplete final batches are dropped.
    """

    def __init__(
        self,
        parents: (
            MapDataset[ElementTree] | RandomAccessDataSource[T_co] | Sequence[T_co] | Sequence[MapDataset[ElementTree]]
        ) = (),
        *,
        batch_size: int = 1,
        drop_remainder: bool = False,
        batch_op: BatchOperation[ElementTree] | None = None,
    ) -> None:
        """Initialize ``BatchDataset``.

        Args:
            parents (MapDataset[ElementTree] | RandomAccessDataSource[T_co] | Sequence[T_co] | Sequence[MapDataset[ElementTree]]):
                Parent dataset or data source.
            batch_size (int): Number of elements per batch.
            drop_remainder (bool): Whether to drop incomplete final batches.
            batch_op (BatchOperation[ElementTree] | None): Batch operation instance.
        """
        validated_bs: PositiveInt = raise_grain_boundary(parse_positive_field("batch_size", batch_size))
        resolved_op: BatchOperation[ElementTree] = (
            batch_op if batch_op is not None else BatchOperation(int(validated_bs), drop_remainder)
        )
        super().__init__(parents)
        parent_stage: DatasetStage | None = self.parents[0].stage if self.parents else None
        parent_ops = self.parents[0].operations if self.parents else ()
        fb_len = as_non_negative_int(max(0, self._base_len()))
        b_stage = BatchStage(
            parent=parent_stage,
            fallback_base_len=fb_len,
            cumulative_ops=(*parent_ops, resolved_op),
            batch_size=validated_bs,
            drop_remainder=drop_remainder,
            batch_op=resolved_op,
        )
        self._stage = b_stage
        self.operations = b_stage.cumulative_ops
        self.batch_size = int(validated_bs)
        self.drop_remainder = drop_remainder
        self._batch_op: BatchOperation[ElementTree] = resolved_op
        self._compacted_cache: dict[int, list[ElementTree]] = {}

    def __len__(self) -> int:
        """Return the number of batches in the dataset.

        Returns:
            int: Total batch count.
        """
        return int(stage_length(self._stage, batch_cache=self._compacted_cache))

    def _get_item_with_epoch(self, index: int, epoch_offset: int = 0) -> ElementTree:
        """Evaluate the collated batch at ``index`` with ``epoch_offset``.

        Args:
            index (int): Non-negative batch index in ``[0, len(self))``.
            epoch_offset (int): Upstream repeat epoch offset.

        Returns:
            ElementTree: Collated batch at ``index``.
        """
        return raise_grain_boundary(
            evaluate_stage_at(
                self._stage,
                index=index,
                epoch_offset=epoch_offset,
                batch_cache=self._compacted_cache,
            )
        )

    @overload
    def __getitem__(self, index: int) -> ElementTree:
        """Return the collated batch at integer ``index``.

        Args:
            index (int): Batch index.

        Returns:
            ElementTree: Collated batch at ``index``.
        """

    @overload
    def __getitem__(self, index: SliceProtocol) -> MapDataset[T_co]:
        """Return a sliced ``MapDataset`` for ``index``.

        Args:
            index (SliceProtocol): Slice object.

        Returns:
            MapDataset[T_co]: Sliced dataset.
        """

    def __getitem__(self, index: int | SliceProtocol) -> ElementTree | MapDataset[T_co]:
        """Return the collated batch at ``index`` or a sliced ``MapDataset``.

        Args:
            index (int | SliceProtocol): Batch index or slice.

        Returns:
            ElementTree | MapDataset[T_co]: Collated batch at ``index`` or sliced dataset.
        """
        if isinstance(index, SliceProtocol):
            return self.slice(index)
        total_batches = len(self)
        resolved = index + total_batches if index < 0 else index
        if resolved < 0 or resolved >= total_batches:
            return raise_grain_boundary(
                Err(
                    IndexOutOfBoundsFault(
                        container_name="BatchDataset",
                        index=resolved,
                        length=total_batches,
                        message=f"BatchDataset index {resolved} out of range for {total_batches} batches",
                    )
                )
            )
        return self._get_item_with_epoch(resolved, epoch_offset=0)


Dataset = MapDataset


class _SlicedDataSource(RandomAccessDataSource[ElementTree]):
    """Internal data source adapter applying a ``MapDataset`` slice range over ``source``."""

    def __init__(
        self,
        source: RandomAccessDataSource[ElementTree] | Sequence[ElementTree],
        slice_range: range,
    ) -> None:
        """Initialize ``_SlicedDataSource``.

        Args:
            source (RandomAccessDataSource[ElementTree] | Sequence[ElementTree]): Underlying source.
            slice_range (range): Active slice index mapping.
        """
        super().__init__()
        self._source = source
        self._slice_range = slice_range

    def __len__(self) -> int:
        """Return the sliced length.

        Returns:
            int: Number of elements in the slice.
        """
        return len(self._slice_range)

    def __getitem__(self, record_key: int) -> ElementTree:
        """Return the element mapped by ``record_key`` through ``self._slice_range``.

        Args:
            record_key (int): Index within the slice.

        Returns:
            ElementTree: Underlying source element.
        """
        return self._source[self._slice_range[record_key]]

    def __repr__(self) -> str:
        """Return the string representation of the sliced source.

        Returns:
            str: Formatted string representation.
        """
        return repr(self._source)


class _MapDatasetDataSource(RandomAccessDataSource[ElementTree]):
    """Internal data source adapter delegating ``__getitem__`` directly to a ``MapDataset``."""

    def __init__(self, dataset: MapDataset[ElementTree]) -> None:
        """Initialize ``_MapDatasetDataSource``.

        Args:
            dataset (MapDataset[ElementTree]): Backing ``MapDataset`` graph.
        """
        super().__init__()
        self._dataset = dataset

    def __getitem__(self, record_key: int) -> ElementTree:
        """Evaluate ``self._dataset[record_key]``.

        Args:
            record_key (int): Dataset index.

        Returns:
            ElementTree: Evaluated element (or ``None`` if filtered).
        """
        return self._dataset[record_key]

    def __repr__(self) -> str:
        """Return the underlying source representation.

        Returns:
            str: Formatted string representation.
        """
        return repr(self._dataset.source)


def _extract_filter_dataset_options(ds: MapDataset[ElementTree]) -> DatasetOptions | None:
    """Extract the nearest configured ``DatasetOptions`` from ``ds`` via ``extract_stage_filter_options``.

    Args:
        ds (MapDataset[ElementTree]): Dataset graph to inspect.

    Returns:
        DatasetOptions | None: Configured ``DatasetOptions`` or None.
    """
    if isinstance(ds, FilterDataset) and ds.dataset_options is not None:
        return ds.dataset_options
    return extract_stage_filter_options(ds.stage)


def _needs_graph_evaluation(ds: MapDataset[ElementTree]) -> bool:
    """Check whether ``ds`` requires parent-graph evaluation rather than flat ``DataLoader`` execution.

    Args:
        ds (MapDataset[ElementTree]): Dataset to inspect.

    Returns:
        bool: True if ``ds`` has multi-parent mixing or non-standard stage ordering.
    """
    return stage_needs_graph_evaluation(ds.stage)


class IterDataset(Generic[T_co]):
    """Iterable dataset supporting streaming transformations and checkpointing.

    Attributes:
        read_options (ReadOptions | None): Reader thread and prefetch buffer configuration.
        allow_nones (bool): Whether ``None`` outputs from filter stages are preserved.
        multiprocessing_options (MultiprocessingOptions | None): Worker pool options.
        worker_init_fn (Callable[[int, int], None] | None): Optional worker initialization callback.
        sequential_slice (bool): Whether workers read contiguous sequential slices.
        dataset (MapDataset[T_co]): Backing ``MapDataset`` pipeline.
        dl (DataLoader[ElementTree]): Lowered executable ``DataLoader``.
    """

    def __init__(
        self,
        parents: (MapDataset[T_co] | IterDataset[T_co] | Sequence[MapDataset[T_co] | IterDataset[T_co]]) = (),
        *,
        read_options: ReadOptions | None = None,
        allow_nones: bool = False,
        multiprocessing_options: MultiprocessingOptions | None = None,
        worker_init_fn: Callable[[int, int], None] | None = None,
        sequential_slice: bool = False,
    ) -> None:
        """Initialize ``IterDataset``.

        Args:
            parents (MapDataset[T_co] | IterDataset[T_co] | Sequence[MapDataset[T_co] | IterDataset[T_co]]):
                Parent ``MapDataset`` or ``IterDataset`` instance(s).
            read_options (ReadOptions | None): Optional reading options.
            allow_nones (bool): Whether to preserve ``None`` elements produced by filter stages.
            multiprocessing_options (MultiprocessingOptions | None): Optional multiprocessing worker configuration.
            worker_init_fn (Callable[[int, int], None] | None): Optional worker initialization callback.
            sequential_slice (bool): Whether workers read sequential slices.
        """
        self.read_options: ReadOptions | None = read_options
        self.allow_nones: bool = allow_nones
        self.multiprocessing_options: MultiprocessingOptions | None = multiprocessing_options
        self.worker_init_fn: Callable[[int, int], None] | None = worker_init_fn
        self.sequential_slice: bool = sequential_slice

        source_iter_parent: IterDataset[T_co] | None = None
        if isinstance(parents, MapDataset):
            self.dataset: MapDataset[T_co] = parents
        elif isinstance(parents, IterDataset):
            source_iter_parent = parents
            self.dataset = parents._materialize_as_map_dataset()
        elif len(parents) > 0:
            if len(parents) == 1:
                first = parents[0]
                if isinstance(first, MapDataset):
                    self.dataset = first
                else:
                    source_iter_parent = first
                    self.dataset = first._materialize_as_map_dataset()
            else:
                map_parents: list[MapDataset[T_co]] = [
                    p if isinstance(p, MapDataset) else p._materialize_as_map_dataset() for p in parents
                ]
                self.dataset = MapDataset.mix(map_parents)
        else:
            self.dataset = MapDataset()

        if source_iter_parent is not None:
            if self.read_options is None:
                self.read_options = source_iter_parent.read_options
            self.allow_nones = self.allow_nones or source_iter_parent.allow_nones
            self.multiprocessing_options = (
                self.multiprocessing_options
                if self.multiprocessing_options is not None
                else source_iter_parent.multiprocessing_options
            )
            self.worker_init_fn = (
                self.worker_init_fn if self.worker_init_fn is not None else source_iter_parent.worker_init_fn
            )
            self.sequential_slice = self.sequential_slice or source_iter_parent.sequential_slice

        worker_count = self.multiprocessing_options.num_workers if self.multiprocessing_options is not None else 0
        worker_buffer_size = (
            self.multiprocessing_options.per_worker_buffer_size if self.multiprocessing_options is not None else 1
        )
        enable_profiling = (
            self.multiprocessing_options.enable_profiling if self.multiprocessing_options is not None else False
        )
        if self.worker_init_fn is not None:
            effective_w = max(1, worker_count)
            for w_idx in range(effective_w):
                self.worker_init_fn(w_idx, effective_w)

        if _needs_graph_evaluation(self.dataset) or self.allow_nones:
            total_len = len(self.dataset)
            graph_source: RandomAccessDataSource[ElementTree] = _MapDatasetDataSource(self.dataset)
            graph_sampler: Sampler = IndexSampler(num_records=total_len) if total_len > 0 else Sampler()
            filter_opts = _extract_filter_dataset_options(self.dataset)
            graph_ops: tuple[Operation[ElementTree, ElementTree], ...] = (
                () if self.allow_nones else (FilterOperation(lambda x: x is not None, dataset_options=filter_opts),)
            )
            self.dl: DataLoader[ElementTree] = DataLoader(
                data_source=graph_source,
                sampler=graph_sampler,
                operations=graph_ops,
                worker_count=worker_count,
                worker_buffer_size=worker_buffer_size,
                read_options=self.read_options,
                enable_profiling=enable_profiling,
                sequential_slice=self.sequential_slice,
            )
        else:
            base_len = self.dataset._base_len()
            effective_source: RandomAccessDataSource[ElementTree] | Sequence[ElementTree] = (
                _SlicedDataSource(self.dataset._backing_source, self.dataset._slice_range)
                if self.dataset._slice_range is not None
                else self.dataset._backing_source
            )
            sampler: Sampler = (
                IndexSampler(
                    num_records=base_len,
                    shuffle=self.dataset._shuffled,
                    num_epochs=self.dataset._num_epochs,
                    seed=self.dataset._seed,
                )
                if base_len > 0
                else Sampler()
            )
            self.dl = DataLoader(
                data_source=effective_source,
                sampler=sampler,
                operations=self.dataset.operations,
                worker_count=worker_count,
                worker_buffer_size=worker_buffer_size,
                read_options=self.read_options,
                enable_profiling=enable_profiling,
                sequential_slice=self.sequential_slice,
            )
        self._iter: DataLoaderIterator[ElementTree] | None = None

    def _materialize_as_map_dataset(self) -> MapDataset[T_co]:
        """Return the backing ``MapDataset`` for this ``IterDataset``.

        Returns:
            MapDataset[T_co]: Backing ``MapDataset``.
        """
        return self.dataset

    def map(
        self,
        transform: (
            Callable[[ElementTree], ElementTree]
            | MapTransform[ElementTree, ElementTree]
            | Operation[ElementTree, ElementTree]
        ),
    ) -> IterDataset[T_out]:
        """Apply a streaming map transformation to each element of this ``IterDataset``.

        Args:
            transform (Callable[[ElementTree], ElementTree] | MapTransform[ElementTree, ElementTree] | Operation[ElementTree, ElementTree]):
                Map transform, operation, or callable.

        Returns:
            IterDataset[T_out]: Mapped ``IterDataset``.
        """
        base_ds = self._materialize_as_map_dataset()
        mapped_ds: MapDataset[T_out] = base_ds.map(transform)
        return IterDataset(
            mapped_ds,
            read_options=self.read_options,
            allow_nones=self.allow_nones,
            multiprocessing_options=self.multiprocessing_options,
            worker_init_fn=self.worker_init_fn,
            sequential_slice=self.sequential_slice,
        )

    def random_map(
        self,
        transform: (
            Callable[[ElementTree, RNGGeneratorProtocol], ElementTree]
            | RandomMapTransform[ElementTree, ElementTree]
            | RandomMapOperation[ElementTree, ElementTree]
        ),
        seed: SeedSpec | None = None,
    ) -> IterDataset[T_out]:
        """Apply a streaming stochastic transformation to each element of this ``IterDataset``.

        Args:
            transform (Callable[[ElementTree, RNGGeneratorProtocol], ElementTree] | RandomMapTransform[ElementTree, ElementTree] | RandomMapOperation[ElementTree, ElementTree]):
                Random map transform, operation, or callable.
            seed (SeedSpec | None): Optional RNG seed, ``PRNGKey``, ``Rngs``, or ``RngStream`` override.

        Returns:
            IterDataset[T_out]: Stochastically mapped ``IterDataset``.
        """
        base_ds = self._materialize_as_map_dataset()
        mapped_ds: MapDataset[T_out] = base_ds.random_map(transform, seed=seed)
        return IterDataset(
            mapped_ds,
            read_options=self.read_options,
            allow_nones=self.allow_nones,
            multiprocessing_options=self.multiprocessing_options,
            worker_init_fn=self.worker_init_fn,
            sequential_slice=self.sequential_slice,
        )

    def filter(
        self,
        transform: (Callable[[ElementTree], bool] | FilterTransform[ElementTree] | FilterOperation[ElementTree]),
        *,
        dataset_options: DatasetOptions | None = None,
    ) -> IterDataset[T_co]:
        """Filter elements of this ``IterDataset`` matching ``transform``.

        Args:
            transform (Callable[[ElementTree], bool] | FilterTransform[ElementTree] | FilterOperation[ElementTree]):
                Filter predicate callable, ``FilterTransform``, or ``FilterOperation``.
            dataset_options (DatasetOptions | None):
                Optional ``DatasetOptions`` configuring filter drop threshold warnings and errors.

        Returns:
            IterDataset[T_co]: Filtered ``IterDataset``.
        """
        base_ds = self._materialize_as_map_dataset()
        filtered_ds = base_ds.filter(transform, dataset_options=dataset_options)
        return IterDataset(
            filtered_ds,
            read_options=self.read_options,
            allow_nones=self.allow_nones,
            multiprocessing_options=self.multiprocessing_options,
            worker_init_fn=self.worker_init_fn,
            sequential_slice=self.sequential_slice,
        )

    def batch(
        self,
        batch_size: int,
        drop_remainder: bool = False,
        batch_fn: Callable[[Sequence[ElementTree]], ElementTree] | None = None,
        *,
        as_jax_array: bool = False,
    ) -> IterDataset[T_out]:
        """Batch consecutive elements of this ``IterDataset`` into groups of ``batch_size``.

        Args:
            batch_size (int): Number of elements per batch.
            drop_remainder (bool): Whether to drop incomplete final batches.
            batch_fn (Callable[[Sequence[ElementTree]], ElementTree] | None): Custom collation function.
            as_jax_array (bool): Whether to stack leaves directly into ``zero_jax.numpy.ndarray`` tensors.

        Returns:
            IterDataset[T_out]: Batched ``IterDataset``.
        """
        base_ds = self._materialize_as_map_dataset()
        batched_ds: BatchDataset[T_out] = base_ds.batch(
            batch_size=batch_size,
            drop_remainder=drop_remainder,
            batch_fn=batch_fn,
            as_jax_array=as_jax_array,
        )
        return IterDataset(
            batched_ds,
            read_options=self.read_options,
            allow_nones=self.allow_nones,
            multiprocessing_options=self.multiprocessing_options,
            worker_init_fn=self.worker_init_fn,
            sequential_slice=self.sequential_slice,
        )

    @classmethod
    def mix(
        cls,
        datasets: Sequence[IterDataset[T_co] | MapDataset[T_co]],
        weights: WeightsInputSpec | None = None,
    ) -> MixedIterDataset[T_co]:
        """Mix multiple ``IterDataset`` or ``MapDataset`` streams according to static or scheduled ``weights``.

        Args:
            datasets (Sequence[IterDataset[T_co] | MapDataset[T_co]]): Sequence of datasets to mix.
            weights (WeightsInputSpec | None): Optional sampling weights or schedules per dataset.

        Returns:
            MixedIterDataset[T_co]: Mixed ``IterDataset``.
        """
        return MixedIterDataset(datasets, weights=weights)

    def prefetch(
        self,
        multiprocessing_options: MultiprocessingOptions,
        *,
        worker_init_fn: Callable[[int, int], None] | None = None,
    ) -> IterDataset[T_co]:
        """Configure multiprocessing prefetching on this ``IterDataset``.

        Args:
            multiprocessing_options (MultiprocessingOptions): Worker count and buffer configuration.
            worker_init_fn (Callable[[int, int], None] | None): Optional worker initialization callback.

        Returns:
            IterDataset[T_co]: Prefetched ``IterDataset``.
        """
        return IterDataset(
            self._materialize_as_map_dataset(),
            read_options=self.read_options,
            allow_nones=self.allow_nones,
            multiprocessing_options=multiprocessing_options,
            worker_init_fn=worker_init_fn,
            sequential_slice=self.sequential_slice,
        )

    def mp_prefetch(
        self,
        options: MultiprocessingOptions | None = None,
        *,
        worker_init_fn: Callable[[int, int], None] | None = None,
        sequential_slice: bool = False,
    ) -> IterDataset[T_co]:
        """Configure multiprocessing prefetching on this ``IterDataset``.

        Args:
            options (MultiprocessingOptions | None): Worker count and buffer configuration.
            worker_init_fn (Callable[[int, int], None] | None): Optional worker initialization callback.
            sequential_slice (bool): Whether workers read sequential slices.

        Returns:
            IterDataset[T_co]: Prefetched ``IterDataset``.
        """
        resolved_opts = options if options is not None else MultiprocessingOptions()
        return IterDataset(
            self._materialize_as_map_dataset(),
            read_options=self.read_options,
            allow_nones=self.allow_nones,
            multiprocessing_options=resolved_opts,
            worker_init_fn=worker_init_fn,
            sequential_slice=sequential_slice,
        )

    def __iter__(self) -> DatasetIterator[T_co]:
        """Return a fresh ``DatasetIterator`` over this ``IterDataset``.

        Returns:
            DatasetIterator[T_co]: Fresh dataset iterator.
        """
        return DatasetIterator(self)

    def __next__(self) -> ElementTree:
        """Advance the default internal iterator and return the next element.

        Returns:
            ElementTree: Next element from the dataset.
        """
        if self._iter is None:
            self._iter = iter(self.dl)
        return next(self._iter)

    def __str__(self) -> str:
        """Return a canonical human-readable string representation of the ``IterDataset``.

        Returns:
            str: Formatted ``IterDataset`` description.
        """
        return (
            f"IterDataset(DataLoader(data_source={self.dl.data_source!r}, "
            f"sampler={self.dl.sampler!r}, "
            f"operations={len(self.dl.operations)}))"
        )


class MixedMapDataset(MapDataset[T_co]):
    """``MapDataset`` mixing multiple parent ``MapDataset`` instances using static or scheduled weights.

    Attributes:
        weights_spec (WeightsInputSpec | None): Configured static or scheduled mixing weights.
    """

    def __init__(
        self,
        parents: Sequence[MapDataset[T_co]] = (),
        weights: WeightsInputSpec | None = None,
        selection_map: DatasetSelectionMap | None = None,
    ) -> None:
        """Initialize ``MixedMapDataset``.

        Args:
            parents (Sequence[MapDataset[T_co]]): Parent ``MapDataset`` instances to mix.
            weights (WeightsInputSpec | None): Optional static weights, schedules, or callable schedule.
            selection_map (DatasetSelectionMap | None): Optional explicit ``DatasetSelectionMap``.
        """
        self.weights_spec: WeightsInputSpec | None = weights
        if not parents:
            super().__init__()
            return
        if selection_map is not None:
            resolved_map = selection_map
        elif weights is None:
            lengths = [len(d) for d in parents]
            resolved_map = DatasetSelectionMap(parent_lengths=lengths)
        else:
            lengths = [len(d) for d in parents]
            resolved_map = SelectionWithReplacementMap(
                parent_lengths=lengths,
                weights=weights,
                total_size=sum(lengths),
            )
        super().__init__(parents, selection_map=resolved_map)


class MixedIterDataset(IterDataset[T_co]):
    """``IterDataset`` mixing multiple parent datasets using static or scheduled weights.

    Attributes:
        weights_spec (WeightsInputSpec | None): Configured static or scheduled mixing weights.
    """

    def __init__(
        self,
        parents: Sequence[IterDataset[T_co] | MapDataset[T_co]] = (),
        weights: WeightsInputSpec | None = None,
    ) -> None:
        """Initialize ``MixedIterDataset``.

        Args:
            parents (Sequence[IterDataset[T_co] | MapDataset[T_co]]): Parent datasets to mix.
            weights (WeightsInputSpec | None): Optional static weights, schedules, or callable schedule.
        """
        self.weights_spec: WeightsInputSpec | None = weights
        map_datasets: list[MapDataset[T_co]] = [
            d if isinstance(d, MapDataset) else d._materialize_as_map_dataset() for d in parents
        ]
        mixed_map = MixedMapDataset(map_datasets, weights=weights)
        super().__init__(mixed_map)


class DatasetIterator(Generic[T_co]):
    """Stateful, checkpointable iterator over an ``IterDataset``."""

    def __init__(
        self,
        parents: (DatasetIterator[T_co] | IterDataset[T_co] | Sequence[DatasetIterator[T_co]]) = (),
    ) -> None:
        """Initialize ``DatasetIterator``.

        Args:
            parents (DatasetIterator[T_co] | IterDataset[T_co] | Sequence[DatasetIterator[T_co]]):
                Parent ``IterDataset`` or ``DatasetIterator`` instance(s).
        """
        if isinstance(parents, IterDataset):
            self._dl_iter: DataLoaderIterator[ElementTree] = iter(parents.dl)
        elif isinstance(parents, DatasetIterator):
            self._dl_iter = DataLoaderIterator(
                parents._dl_iter.data_loader,
                state=parents._dl_iter.get_state(),
                validate_state=False,
            )
        elif len(parents) > 0:
            first_iter = parents[0]
            self._dl_iter = DataLoaderIterator(
                first_iter._dl_iter.data_loader,
                state=first_iter._dl_iter.get_state(),
                validate_state=False,
            )
        else:
            self._dl_iter = DataLoaderIterator()

    def __iter__(self) -> DatasetIterator[T_co]:
        """Return ``self`` as an iterator.

        Returns:
            DatasetIterator[T_co]: Self reference.
        """
        return self

    def __next__(self) -> ElementTree:
        """Return the next element from the iterator.

        Returns:
            ElementTree: Next element.
        """
        return next(self._dl_iter)

    def get_state(self) -> CheckpointStateDict:
        """Capture the current iterator checkpoint state.

        Returns:
            CheckpointStateDict: Dictionary suitable for ``set_state`` restoration.
        """
        return self._dl_iter.get_state()

    def set_state(self, state: CheckpointStateDict) -> None:
        """Restore the iterator to a previously captured checkpoint ``state``.

        Args:
            state (CheckpointStateDict): Checkpoint dictionary from ``get_state()``.
        """
        self._dl_iter.set_state(state)

    def start_prefetch(self) -> None:
        """Start background prefetching on the underlying iterator."""
        self._dl_iter.start_prefetch()

    def __str__(self) -> str:
        """Return the formatted checkpoint state string of this iterator.

        Returns:
            str: Multi-line JSON-formatted iterator state string.
        """
        return str(self._dl_iter)

    def __repr__(self) -> str:
        """Return the canonical string representation of this iterator.

        Returns:
            str: Formatted iterator representation.
        """
        return str(self._dl_iter)


def apply_transformations(
    ds: MapDataset[T_co],
    transformations: (
        TransformationSpec[ElementTree, ElementTree] | Sequence[TransformationSpec[ElementTree, ElementTree]]
    ),
) -> MapDataset[T_co]:
    """Apply one or more transformations to a ``MapDataset``.

    Args:
        ds (MapDataset[T_co]): Input ``MapDataset``.
        transformations (TransformationSpec[ElementTree, ElementTree] | Sequence[TransformationSpec[ElementTree, ElementTree]]):
            Single transformation or sequence of transformations.

    Returns:
        MapDataset[T_co]: Transformed ``MapDataset``.
    """
    specs: Sequence[TransformationSpec[ElementTree, ElementTree]] = (
        transformations if isinstance(transformations, Sequence) else (transformations,)
    )
    normalized = tuple(normalize_operation(t) for t in specs)
    cum_ops = (*ds.operations, *normalized)
    return ds._derive_stage(
        OpsStage(
            parent=ds.stage,
            local_ops=normalized,
            cumulative_ops=cum_ops,
            seed=ds._seed,
        )
    )


def get_element_spec(ds: MapDataset[T_co] | IterDataset[T_co]) -> ElementTree:
    """Infer the structural element specification of ``ds``.

    Args:
        ds (MapDataset[T_co] | IterDataset[T_co]): Dataset to inspect.

    Returns:
        ElementTree: Inferred element specification or None if empty.
    """
    target = ds._materialize_as_map_dataset() if isinstance(ds, IterDataset) else ds
    total = len(target)
    if total == 0:
        return None
    for idx in range(total):
        elem = target[idx]
        if elem is not None:
            return spec_like(elem)
    return None


__all__ = [
    "BatchDataset",
    "Dataset",
    "DatasetIterator",
    "DatasetSelectionMap",
    "FilterDataset",
    "IterDataset",
    "MapDataset",
    "MixedIterDataset",
    "MixedMapDataset",
    "SelectionWithReplacementMap",
    "WeightsInputSpec",
    "_MapDatasetDataSource",
    "_SlicedDataSource",
    "_evaluate_weights_at_step",
    "_extract_weight_float",
    "_needs_graph_evaluation",
    "apply_transformations",
    "evaluate_weights_at_step_result",
    "extract_weight_float_result",
    "get_element_spec",
]
