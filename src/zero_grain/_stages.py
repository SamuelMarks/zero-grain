"""Closed algebraic ``DatasetStage`` sum type and structural catamorphisms for ``MapDataset``."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol, TypeAlias, Union, runtime_checkable

from ml_switcheroo_ir import (
    Err,
    NonNegativeInt,
    Ok,
    PositiveInt,
    RecursiveFold,
    Result,
)

from zero_grain._errors import GrainDomainError, IndexOutOfBoundsFault
from zero_grain._identifiers import EpochCount, as_non_negative_int
from zero_grain._rng import index_shuffle
from zero_grain._types import ElementTree
from zero_grain.data_sources import RandomAccessDataSource
from zero_grain.operations import (
    BatchOperation,
    FilterOperation,
    MapWithIndexOperation,
    Operation,
)
from zero_grain.options import DatasetOptions


@runtime_checkable
class StageSelectionProtocol(Protocol):
    """Dunder-free structural protocol for multi-parent dataset selection maps."""

    def length(self) -> int:
        """Return total mapped element count.

        Returns:
            int: Total number of elements in the selection schedule.
        """

    def select(self, index: int) -> tuple[int, int]:
        """Resolve global ``index`` into ``(parent_index, parent_element_index)``.

        Args:
            index (int): Global element index.

        Returns:
            tuple[int, int]: Pair of ``(parent_index, element_index)``.
        """


@dataclass(frozen=True, slots=True)
class SourceStage:
    """Leaf ``DatasetStage`` variant backed directly by a ``RandomAccessDataSource`` or ``Sequence``.

    Attributes:
        source (RandomAccessDataSource[ElementTree] | Sequence[ElementTree]): Backing indexable data source.
        num_epochs (EpochCount): Refined positive epoch repetition factor.
        slice_range (range | None): Optional active single-epoch source slice range.
    """

    source: RandomAccessDataSource[ElementTree] | Sequence[ElementTree]
    num_epochs: EpochCount
    slice_range: range | None = None


@dataclass(frozen=True, slots=True)
class OpsStage:
    """Unary ``DatasetStage`` variant applying element-wise ``Operation`` instances over ``parent``.

    Attributes:
        parent (DatasetStage): Upstream dataset stage.
        local_ops (tuple[Operation[ElementTree, ElementTree], ...]): Stage-local operations evaluated at this node.
        cumulative_ops (tuple[Operation[ElementTree, ElementTree], ...]): Cumulative operation chain from root.
        seed (int | None): Optional base RNG seed for stochastic operations.
        dataset_options (DatasetOptions | None): Optional filter ratio warning/error options.
    """

    parent: DatasetStage
    local_ops: tuple[Operation[ElementTree, ElementTree], ...]
    cumulative_ops: tuple[Operation[ElementTree, ElementTree], ...]
    seed: int | None = None
    dataset_options: DatasetOptions | None = None


@dataclass(frozen=True, slots=True)
class SliceStage:
    """Unary ``DatasetStage`` variant remapping indices through a Python ``range`` slice.

    Attributes:
        parent (DatasetStage): Upstream dataset stage.
        step_slice (range): Concrete ``range(start, stop, step)`` over ``parent``.
        collapsed_source_range (range | None): Collapsed source-level range when eligible for flat ``DataLoader``.
    """

    parent: DatasetStage
    step_slice: range
    collapsed_source_range: range | None = None


@dataclass(frozen=True, slots=True)
class RepeatStage:
    """Unary ``DatasetStage`` variant repeating ``parent`` for ``step_epochs`` epochs.

    Attributes:
        parent (DatasetStage): Upstream dataset stage.
        step_epochs (EpochCount): Positive stage repetition factor.
        reassemble_every_epoch (bool): Whether ``epoch_offset`` advances across repeated epochs.
    """

    parent: DatasetStage
    step_epochs: EpochCount
    reassemble_every_epoch: bool = True


@dataclass(frozen=True, slots=True)
class ShuffleStage:
    """Unary ``DatasetStage`` variant permuting ``parent`` indices via Simon Feistel ``index_shuffle``.

    Attributes:
        parent (DatasetStage): Upstream dataset stage.
        shuffle_seed (int | None): Optional base shuffle seed.
    """

    parent: DatasetStage
    shuffle_seed: int | None = None


@dataclass(frozen=True, slots=True)
class MixStage:
    """Multi-parent ``DatasetStage`` variant multiplexing ``parents`` via ``selection_map``.

    Attributes:
        parents (tuple[DatasetStage, ...]): Ordered parent dataset stages.
        selection_map (StageSelectionProtocol): Deterministic index multiplexer.
    """

    parents: tuple[DatasetStage, ...]
    selection_map: StageSelectionProtocol


@dataclass(frozen=True, slots=True)
class BatchStage:
    """Unary ``DatasetStage`` variant collating consecutive elements of ``parent`` into PyTree batches.

    Attributes:
        parent (DatasetStage | None): Upstream dataset stage, or ``None`` for an unparented batch stage.
        fallback_base_len (NonNegativeInt): Single-epoch fallback source length when ``parent`` is ``None``.
        cumulative_ops (tuple[Operation[ElementTree, ElementTree], ...]): Cumulative operation chain including batch op.
        batch_size (PositiveInt): Positive number of elements per batch.
        drop_remainder (bool): Whether trailing incomplete batches are dropped.
        batch_op (BatchOperation[ElementTree]): Concrete batch collation operation.
    """

    parent: DatasetStage | None
    fallback_base_len: NonNegativeInt
    cumulative_ops: tuple[Operation[ElementTree, ElementTree], ...]
    batch_size: PositiveInt
    drop_remainder: bool
    batch_op: BatchOperation[ElementTree]


DatasetStage: TypeAlias = Union[
    SourceStage,
    OpsStage,
    SliceStage,
    RepeatStage,
    ShuffleStage,
    MixStage,
    BatchStage,
]


def apply_single_index_operations(
    raw_value: ElementTree,
    index: int,
    seed: int | None,
    operations: Sequence[Operation[ElementTree, ElementTree]],
) -> tuple[bool, ElementTree]:
    """Apply element-wise ``operations`` to ``raw_value`` at ``index``.

    Args:
        raw_value (ElementTree): Initial source element.
        index (int): Logical record index.
        seed (int | None): Base RNG seed for stochastic operations.
        operations (Sequence[Operation[ElementTree, ElementTree]]): Operations to evaluate.

    Returns:
        tuple[bool, ElementTree]: ``(kept, transformed_element)`` where ``kept`` is False if filtered out.
    """
    current: ElementTree = raw_value
    for op_idx, op in enumerate(operations):
        if isinstance(op, FilterOperation):
            if not op.filter(current):
                return False, None
        else:
            current = op.apply_element(current, index=index, seed=seed, op_seed=op_idx)
    return True, current


def stage_cumulative_ops(stage: DatasetStage) -> tuple[Operation[ElementTree, ElementTree], ...]:
    """Extract cumulative element-wise/batch operations accumulated up to ``stage``.

    Args:
        stage (DatasetStage): Dataset stage ADT node.

    Returns:
        tuple[Operation[ElementTree, ElementTree], ...]: Cumulative operations tuple.
    """
    match stage:
        case SourceStage() | MixStage():
            return ()
        case OpsStage(cumulative_ops=ops) | BatchStage(cumulative_ops=ops):
            return ops
        case parent_stage:
            return stage_cumulative_ops(parent_stage.parent)


def stage_has_upstream_filter(stage: DatasetStage) -> bool:
    """Return True if ``stage`` contains any ``FilterOperation`` in its cumulative chain.

    Args:
        stage (DatasetStage): Dataset stage to inspect.

    Returns:
        bool: True when an upstream filter operation is present.
    """
    return any(isinstance(op, FilterOperation) for op in stage_cumulative_ops(stage))


def _compute_batch_count(parent_len: int, batch_size: int, drop_remainder: bool) -> NonNegativeInt:
    """Compute the number of batches for ``parent_len`` elements and ``batch_size``.

    Args:
        parent_len (int): Number of input elements.
        batch_size (int): Positive batch size.
        drop_remainder (bool): Whether incomplete final batches are omitted.

    Returns:
        NonNegativeInt: Total batch count.
    """
    if parent_len <= 0:
        return as_non_negative_int(0)
    if drop_remainder:
        return as_non_negative_int(parent_len // batch_size)
    return as_non_negative_int((parent_len + batch_size - 1) // batch_size)


def compact_stage_non_none(
    parent_stage: DatasetStage,
    epoch_offset: int = 0,
    cache: dict[int, list[ElementTree]] | None = None,
) -> list[ElementTree]:
    """Collect non-``None`` elements produced by ``parent_stage`` at ``epoch_offset``.

    Args:
        parent_stage (DatasetStage): Parent dataset stage to evaluate.
        epoch_offset (int): Repeat epoch offset.
        cache (dict[int, list[ElementTree]] | None): Optional per-epoch memoization dictionary.

    Returns:
        list[ElementTree]: Compacted non-``None`` parent elements.
    """
    if cache is not None and epoch_offset in cache:
        return cache[epoch_offset]
    p_len = int(stage_length(parent_stage))
    items: list[ElementTree] = []
    for idx in range(p_len):
        res = evaluate_stage_at(parent_stage, idx, epoch_offset=epoch_offset)
        if isinstance(res, Ok) and res.value is not None:
            items.append(res.value)
    if cache is not None:
        cache[epoch_offset] = items
    return items


def _fold_stage_length_step(
    node: DatasetStage,
    recurse: Callable[[DatasetStage], NonNegativeInt],
) -> NonNegativeInt:
    """Open-recursive algebra step computing the logical length of a ``DatasetStage``.

    Args:
        node (DatasetStage): Current dataset stage variant.
        recurse (Callable[[DatasetStage], NonNegativeInt]): Recursive length evaluator.

    Returns:
        NonNegativeInt: Non-negative stage element count.
    """
    match node:
        case SourceStage(source=src, num_epochs=epochs, slice_range=s_range):
            base_len = len(s_range) if s_range is not None else len(src)
            return as_non_negative_int(max(0, base_len) * int(epochs))
        case OpsStage(parent=parent) | ShuffleStage(parent=parent):
            return recurse(parent)
        case SliceStage(step_slice=s_slice):
            return as_non_negative_int(len(s_slice))
        case RepeatStage(parent=parent, step_epochs=step_epochs):
            return as_non_negative_int(int(recurse(parent)) * int(step_epochs))
        case MixStage(selection_map=sel_map):
            return as_non_negative_int(max(0, sel_map.length()))
        case b_stage:
            if b_stage.parent is None:
                p_len = int(b_stage.fallback_base_len)
            elif stage_has_upstream_filter(b_stage):
                p_len = len(compact_stage_non_none(b_stage.parent, epoch_offset=0))
            else:
                p_len = int(recurse(b_stage.parent))
            return _compute_batch_count(p_len, int(b_stage.batch_size), b_stage.drop_remainder)


STAGE_LENGTH_FOLD: RecursiveFold[DatasetStage, NonNegativeInt] = RecursiveFold(
    fold_step=_fold_stage_length_step,
)


def stage_length(
    stage: DatasetStage,
    batch_cache: dict[int, list[ElementTree]] | None = None,
) -> NonNegativeInt:
    """Compute the logical element count of ``stage`` via ``STAGE_LENGTH_FOLD``.

    Args:
        stage (DatasetStage): Dataset stage to measure.
        batch_cache (dict[int, list[ElementTree]] | None):
            Optional filter compaction cache when ``stage`` is a ``BatchStage``.

    Returns:
        NonNegativeInt: Total element or batch count.
    """
    if isinstance(stage, BatchStage) and stage.parent is not None and stage_has_upstream_filter(stage):
        compacted = compact_stage_non_none(stage.parent, epoch_offset=0, cache=batch_cache)
        return _compute_batch_count(len(compacted), int(stage.batch_size), stage.drop_remainder)
    return STAGE_LENGTH_FOLD.fold(stage)


def evaluate_stage_at(
    stage: DatasetStage,
    index: int,
    epoch_offset: int = 0,
    batch_cache: dict[int, list[ElementTree]] | None = None,
) -> Result[GrainDomainError, ElementTree]:
    """Purely evaluate ``stage`` at ``index`` with ``epoch_offset`` into ``Result``.

    Args:
        stage (DatasetStage): Closed dataset stage sum-type node.
        index (int): Non-negative logical index at ``stage``.
        epoch_offset (int): Repeat epoch offset for per-epoch shuffle seeding.
        batch_cache (dict[int, list[ElementTree]] | None):
            Optional filter compaction cache when ``stage`` is a ``BatchStage``.

    Returns:
        Result[GrainDomainError, ElementTree]: ``Ok(element)`` or ``Err(GrainDomainError)``.
    """
    match stage:
        case SourceStage(source=src):
            src_len = len(src)
            if index < 0 or index >= src_len:
                return Err(
                    IndexOutOfBoundsFault(
                        container_name="SourceStage",
                        index=index,
                        length=src_len,
                        message=f"MapDataset index {index} out of range for length {src_len}",
                    )
                )
            return Ok(src[index])

        case MixStage(parents=parents, selection_map=sel_map):
            parent_idx, elem_idx = sel_map.select(index)
            if parent_idx < 0 or parent_idx >= len(parents):
                return Err(
                    IndexOutOfBoundsFault(
                        container_name="MixStage",
                        index=parent_idx,
                        length=len(parents),
                    )
                )
            return evaluate_stage_at(parents[parent_idx], elem_idx, epoch_offset=epoch_offset)

        case SliceStage(parent=parent, step_slice=step_slice):
            mapped_idx = step_slice[index]
            return evaluate_stage_at(parent, mapped_idx, epoch_offset=epoch_offset)

        case RepeatStage(parent=parent, reassemble_every_epoch=reassemble):
            p_len = int(stage_length(parent))
            if p_len <= 0:
                return Err(IndexOutOfBoundsFault(container_name="RepeatStage", index=index, length=0))
            rep_epoch, pos_in_parent = divmod(index, p_len)
            next_epoch_offset = (epoch_offset + rep_epoch) if reassemble else epoch_offset
            return evaluate_stage_at(parent, pos_in_parent, epoch_offset=next_epoch_offset)

        case ShuffleStage(parent=parent, shuffle_seed=s_seed):
            p_len = int(stage_length(parent))
            if p_len > 1:
                base_seed = s_seed if s_seed is not None else 0
                per_epoch_seed = (base_seed + epoch_offset) % (2**32)
                shuffled_idx = index_shuffle(index, max_index=p_len - 1, seed=per_epoch_seed)
            else:
                shuffled_idx = index
            return evaluate_stage_at(parent, shuffled_idx, epoch_offset=epoch_offset)

        case OpsStage(parent=parent, local_ops=local_ops, seed=seed):
            raw_res = evaluate_stage_at(parent, index, epoch_offset=epoch_offset)
            if isinstance(raw_res, Err):
                return raw_res
            raw_val = raw_res.value
            if raw_val is None and stage_has_upstream_filter(parent):
                return Ok(None)
            kept, transformed = apply_single_index_operations(
                raw_val,
                index=index,
                seed=seed,
                operations=local_ops,
            )
            return Ok(transformed if kept else None)

        case b_stage:
            bs_int = int(b_stage.batch_size)
            start_elem = index * bs_int
            if stage_has_upstream_filter(b_stage) and b_stage.parent is not None:
                compacted = compact_stage_non_none(b_stage.parent, epoch_offset=epoch_offset, cache=batch_cache)
                end_elem = min(start_elem + bs_int, len(compacted))
                return Ok(b_stage.batch_op._collate_tree(compacted[start_elem:end_elem]))
            if b_stage.parent is None:
                return Ok(b_stage.batch_op._collate_tree([]))
            parent_len = int(stage_length(b_stage.parent))
            end_elem = min(start_elem + bs_int, parent_len)
            items: list[ElementTree] = []
            for elem_idx in range(start_elem, end_elem):
                elem_res = evaluate_stage_at(b_stage.parent, elem_idx, epoch_offset=epoch_offset)
                if isinstance(elem_res, Err):
                    return elem_res
                items.append(elem_res.value)
            return Ok(b_stage.batch_op._collate_tree(items))


def extract_stage_filter_options(stage: DatasetStage) -> DatasetOptions | None:
    """Walk ``stage`` upward and return the nearest configured ``DatasetOptions`` if present.

    Args:
        stage (DatasetStage): Dataset stage DAG to inspect.

    Returns:
        DatasetOptions | None: Configured ``DatasetOptions`` or ``None``.
    """
    curr: DatasetStage | None = stage
    while curr is not None:
        match curr:
            case SourceStage() | MixStage():
                return None
            case OpsStage(parent=parent, local_ops=local_ops, dataset_options=ds_opts):
                if ds_opts is not None:
                    return ds_opts
                for op in local_ops:
                    if isinstance(op, FilterOperation) and op.dataset_options is not None:
                        return op.dataset_options
                curr = parent
            case SliceStage(parent=parent) | RepeatStage(parent=parent) | ShuffleStage(parent=parent):
                curr = parent
            case rest_stage:
                curr = rest_stage.parent
    return None


def stage_needs_graph_evaluation(stage: DatasetStage) -> bool:
    """Determine whether ``stage`` requires recursive DAG evaluation rather than flat ``DataLoader`` lowering.

    Args:
        stage (DatasetStage): Dataset stage DAG to inspect.

    Returns:
        bool: True if ``stage`` contains multi-parent mixing or non-canonical stage ordering.
    """
    chain: list[DatasetStage] = []
    curr: DatasetStage | None = stage
    while curr is not None:
        match curr:
            case MixStage():
                return True
            case RepeatStage(parent=parent, reassemble_every_epoch=reassemble):
                if not reassemble:
                    return True
                chain.append(curr)
                curr = parent
            case SourceStage():
                chain.append(curr)
                curr = None
            case OpsStage(parent=parent) | SliceStage(parent=parent) | ShuffleStage(parent=parent):
                chain.append(curr)
                curr = parent
            case b_stage:
                chain.append(b_stage)
                curr = b_stage.parent

    chain.reverse()
    seen_ops_or_batch = False
    seen_shuffle = False
    seen_repeat = False
    for idx, node in enumerate(chain):
        match node:
            case SourceStage():
                continue
            case BatchStage():
                if idx < len(chain) - 1:
                    return True
                seen_ops_or_batch = True
            case OpsStage(local_ops=local_ops):
                if not local_ops:
                    continue
                seen_ops_or_batch = True
                if any(isinstance(op, MapWithIndexOperation) for op in local_ops) and (seen_shuffle or seen_repeat):
                    return True
                continue
            case ShuffleStage():
                if seen_ops_or_batch or seen_shuffle or seen_repeat:
                    return True
                seen_shuffle = True
            case RepeatStage():
                if seen_ops_or_batch or seen_repeat:
                    return True
                seen_repeat = True
            case _:
                if seen_ops_or_batch or seen_shuffle or seen_repeat:
                    return True
    return False


__all__ = [
    "BatchStage",
    "DatasetStage",
    "MixStage",
    "OpsStage",
    "RepeatStage",
    "STAGE_LENGTH_FOLD",
    "ShuffleStage",
    "SliceStage",
    "SourceStage",
    "StageSelectionProtocol",
    "apply_single_index_operations",
    "compact_stage_non_none",
    "evaluate_stage_at",
    "extract_stage_filter_options",
    "stage_cumulative_ops",
    "stage_has_upstream_filter",
    "stage_length",
    "stage_needs_graph_evaluation",
]
