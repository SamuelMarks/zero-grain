"""Closed algebraic domain error sum type, catamorphism, and typeclass witnesses for zero-grain."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import NoReturn, TypeAlias, TypeVar, Union

from ml_switcheroo_compiler.core.errors import (
    COMPILER_DOMAIN_ERROR_EQ,
    CompilerDomainError,
    format_compiler_domain_error,
)
from ml_switcheroo_ir import (
    IR_DOMAIN_ERROR_EQ,
    Eq,
    IrDomainError,
    NonEmpty,
    Pretty,
    format_ir_domain_error,
)

_R = TypeVar("_R")


def assert_never(value: NoReturn) -> NoReturn:
    """Reject an unreachable value in exhaustive structural pattern matching.

    Args:
        value (NoReturn): Unreachable residual union branch value.

    Returns:
        NoReturn: Never returns; raises ``AssertionError`` if reached at runtime.

    Raises:
        AssertionError: Always raised if an unhandled variant reaches runtime.
    """
    raise AssertionError(f"Unhandled algebraic sum variant: {value!r}")


@dataclass(frozen=True, slots=True)
class IrUpstreamGrainFault:
    """Domain error variant wrapping an upstream ``ml_switcheroo_ir`` ``IrDomainError``.

    Attributes:
        error (IrDomainError): Embedded Tier-1 IR domain error value.
    """

    error: IrDomainError


@dataclass(frozen=True, slots=True)
class CompilerUpstreamGrainFault:
    """Domain error variant wrapping an upstream ``ml_switcheroo_compiler`` ``CompilerDomainError``.

    Attributes:
        error (CompilerDomainError): Embedded Tier-2 compiler domain error value.
    """

    error: CompilerDomainError


@dataclass(frozen=True, slots=True)
class RefinedScalarFault:
    """Domain error variant representing a failed refined scalar or identifier invariant.

    Attributes:
        field_name (str): Name of the validated parameter or option field.
        raw_value (int | float | str): Rejected candidate scalar or string value.
        reason (str): Human-readable invariant failure message matching upstream Grain.
        is_type_error (bool): True when the boundary must project ``TypeError`` instead of ``ValueError``.
    """

    field_name: str
    raw_value: int | float | str
    reason: str
    is_type_error: bool = False


@dataclass(frozen=True, slots=True)
class ShardingBoundsFault:
    """Domain error variant representing invalid ``ShardOptions`` partition bounds.

    Attributes:
        shard_index (int): Candidate zero-based shard index.
        shard_count (int): Candidate total shard count.
        reason (str): Human-readable sharding invariant message.
    """

    shard_index: int
    shard_count: int
    reason: str


@dataclass(frozen=True, slots=True)
class IndexOutOfBoundsFault:
    """Domain error variant representing an out-of-range random-access index lookup.

    Attributes:
        container_name (str): Name of the indexed dataset, sampler, or data source.
        index (int): Out-of-bounds index value.
        length (int): Logical container length or maximum bound.
        message (str): Canonical upstream ``IndexError`` message when non-empty.
    """

    container_name: str
    index: int
    length: int
    message: str = ""


@dataclass(frozen=True, slots=True)
class SamplerConfigurationFault:
    """Domain error variant representing invalid ``SequentialSampler`` or ``IndexSampler`` arguments.

    Attributes:
        sampler_name (str): Target sampler class name.
        field_name (str): Invalid sampler parameter name.
        detail (str): Human-readable diagnostic message.
        is_type_error (bool): True when the boundary must project ``TypeError``.
    """

    sampler_name: str
    field_name: str
    detail: str
    is_type_error: bool = False


@dataclass(frozen=True, slots=True)
class DataSourceConfigurationFault:
    """Domain error variant representing invalid ``RandomAccessDataSource`` initialization.

    Attributes:
        source_name (str): Data source class name.
        detail (str): Human-readable configuration failure message.
    """

    source_name: str
    detail: str


@dataclass(frozen=True, slots=True)
class FilterThresholdExceededFault:
    """Domain error variant emitted when a ``FilterOperation`` drop ratio reaches ``filter_raise_threshold_ratio``.

    Attributes:
        observed_ratio (float): Observed fraction of dropped elements in ``[0.0, 1.0]``.
        total_filtered (int): Count of elements rejected by the filter predicate.
        total_seen (int): Count of candidate elements evaluated by the filter predicate.
        threshold (float): Configured ``DatasetOptions.filter_raise_threshold_ratio``.
    """

    observed_ratio: float
    total_filtered: int
    total_seen: int
    threshold: float


@dataclass(frozen=True, slots=True)
class FanOutExceededFault:
    """Domain error variant emitted when ``FlatMapIterDataset`` expansion exceeds ``max_fan_out``.

    Attributes:
        observed_fan_out (int): Number of child elements emitted for a single parent element.
        max_fan_out (int): Maximum permitted fan-out configured on ``FlatMapTransform``.
    """

    observed_fan_out: int
    max_fan_out: int


@dataclass(frozen=True, slots=True)
class MixingWeightsFault:
    """Domain error variant representing invalid dataset mixing weights or schedules.

    Attributes:
        num_weights (int): Number of supplied weight entries.
        num_parents (int): Expected number of parent datasets.
        detail (str): Human-readable mixing invariant message.
    """

    num_weights: int
    num_parents: int
    detail: str


@dataclass(frozen=True, slots=True)
class BatchStructureMismatchFault:
    """Domain error variant representing heterogeneous PyTree structures within a single batch.

    Attributes:
        first_repr (str): String representation of element 0 in the batch.
        mismatched_positions (tuple[int, ...]): Batch positions whose tree structure differed from element 0.
        mismatched_reprs (tuple[str, ...]): String representations of the mismatched batch elements.
    """

    first_repr: str
    mismatched_positions: tuple[int, ...]
    mismatched_reprs: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class InhomogeneousBatchShapeFault:
    """Domain error variant representing mismatched leaf tensor shapes during batch stacking.

    Attributes:
        expected_shape (tuple[int, ...]): Shape of the leading leaf tensor in the batch.
        actual_shape (tuple[int, ...]): Mismatched leaf tensor shape encountered in the batch.
    """

    expected_shape: tuple[int, ...]
    actual_shape: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class UnsupportedArrayConversionFault:
    """Domain error variant emitted when an ``ArrayProtocol`` object cannot be converted to a list.

    Attributes:
        type_name (str): Display name of the unsupported array type.
    """

    type_name: str


@dataclass(frozen=True, slots=True)
class CheckpointCodecFault:
    """Domain error variant representing a malformed serialized ``CheckpointState`` JSON payload.

    Attributes:
        reason (str): Structured codec failure message.
        raw_payload (str | None): Optional raw JSON text or wire snippet.
    """

    reason: str
    raw_payload: str | None = None


@dataclass(frozen=True, slots=True)
class CheckpointStateMismatchFault:
    """Domain error variant representing a restored checkpoint incompatible with the target iterator.

    Attributes:
        field_name (str): Mismatched state field (``version``, ``worker_count``, ``sampler``, or ``data_source``).
        expected (str | int): Expected iterator configuration value.
        actual (str | int): Restored checkpoint state value.
        message (str): Canonical upstream ``ValueError`` message when non-empty.
    """

    field_name: str
    expected: str | int
    actual: str | int
    message: str = ""


@dataclass(frozen=True, slots=True)
class WorkerSerializationFault:
    """Domain error variant emitted when a pipeline ``Operation`` cannot be pickled for ``worker_count > 0``.

    Attributes:
        operation_repr (str): String representation of the unpicklable operation.
        reason (str): Canonical pickle failure message.
    """

    operation_repr: str
    reason: str


@dataclass(frozen=True, slots=True)
class WorkerTerminationFault:
    """Domain error variant emitted when a worker transform raises ``SystemExit``.

    Attributes:
        exit_code (int | str | None): Exit code captured from ``SystemExit.code``.
    """

    exit_code: int | str | None


@dataclass(frozen=True, slots=True)
class BatchGrainFault:
    """Domain error variant losslessly aggregating multiple ``GrainDomainError`` values.

    Attributes:
        errors (NonEmpty[GrainDomainError]): Non-empty collection of accumulated domain errors.
    """

    errors: NonEmpty[GrainDomainError]


GrainDomainError: TypeAlias = Union[
    IrUpstreamGrainFault,
    CompilerUpstreamGrainFault,
    RefinedScalarFault,
    ShardingBoundsFault,
    IndexOutOfBoundsFault,
    SamplerConfigurationFault,
    DataSourceConfigurationFault,
    FilterThresholdExceededFault,
    FanOutExceededFault,
    MixingWeightsFault,
    BatchStructureMismatchFault,
    InhomogeneousBatchShapeFault,
    UnsupportedArrayConversionFault,
    CheckpointCodecFault,
    CheckpointStateMismatchFault,
    WorkerSerializationFault,
    WorkerTerminationFault,
    BatchGrainFault,
]


def fold_grain_error(
    err: GrainDomainError,
    *,
    on_ir_upstream: Callable[[IrUpstreamGrainFault], _R],
    on_compiler_upstream: Callable[[CompilerUpstreamGrainFault], _R],
    on_refined_scalar: Callable[[RefinedScalarFault], _R],
    on_sharding_bounds: Callable[[ShardingBoundsFault], _R],
    on_index_out_of_bounds: Callable[[IndexOutOfBoundsFault], _R],
    on_sampler_config: Callable[[SamplerConfigurationFault], _R],
    on_data_source_config: Callable[[DataSourceConfigurationFault], _R],
    on_filter_threshold: Callable[[FilterThresholdExceededFault], _R],
    on_fan_out: Callable[[FanOutExceededFault], _R],
    on_mixing_weights: Callable[[MixingWeightsFault], _R],
    on_batch_structure: Callable[[BatchStructureMismatchFault], _R],
    on_inhomogeneous_shape: Callable[[InhomogeneousBatchShapeFault], _R],
    on_unsupported_array: Callable[[UnsupportedArrayConversionFault], _R],
    on_checkpoint_codec: Callable[[CheckpointCodecFault], _R],
    on_checkpoint_mismatch: Callable[[CheckpointStateMismatchFault], _R],
    on_worker_serialization: Callable[[WorkerSerializationFault], _R],
    on_worker_termination: Callable[[WorkerTerminationFault], _R],
    on_batch_fault: Callable[[BatchGrainFault], _R],
) -> _R:
    """Exhaustive catamorphism eliminating ``GrainDomainError`` into ``_R``.

    Args:
        err (GrainDomainError): Closed domain error value to eliminate.
        on_ir_upstream (Callable[[IrUpstreamGrainFault], _R]): Handler for ``IrUpstreamGrainFault``.
        on_compiler_upstream (Callable[[CompilerUpstreamGrainFault], _R]): Handler for ``CompilerUpstreamGrainFault``.
        on_refined_scalar (Callable[[RefinedScalarFault], _R]): Handler for ``RefinedScalarFault``.
        on_sharding_bounds (Callable[[ShardingBoundsFault], _R]): Handler for ``ShardingBoundsFault``.
        on_index_out_of_bounds (Callable[[IndexOutOfBoundsFault], _R]): Handler for ``IndexOutOfBoundsFault``.
        on_sampler_config (Callable[[SamplerConfigurationFault], _R]): Handler for ``SamplerConfigurationFault``.
        on_data_source_config (Callable[[DataSourceConfigurationFault], _R]): Handler for ``DataSourceConfigurationFault``.
        on_filter_threshold (Callable[[FilterThresholdExceededFault], _R]): Handler for ``FilterThresholdExceededFault``.
        on_fan_out (Callable[[FanOutExceededFault], _R]): Handler for ``FanOutExceededFault``.
        on_mixing_weights (Callable[[MixingWeightsFault], _R]): Handler for ``MixingWeightsFault``.
        on_batch_structure (Callable[[BatchStructureMismatchFault], _R]): Handler for ``BatchStructureMismatchFault``.
        on_inhomogeneous_shape (Callable[[InhomogeneousBatchShapeFault], _R]): Handler for ``InhomogeneousBatchShapeFault``.
        on_unsupported_array (Callable[[UnsupportedArrayConversionFault], _R]): Handler for ``UnsupportedArrayConversionFault``.
        on_checkpoint_codec (Callable[[CheckpointCodecFault], _R]): Handler for ``CheckpointCodecFault``.
        on_checkpoint_mismatch (Callable[[CheckpointStateMismatchFault], _R]): Handler for ``CheckpointStateMismatchFault``.
        on_worker_serialization (Callable[[WorkerSerializationFault], _R]): Handler for ``WorkerSerializationFault``.
        on_worker_termination (Callable[[WorkerTerminationFault], _R]): Handler for ``WorkerTerminationFault``.
        on_batch_fault (Callable[[BatchGrainFault], _R]): Handler for ``BatchGrainFault``.

    Returns:
        _R: Eliminated result value produced by the matching branch handler.
    """
    match err:
        case IrUpstreamGrainFault():
            return on_ir_upstream(err)
        case CompilerUpstreamGrainFault():
            return on_compiler_upstream(err)
        case RefinedScalarFault():
            return on_refined_scalar(err)
        case ShardingBoundsFault():
            return on_sharding_bounds(err)
        case IndexOutOfBoundsFault():
            return on_index_out_of_bounds(err)
        case SamplerConfigurationFault():
            return on_sampler_config(err)
        case DataSourceConfigurationFault():
            return on_data_source_config(err)
        case FilterThresholdExceededFault():
            return on_filter_threshold(err)
        case FanOutExceededFault():
            return on_fan_out(err)
        case MixingWeightsFault():
            return on_mixing_weights(err)
        case BatchStructureMismatchFault():
            return on_batch_structure(err)
        case InhomogeneousBatchShapeFault():
            return on_inhomogeneous_shape(err)
        case UnsupportedArrayConversionFault():
            return on_unsupported_array(err)
        case CheckpointCodecFault():
            return on_checkpoint_codec(err)
        case CheckpointStateMismatchFault():
            return on_checkpoint_mismatch(err)
        case WorkerSerializationFault():
            return on_worker_serialization(err)
        case WorkerTerminationFault():
            return on_worker_termination(err)
        case batch_err:
            return on_batch_fault(batch_err)


def format_grain_error(err: GrainDomainError) -> str:
    """Format any ``GrainDomainError`` variant into its canonical upstream diagnostic string.

    Args:
        err (GrainDomainError): Domain error variant to render.

    Returns:
        str: Canonical human-readable diagnostic message.
    """
    match err:
        case IrUpstreamGrainFault(error=ir_err):
            return format_ir_domain_error(ir_err)
        case CompilerUpstreamGrainFault(error=comp_err):
            return format_compiler_domain_error(comp_err)
        case RefinedScalarFault(reason=reason):
            return reason
        case ShardingBoundsFault(reason=reason):
            return reason
        case IndexOutOfBoundsFault(container_name=name, index=idx, length=ln, message=msg):
            return msg if msg else f"{name} index {idx} out of range for length {ln}"
        case SamplerConfigurationFault(detail=detail):
            return detail
        case DataSourceConfigurationFault(detail=detail):
            return detail
        case FilterThresholdExceededFault(
            observed_ratio=ratio,
            total_filtered=filtered,
            total_seen=seen,
            threshold=thresh,
        ):
            return (
                f"Filtered ratio {ratio:.2f} ({filtered}/{seen}) reached or exceeded "
                f"filter_raise_threshold_ratio={thresh}"
            )
        case FanOutExceededFault(observed_fan_out=obs, max_fan_out=limit):
            return f"FlatMapIterDataset element fan-out {obs} exceeds max_fan_out {limit}"
        case MixingWeightsFault(detail=detail):
            return detail
        case BatchStructureMismatchFault(
            first_repr=first_repr,
            mismatched_positions=positions,
            mismatched_reprs=reprs,
        ):
            pos_list = list(positions)
            repr_body = ", ".join(reprs)
            return (
                f"Record structures do not match. Record at position 0 has "
                f"structure {first_repr}, while records at positions {pos_list} "
                f"have structures [{repr_body}]."
            )
        case InhomogeneousBatchShapeFault(expected_shape=exp, actual_shape=act):
            return f"inhomogeneous leaf shapes in batch: expected {exp}, got {act}"
        case UnsupportedArrayConversionFault(type_name=t_name):
            return f"Unsupported ArrayProtocol type for list conversion: {t_name}"
        case CheckpointCodecFault(reason=reason):
            return reason
        case CheckpointStateMismatchFault(field_name=field, expected=exp, actual=act, message=msg):
            return msg if msg else f"Checkpoint {field} {act} does not match expected {exp}"
        case WorkerSerializationFault(reason=reason):
            return reason
        case WorkerTerminationFault(exit_code=code):
            return f"Worker was terminated unexpectedly with exit code {code}"
        case batch_err:
            return "; ".join(format_grain_error(item) for item in batch_err.errors.to_tuple())


def _grain_error_eq(lhs: GrainDomainError, rhs: GrainDomainError) -> bool:
    """Compare two ``GrainDomainError`` values structurally using explicit upstream witnesses.

    Args:
        lhs (GrainDomainError): Left domain error value.
        rhs (GrainDomainError): Right domain error value.

    Returns:
        bool: True when both values represent the same variant with equal payloads.
    """
    match lhs:
        case IrUpstreamGrainFault(error=l_ir):
            return isinstance(rhs, IrUpstreamGrainFault) and IR_DOMAIN_ERROR_EQ.eq(l_ir, rhs.error)
        case CompilerUpstreamGrainFault(error=l_comp):
            return isinstance(rhs, CompilerUpstreamGrainFault) and COMPILER_DOMAIN_ERROR_EQ.eq(l_comp, rhs.error)
        case BatchGrainFault(errors=l_errs):
            if not isinstance(rhs, BatchGrainFault):
                return False
            l_tup = l_errs.to_tuple()
            r_tup = rhs.errors.to_tuple()
            return len(l_tup) == len(r_tup) and all(_grain_error_eq(a, b) for a, b in zip(l_tup, r_tup, strict=True))
        case _:
            return lhs == rhs


GRAIN_DOMAIN_ERROR_EQ: Eq[GrainDomainError] = Eq(eq=_grain_error_eq)
GRAIN_DOMAIN_ERROR_PRETTY: Pretty[GrainDomainError] = Pretty(render=format_grain_error)

__all__ = [
    "BatchGrainFault",
    "BatchStructureMismatchFault",
    "CheckpointCodecFault",
    "CheckpointStateMismatchFault",
    "CompilerUpstreamGrainFault",
    "DataSourceConfigurationFault",
    "FanOutExceededFault",
    "FilterThresholdExceededFault",
    "GRAIN_DOMAIN_ERROR_EQ",
    "GRAIN_DOMAIN_ERROR_PRETTY",
    "GrainDomainError",
    "IndexOutOfBoundsFault",
    "InhomogeneousBatchShapeFault",
    "IrUpstreamGrainFault",
    "MixingWeightsFault",
    "RefinedScalarFault",
    "SamplerConfigurationFault",
    "ShardingBoundsFault",
    "UnsupportedArrayConversionFault",
    "WorkerSerializationFault",
    "WorkerTerminationFault",
    "assert_never",
    "fold_grain_error",
    "format_grain_error",
]
