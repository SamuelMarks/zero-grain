"""Execution, reading, and multiprocessing option classes for zero-grain."""

from __future__ import annotations

import dataclasses
import enum
import logging
import sys

from ml_switcheroo_types import (
    Err,
    NonEmpty,
    NonNegativeInt,
    Ok,
    PositiveInt,
    Result,
    Valid,
    Validation,
    collect_unit_validations_ne,
    invalid_one,
)

from zero_grain._errors import FilterThresholdExceededFault, GrainDomainError
from zero_grain._exceptions import raise_grain_boundary, raise_grain_validation_boundary
from zero_grain._identifiers import (
    UnitIntervalRatio,
    parse_non_negative_field,
    parse_positive_field,
    parse_unit_interval_ratio,
)
from zero_grain._types import AbslLoggingModuleProtocol


def _emit_warning(msg: str) -> None:
    """Emit a warning message to both ``logging`` and ``absl.logging`` if loaded.

    Args:
        msg (str): Warning message text.
    """
    logging.warning(msg)
    absl_logging = sys.modules.get("absl.logging")
    if isinstance(absl_logging, AbslLoggingModuleProtocol):
        absl_logging.warning(msg)


def _result_to_unit_validation(
    res: Result[GrainDomainError, NonNegativeInt | PositiveInt | UnitIntervalRatio],
) -> Validation[NonEmpty[GrainDomainError], None]:
    """Lift a scalar ``Result`` into a unit ``Validation[NonEmpty[GrainDomainError], None]``.

    Args:
        res (Result[GrainDomainError, NonNegativeInt | PositiveInt | UnitIntervalRatio]):
            Pure smart-constructor result.

    Returns:
        Validation[NonEmpty[GrainDomainError], None]: ``Valid(None)`` or ``Invalid(NonEmpty)``.
    """
    if isinstance(res, Err):
        return invalid_one(res.error)
    return Valid(None)


def validate_read_options_pure(
    num_threads: int,
    prefetch_buffer_size: int,
) -> Validation[NonEmpty[GrainDomainError], None]:
    """Applicatively validate ``ReadOptions`` fields without raising exceptions.

    Args:
        num_threads (int): Candidate reader thread count.
        prefetch_buffer_size (int): Candidate per-worker prefetch buffer capacity.

    Returns:
        Validation[NonEmpty[GrainDomainError], None]: ``Valid(None)`` or accumulated ``Invalid``.
    """
    threads_res = parse_non_negative_field("num_threads", num_threads, reason="num_threads must be non-negative")
    buf_res = parse_non_negative_field(
        "prefetch_buffer_size",
        prefetch_buffer_size,
        reason="prefetch_buffer_size must be non-negative",
    )
    return collect_unit_validations_ne(
        (
            _result_to_unit_validation(threads_res),
            _result_to_unit_validation(buf_res),
        )
    )


def validate_multiprocessing_options_pure(
    num_workers: int,
    per_worker_buffer_size: int,
) -> Validation[NonEmpty[GrainDomainError], None]:
    """Applicatively validate ``MultiprocessingOptions`` fields without raising exceptions.

    Args:
        num_workers (int): Candidate worker process count.
        per_worker_buffer_size (int): Candidate per-worker output buffer size.

    Returns:
        Validation[NonEmpty[GrainDomainError], None]: ``Valid(None)`` or accumulated ``Invalid``.
    """
    workers_res = parse_non_negative_field("num_workers", num_workers, reason="num_workers must be non-negative")
    buf_res = parse_positive_field(
        "per_worker_buffer_size",
        per_worker_buffer_size,
        reason="per_worker_buffer_size must be at least 1",
    )
    return collect_unit_validations_ne(
        (
            _result_to_unit_validation(workers_res),
            _result_to_unit_validation(buf_res),
        )
    )


class ExecutionTrackingMode(enum.Enum):
    """Modes for tracking dataset pipeline execution statistics.

    Attributes:
        DISABLED (int): Execution statistics tracking disabled.
        STAGE_TIMING (int): Per-stage execution timing statistics enabled.
    """

    DISABLED = 1
    STAGE_TIMING = 2


def validate_dataset_options_pure(
    filter_warn_threshold_ratio: float | None,
    filter_raise_threshold_ratio: float | None,
    min_shm_size: int = 0,
) -> Validation[NonEmpty[GrainDomainError], None]:
    """Applicatively validate ``DatasetOptions`` filter threshold ratios and shared memory threshold.

    Args:
        filter_warn_threshold_ratio (float | None): Optional filter warning threshold ratio.
        filter_raise_threshold_ratio (float | None): Optional filter error threshold ratio.
        min_shm_size (int): Minimum byte size for shared memory array transfers (``>= 0``).

    Returns:
        Validation[NonEmpty[GrainDomainError], None]: ``Valid(None)`` or accumulated ``Invalid``.
    """
    checks: list[Validation[NonEmpty[GrainDomainError], None]] = [
        _result_to_unit_validation(
            parse_non_negative_field("min_shm_size", min_shm_size, reason="min_shm_size must be non-negative")
        )
    ]
    if filter_warn_threshold_ratio is not None:
        checks.append(
            _result_to_unit_validation(
                parse_unit_interval_ratio("filter_warn_threshold_ratio", filter_warn_threshold_ratio)
            )
        )
    if filter_raise_threshold_ratio is not None:
        checks.append(
            _result_to_unit_validation(
                parse_unit_interval_ratio("filter_raise_threshold_ratio", filter_raise_threshold_ratio)
            )
        )
    return collect_unit_validations_ne(checks)


def evaluate_filter_ratio_pure(
    total_seen: int,
    total_filtered: int,
    filter_warn_threshold_ratio: float | None,
    filter_raise_threshold_ratio: float | None,
) -> Result[GrainDomainError, str | None]:
    """Evaluate observed filter drop ratio purely into ``Ok(optional_warning_message)`` or ``Err``.

    Args:
        total_seen (int): Total number of candidate records evaluated.
        total_filtered (int): Number of candidate records dropped by the filter.
        filter_warn_threshold_ratio (float | None): Optional warning threshold in ``[0.0, 1.0]``.
        filter_raise_threshold_ratio (float | None): Optional error threshold in ``[0.0, 1.0]``.

    Returns:
        Result[GrainDomainError, str | None]:
            ``Err(FilterThresholdExceededFault)`` if raise threshold is met, ``Ok(warning)`` if warn
            threshold is met, else ``Ok(None)``.
    """
    if total_seen <= 0:
        return Ok(None)
    ratio = total_filtered / total_seen
    if filter_raise_threshold_ratio is not None and ratio >= filter_raise_threshold_ratio:
        return Err(
            FilterThresholdExceededFault(
                observed_ratio=ratio,
                total_filtered=total_filtered,
                total_seen=total_seen,
                threshold=filter_raise_threshold_ratio,
            )
        )
    if filter_warn_threshold_ratio is not None and ratio >= filter_warn_threshold_ratio:
        return Ok(
            f"Filtered ratio {ratio:.2f} ({total_filtered}/{total_seen}) reached or exceeded "
            f"filter_warn_threshold_ratio={filter_warn_threshold_ratio}"
        )
    return Ok(None)


@dataclasses.dataclass
class ReadOptions:
    """Options controlling multithreaded reading and prefetching from a data source.

    Attributes:
        num_threads (int): Number of reader threads per worker process.
        prefetch_buffer_size (int): Size of the per-worker read prefetch buffer.
    """

    num_threads: int = 16
    prefetch_buffer_size: int = 500

    def __post_init__(self) -> None:
        """Validate ``num_threads`` and ``prefetch_buffer_size`` after initialization."""
        raise_grain_validation_boundary(validate_read_options_pure(self.num_threads, self.prefetch_buffer_size))
        if 0 < self.prefetch_buffer_size < self.num_threads:
            msg = f"prefetch_buffer_size={self.prefetch_buffer_size} is smaller than num_threads={self.num_threads}"
            _emit_warning(msg)


@dataclasses.dataclass
class MultiprocessingOptions:
    """Options configuring worker processes for parallel pipeline execution.

    Attributes:
        num_workers (int): Number of child worker processes.
        per_worker_buffer_size (int): Output buffer size per worker.
        enable_profiling (bool): Whether worker profiling is enabled.
    """

    num_workers: int = 0
    per_worker_buffer_size: int = 1
    enable_profiling: bool = False

    def __post_init__(self) -> None:
        """Validate ``num_workers`` and ``per_worker_buffer_size`` after initialization."""
        raise_grain_validation_boundary(
            validate_multiprocessing_options_pure(self.num_workers, self.per_worker_buffer_size)
        )


@dataclasses.dataclass
class DatasetOptions:
    """Execution options for ``MapDataset`` and ``IterDataset`` pipelines.

    Attributes:
        filter_warn_threshold_ratio (float | None): Ratio of filtered elements triggering a warning in ``[0.0, 1.0]``.
        filter_raise_threshold_ratio (float | None): Ratio of filtered elements triggering an error in ``[0.0, 1.0]``.
        execution_tracking_mode (ExecutionTrackingMode): Execution statistics tracking mode.
        min_shm_size (int): Minimum payload byte size before using shared memory transport.
    """

    filter_warn_threshold_ratio: float | None = 0.9
    filter_raise_threshold_ratio: float | None = 1.0
    execution_tracking_mode: ExecutionTrackingMode = ExecutionTrackingMode.DISABLED
    min_shm_size: int = 0

    def __post_init__(self) -> None:
        """Validate filter warning/error threshold ratios and ``min_shm_size``."""
        raise_grain_validation_boundary(
            validate_dataset_options_pure(
                self.filter_warn_threshold_ratio,
                self.filter_raise_threshold_ratio,
                self.min_shm_size,
            )
        )

    def check_filter_ratio(self, total_seen: int, total_filtered: int) -> None:
        """Validate observed filter drop ratio against configured warn and raise thresholds.

        Args:
            total_seen (int): Total number of candidate records evaluated.
            total_filtered (int): Number of candidate records dropped by the filter.
        """
        warn_msg = raise_grain_boundary(
            evaluate_filter_ratio_pure(
                total_seen=total_seen,
                total_filtered=total_filtered,
                filter_warn_threshold_ratio=self.filter_warn_threshold_ratio,
                filter_raise_threshold_ratio=self.filter_raise_threshold_ratio,
            )
        )
        if warn_msg is not None:
            _emit_warning(warn_msg)


@dataclasses.dataclass
class DataLoaderOptions:
    """Configuration container for ``DataLoader`` initialization.

    Attributes:
        worker_count (int): Number of worker processes.
        read_options (ReadOptions | None): Reader threading options.
    """

    worker_count: int = 0
    read_options: ReadOptions | None = None


@dataclasses.dataclass
class LoadOptions:
    """Configuration options for the ``load`` convenience function.

    Attributes:
        num_epochs (int | None): Number of epochs to iterate.
        shuffle (bool): Whether to shuffle records.
        seed (int | None): Random seed for shuffling.
        batch_size (int | None): Optional batch size.
        drop_remainder (bool): Whether to drop incomplete final batches.
        worker_count (int | None): Number of worker processes.
        read_options (ReadOptions | None): Reader threading options.
    """

    num_epochs: int | None = None
    shuffle: bool = False
    seed: int | None = None
    batch_size: int | None = None
    drop_remainder: bool = False
    worker_count: int | None = 0
    read_options: ReadOptions | None = None


__all__ = [
    "DataLoaderOptions",
    "DatasetOptions",
    "ExecutionTrackingMode",
    "LoadOptions",
    "MultiprocessingOptions",
    "ReadOptions",
    "evaluate_filter_ratio_pure",
    "validate_dataset_options_pure",
    "validate_multiprocessing_options_pure",
    "validate_read_options_pure",
]
