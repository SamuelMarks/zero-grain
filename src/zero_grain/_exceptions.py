"""Imperative boundary exception projection for pure ``GrainDomainError`` outcomes."""

from __future__ import annotations

from typing import TypeVar

from ml_switcheroo_compiler.core.errors import CompilerDomainError
from ml_switcheroo_ir import NonEmpty, Ok, Result, Valid, Validation

from zero_grain._errors import (
    BatchGrainFault,
    BatchStructureMismatchFault,
    CompilerUpstreamGrainFault,
    GrainDomainError,
    IndexOutOfBoundsFault,
    RefinedScalarFault,
    SamplerConfigurationFault,
    UnsupportedArrayConversionFault,
    WorkerTerminationFault,
    format_grain_error,
)

_T = TypeVar("_T")


def to_grain_boundary_exception(
    err: GrainDomainError,
) -> ValueError | TypeError | IndexError | RuntimeError:
    """Map a pure ``GrainDomainError`` value to its exact upstream Python boundary exception.

    Args:
        err (GrainDomainError): Closed domain error value to project.

    Returns:
        ValueError | TypeError | IndexError | RuntimeError: Concrete Python exception instance.
    """
    msg = format_grain_error(err)
    match err:
        case IndexOutOfBoundsFault():
            return IndexError(msg)
        case BatchStructureMismatchFault() | UnsupportedArrayConversionFault():
            return TypeError(msg)
        case RefinedScalarFault(is_type_error=is_type) | SamplerConfigurationFault(is_type_error=is_type):
            return TypeError(msg) if is_type else ValueError(msg)
        case WorkerTerminationFault():
            return RuntimeError(msg)
        case BatchGrainFault(errors=errs):
            primary_exc = to_grain_boundary_exception(errs.head)
            if isinstance(primary_exc, TypeError):
                return TypeError(msg)
            if isinstance(primary_exc, IndexError):
                return IndexError(msg)
            if isinstance(primary_exc, RuntimeError):
                return RuntimeError(msg)
            return ValueError(msg)
        case _:
            return ValueError(msg)


def raise_grain_boundary(result: Result[GrainDomainError, _T]) -> _T:
    """Unwrap ``Ok(value)`` or raise ``to_grain_boundary_exception(err)`` at a public API boundary.

    Args:
        result (Result[GrainDomainError, _T]): Pure monadic computation outcome.

    Returns:
        _T: Unwrapped success value when ``result`` is ``Ok``.

    Raises:
        ValueError: When ``result`` is an ``Err`` projecting to ``ValueError``.
        TypeError: When ``result`` is an ``Err`` projecting to ``TypeError``.
        IndexError: When ``result`` is an ``Err`` projecting to ``IndexError``.
        RuntimeError: When ``result`` is an ``Err`` projecting to ``RuntimeError``.
    """
    match result:
        case Ok(value=val):
            return val
        case err_case:
            raise to_grain_boundary_exception(err_case.error)


def raise_compiler_boundary(result: Result[CompilerDomainError, _T]) -> _T:
    """Unwrap ``Ok(value)`` or wrap ``Err(CompilerDomainError)`` into ``CompilerUpstreamGrainFault`` and raise.

    Args:
        result (Result[CompilerDomainError, _T]): Pure compiler contract outcome.

    Returns:
        _T: Unwrapped value when ``result`` is ``Ok``.

    Raises:
        ValueError: When ``result`` is an ``Err(CompilerDomainError)``.
    """
    match result:
        case Ok(value=val):
            return val
        case err_case:
            raise to_grain_boundary_exception(CompilerUpstreamGrainFault(err_case.error))


def raise_grain_validation_boundary(
    validation: Validation[NonEmpty[GrainDomainError], _T],
) -> _T:
    """Unwrap ``Valid(value)`` or project ``Invalid(errors)`` at a public API boundary.

    Args:
        validation (Validation[NonEmpty[GrainDomainError], _T]): Pure applicative validation outcome.

    Returns:
        _T: Unwrapped validated value when ``validation`` is ``Valid``.

    Raises:
        ValueError: When ``validation`` is ``Invalid`` and projects to ``ValueError``.
        TypeError: When ``validation`` is ``Invalid`` and projects to ``TypeError``.
        IndexError: When ``validation`` is ``Invalid`` and projects to ``IndexError``.
        RuntimeError: When ``validation`` is ``Invalid`` and projects to ``RuntimeError``.
    """
    match validation:
        case Valid(value=val):
            return val
        case inv_case:
            errs = inv_case.errors
            if not errs.tail:
                raise to_grain_boundary_exception(errs.head)
            raise to_grain_boundary_exception(BatchGrainFault(errors=errs))


__all__ = [
    "raise_compiler_boundary",
    "raise_grain_boundary",
    "raise_grain_validation_boundary",
    "to_grain_boundary_exception",
]
