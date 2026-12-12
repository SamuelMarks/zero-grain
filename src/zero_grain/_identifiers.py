"""Refined ``NewType`` domain identifiers, total smart constructors, and ordering/hashing witnesses."""

from __future__ import annotations

import math
from typing import NewType

from ml_switcheroo_ir import (
    Eq,
    Err,
    HashableWitness,
    NonBoolInt,
    NonNegativeInt,
    Ok,
    Ord,
    Ordering,
    PositiveInt,
    Result,
    is_non_bool_int,
)
from ml_switcheroo_ir.identifiers import (
    NON_BOOL_INT_HASH,
    NON_BOOL_INT_ORD,
    parse_non_negative_int,
    parse_positive_int,
)
from ml_switcheroo_ir.typeclasses.algebra import (
    STR_HASH,
    STR_ORD,
    contramap_hash,
    contramap_ord,
)

from zero_grain._errors import GrainDomainError, RefinedScalarFault

SeedU32 = NewType("SeedU32", NonNegativeInt)
FeistelRounds = NewType("FeistelRounds", PositiveInt)
NonZeroStep = NewType("NonZeroStep", NonBoolInt)
UnitIntervalRatio = NewType("UnitIntervalRatio", float)
WorkerId = NewType("WorkerId", NonNegativeInt)
RecordIndex = NewType("RecordIndex", NonNegativeInt)
RecordKey = NewType("RecordKey", NonNegativeInt)
EpochCount = NewType("EpochCount", PositiveInt)
ShmSegmentName = NewType("ShmSegmentName", str)

_MAX_U32_EXCLUSIVE = 2**32
_MIN_FEISTEL_ROUNDS = 4
_MAX_FEISTEL_ROUNDS = 1024


def _compare_float(lhs: float, rhs: float) -> Ordering:
    """Compare two finite floating-point numbers deterministically.

    Args:
        lhs (float): Left floating-point operand.
        rhs (float): Right floating-point operand.

    Returns:
        Ordering: ``Ordering.LT``, ``Ordering.EQ``, or ``Ordering.GT``.
    """
    if lhs < rhs:
        return Ordering.LT
    if lhs > rhs:
        return Ordering.GT
    return Ordering.EQ


_FLOAT_EQ: Eq[float] = Eq(eq=lambda a, b: a == b)
_FLOAT_ORD: Ord[float] = Ord(eq_witness=_FLOAT_EQ, compare=_compare_float)
_FLOAT_HASH: HashableWitness[float] = HashableWitness(eq_witness=_FLOAT_EQ, hash_value=hash)


def as_non_negative_int(value: int) -> NonNegativeInt:
    """Clamp an internal non-boolean integer to ``NonNegativeInt(NonBoolInt(...))``.

    Args:
        value (int): Internal integer count or offset.

    Returns:
        NonNegativeInt: Refined non-negative integer value.
    """
    clamped = 0 if isinstance(value, bool) or value < 0 else value
    return NonNegativeInt(NonBoolInt(clamped))


SEED_U32_ORD: Ord[SeedU32] = contramap_ord(NON_BOOL_INT_ORD, lambda s: NonBoolInt(int(s)))
SEED_U32_EQ: Eq[SeedU32] = SEED_U32_ORD.eq_witness
SEED_U32_HASH: HashableWitness[SeedU32] = contramap_hash(NON_BOOL_INT_HASH, lambda s: NonBoolInt(int(s)))

FEISTEL_ROUNDS_ORD: Ord[FeistelRounds] = contramap_ord(NON_BOOL_INT_ORD, lambda r: NonBoolInt(int(r)))
FEISTEL_ROUNDS_EQ: Eq[FeistelRounds] = FEISTEL_ROUNDS_ORD.eq_witness
FEISTEL_ROUNDS_HASH: HashableWitness[FeistelRounds] = contramap_hash(NON_BOOL_INT_HASH, lambda r: NonBoolInt(int(r)))

NON_ZERO_STEP_ORD: Ord[NonZeroStep] = contramap_ord(NON_BOOL_INT_ORD, lambda s: NonBoolInt(int(s)))
NON_ZERO_STEP_EQ: Eq[NonZeroStep] = NON_ZERO_STEP_ORD.eq_witness
NON_ZERO_STEP_HASH: HashableWitness[NonZeroStep] = contramap_hash(NON_BOOL_INT_HASH, lambda s: NonBoolInt(int(s)))

UNIT_INTERVAL_RATIO_ORD: Ord[UnitIntervalRatio] = contramap_ord(_FLOAT_ORD, float)
UNIT_INTERVAL_RATIO_EQ: Eq[UnitIntervalRatio] = UNIT_INTERVAL_RATIO_ORD.eq_witness
UNIT_INTERVAL_RATIO_HASH: HashableWitness[UnitIntervalRatio] = contramap_hash(_FLOAT_HASH, float)

WORKER_ID_ORD: Ord[WorkerId] = contramap_ord(NON_BOOL_INT_ORD, lambda w: NonBoolInt(int(w)))
WORKER_ID_EQ: Eq[WorkerId] = WORKER_ID_ORD.eq_witness
WORKER_ID_HASH: HashableWitness[WorkerId] = contramap_hash(NON_BOOL_INT_HASH, lambda w: NonBoolInt(int(w)))

RECORD_INDEX_ORD: Ord[RecordIndex] = contramap_ord(NON_BOOL_INT_ORD, lambda i: NonBoolInt(int(i)))
RECORD_INDEX_EQ: Eq[RecordIndex] = RECORD_INDEX_ORD.eq_witness
RECORD_INDEX_HASH: HashableWitness[RecordIndex] = contramap_hash(NON_BOOL_INT_HASH, lambda i: NonBoolInt(int(i)))

RECORD_KEY_ORD: Ord[RecordKey] = contramap_ord(NON_BOOL_INT_ORD, lambda k: NonBoolInt(int(k)))
RECORD_KEY_EQ: Eq[RecordKey] = RECORD_KEY_ORD.eq_witness
RECORD_KEY_HASH: HashableWitness[RecordKey] = contramap_hash(NON_BOOL_INT_HASH, lambda k: NonBoolInt(int(k)))

EPOCH_COUNT_ORD: Ord[EpochCount] = contramap_ord(NON_BOOL_INT_ORD, lambda e: NonBoolInt(int(e)))
EPOCH_COUNT_EQ: Eq[EpochCount] = EPOCH_COUNT_ORD.eq_witness
EPOCH_COUNT_HASH: HashableWitness[EpochCount] = contramap_hash(NON_BOOL_INT_HASH, lambda e: NonBoolInt(int(e)))

SHM_SEGMENT_NAME_ORD: Ord[ShmSegmentName] = contramap_ord(STR_ORD, str)
SHM_SEGMENT_NAME_EQ: Eq[ShmSegmentName] = SHM_SEGMENT_NAME_ORD.eq_witness
SHM_SEGMENT_NAME_HASH: HashableWitness[ShmSegmentName] = contramap_hash(STR_HASH, str)


def parse_positive_field(
    field_name: str,
    value: int,
    reason: str | None = None,
) -> Result[GrainDomainError, PositiveInt]:
    """Validate that ``value`` is a positive non-boolean integer (``>= 1``).

    Args:
        field_name (str): Parameter or option field name for diagnostics.
        value (int): Candidate integer value.
        reason (str | None): Optional custom failure message override.

    Returns:
        Result[GrainDomainError, PositiveInt]: ``Ok(PositiveInt)`` or ``Err(RefinedScalarFault)``.
    """
    if not is_non_bool_int(value):
        return Err(
            RefinedScalarFault(
                field_name=field_name,
                raw_value=str(value),
                reason=f"{field_name} must be an integer, got {value!r}",
                is_type_error=True,
            )
        )
    parsed = parse_positive_int(value)
    if isinstance(parsed, Err):
        msg = reason if reason is not None else f"{field_name} must be positive, got {value}"
        return Err(RefinedScalarFault(field_name=field_name, raw_value=value, reason=msg))
    return Ok(parsed.value)


def parse_non_negative_field(
    field_name: str,
    value: int,
    reason: str | None = None,
) -> Result[GrainDomainError, NonNegativeInt]:
    """Validate that ``value`` is a non-negative non-boolean integer (``>= 0``).

    Args:
        field_name (str): Parameter or option field name for diagnostics.
        value (int): Candidate integer value.
        reason (str | None): Optional custom failure message override.

    Returns:
        Result[GrainDomainError, NonNegativeInt]: ``Ok(NonNegativeInt)`` or ``Err(RefinedScalarFault)``.
    """
    if not is_non_bool_int(value):
        return Err(
            RefinedScalarFault(
                field_name=field_name,
                raw_value=str(value),
                reason=f"{field_name} must be an integer, got {value!r}",
                is_type_error=True,
            )
        )
    parsed = parse_non_negative_int(value)
    if isinstance(parsed, Err):
        msg = reason if reason is not None else f"{field_name} must be non-negative, got {value}"
        return Err(RefinedScalarFault(field_name=field_name, raw_value=value, reason=msg))
    return Ok(parsed.value)


def parse_seed_u32(value: int) -> Result[GrainDomainError, SeedU32]:
    """Validate that ``value`` is a 32-bit unsigned non-boolean integer in ``[0, 2**32)``.

    Args:
        value (int): Candidate integer seed value.

    Returns:
        Result[GrainDomainError, SeedU32]: ``Ok(SeedU32)`` or ``Err(RefinedScalarFault)``.
    """
    if not is_non_bool_int(value):
        return Err(
            RefinedScalarFault(
                field_name="seed",
                raw_value=str(value),
                reason="seed must be an integer",
                is_type_error=True,
            )
        )
    if value < 0 or value >= _MAX_U32_EXCLUSIVE:
        return Err(
            RefinedScalarFault(
                field_name="seed",
                raw_value=value,
                reason="seed must be a 32-bit unsigned integer in [0, 2**32)",
            )
        )
    return Ok(SeedU32(NonNegativeInt(value)))


def parse_feistel_rounds(rounds: int) -> Result[GrainDomainError, FeistelRounds]:
    """Validate that ``rounds`` is an even non-boolean integer in ``[4, 1024]``.

    Args:
        rounds (int): Candidate Simon Feistel cipher round count.

    Returns:
        Result[GrainDomainError, FeistelRounds]: ``Ok(FeistelRounds)`` or ``Err(RefinedScalarFault)``.
    """
    if not is_non_bool_int(rounds):
        return Err(
            RefinedScalarFault(
                field_name="rounds",
                raw_value=str(rounds),
                reason="rounds must be an integer",
                is_type_error=True,
            )
        )
    if rounds < _MIN_FEISTEL_ROUNDS or rounds > _MAX_FEISTEL_ROUNDS or rounds % 2 != 0:
        return Err(
            RefinedScalarFault(
                field_name="rounds",
                raw_value=rounds,
                reason=f"rounds must be an even integer in [4, 1024], got {rounds}",
            )
        )
    return Ok(FeistelRounds(PositiveInt(rounds)))


def parse_non_zero_step(step: int) -> Result[GrainDomainError, NonZeroStep]:
    """Validate that ``step`` is a non-zero non-boolean integer.

    Args:
        step (int): Candidate range step increment.

    Returns:
        Result[GrainDomainError, NonZeroStep]: ``Ok(NonZeroStep)`` or ``Err(RefinedScalarFault)``.
    """
    if not is_non_bool_int(step):
        return Err(
            RefinedScalarFault(
                field_name="step",
                raw_value=str(step),
                reason="RangeDataSource step must be an integer",
                is_type_error=True,
            )
        )
    if step == 0:
        return Err(
            RefinedScalarFault(
                field_name="step",
                raw_value=step,
                reason="RangeDataSource step must not be zero",
            )
        )
    return Ok(NonZeroStep(step))


def parse_unit_interval_ratio(
    field_name: str,
    ratio: float,
) -> Result[GrainDomainError, UnitIntervalRatio]:
    """Validate that ``ratio`` is a finite floating-point number in ``[0.0, 1.0]``.

    Args:
        field_name (str): Option field name for error reporting.
        ratio (float): Candidate ratio in ``[0.0, 1.0]``.

    Returns:
        Result[GrainDomainError, UnitIntervalRatio]: ``Ok(UnitIntervalRatio)`` or ``Err(RefinedScalarFault)``.
    """
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
        return Err(
            RefinedScalarFault(
                field_name=field_name,
                raw_value=str(ratio),
                reason=f"{field_name} must be a float in [0.0, 1.0], got {ratio!r}",
                is_type_error=True,
            )
        )
    as_float = float(ratio)
    if not math.isfinite(as_float) or not (0.0 <= as_float <= 1.0):
        return Err(
            RefinedScalarFault(
                field_name=field_name,
                raw_value=as_float,
                reason=f"{field_name} must be in [0.0, 1.0], got {ratio}",
            )
        )
    return Ok(UnitIntervalRatio(as_float))


def parse_worker_id(value: int) -> Result[GrainDomainError, WorkerId]:
    """Validate a non-negative worker stream identifier ``WorkerId``.

    Args:
        value (int): Candidate zero-based worker identifier.

    Returns:
        Result[GrainDomainError, WorkerId]: ``Ok(WorkerId)`` or ``Err(RefinedScalarFault)``.
    """
    res = parse_non_negative_field("worker_id", value)
    if isinstance(res, Err):
        return res
    return Ok(WorkerId(res.value))


def parse_record_index(value: int) -> Result[GrainDomainError, RecordIndex]:
    """Validate a non-negative logical dataset ``RecordIndex``.

    Args:
        value (int): Candidate non-negative record step index.

    Returns:
        Result[GrainDomainError, RecordIndex]: ``Ok(RecordIndex)`` or ``Err(RefinedScalarFault)``.
    """
    res = parse_non_negative_field("index", value)
    if isinstance(res, Err):
        return res
    return Ok(RecordIndex(res.value))


def parse_record_key(value: int) -> Result[GrainDomainError, RecordKey]:
    """Validate a non-negative backing data source ``RecordKey``.

    Args:
        value (int): Candidate non-negative data source key.

    Returns:
        Result[GrainDomainError, RecordKey]: ``Ok(RecordKey)`` or ``Err(RefinedScalarFault)``.
    """
    res = parse_non_negative_field("record_key", value)
    if isinstance(res, Err):
        return res
    return Ok(RecordKey(res.value))


def parse_epoch_count(value: int) -> Result[GrainDomainError, EpochCount]:
    """Validate a positive ``EpochCount`` (``>= 1``).

    Args:
        value (int): Candidate epoch repetition count.

    Returns:
        Result[GrainDomainError, EpochCount]: ``Ok(EpochCount)`` or ``Err(RefinedScalarFault)``.
    """
    res = parse_positive_field("num_epochs", value)
    if isinstance(res, Err):
        return res
    return Ok(EpochCount(res.value))


def parse_shm_segment_name(name: str) -> Result[GrainDomainError, ShmSegmentName]:
    """Validate a non-empty POSIX shared memory segment identifier ``ShmSegmentName``.

    Args:
        name (str): Candidate shared memory segment name.

    Returns:
        Result[GrainDomainError, ShmSegmentName]: ``Ok(ShmSegmentName)`` or ``Err(RefinedScalarFault)``.
    """
    if not name or not name.strip() or chr(0) in name:
        return Err(
            RefinedScalarFault(
                field_name="shm_segment_name",
                raw_value=name,
                reason="Shared memory segment name must be non-empty",
            )
        )
    return Ok(ShmSegmentName(name))


__all__ = [
    "EPOCH_COUNT_EQ",
    "EPOCH_COUNT_HASH",
    "EPOCH_COUNT_ORD",
    "EpochCount",
    "FEISTEL_ROUNDS_EQ",
    "FEISTEL_ROUNDS_HASH",
    "FEISTEL_ROUNDS_ORD",
    "FeistelRounds",
    "NON_ZERO_STEP_EQ",
    "NON_ZERO_STEP_HASH",
    "NON_ZERO_STEP_ORD",
    "NonZeroStep",
    "RECORD_INDEX_EQ",
    "RECORD_INDEX_HASH",
    "RECORD_INDEX_ORD",
    "RECORD_KEY_EQ",
    "RECORD_KEY_HASH",
    "RECORD_KEY_ORD",
    "RecordIndex",
    "RecordKey",
    "SEED_U32_EQ",
    "SEED_U32_HASH",
    "SEED_U32_ORD",
    "SHM_SEGMENT_NAME_EQ",
    "SHM_SEGMENT_NAME_HASH",
    "SHM_SEGMENT_NAME_ORD",
    "SeedU32",
    "ShmSegmentName",
    "UNIT_INTERVAL_RATIO_EQ",
    "UNIT_INTERVAL_RATIO_HASH",
    "UNIT_INTERVAL_RATIO_ORD",
    "UnitIntervalRatio",
    "WORKER_ID_EQ",
    "WORKER_ID_HASH",
    "WORKER_ID_ORD",
    "WorkerId",
    "as_non_negative_int",
    "parse_epoch_count",
    "parse_feistel_rounds",
    "parse_non_negative_field",
    "parse_non_zero_step",
    "parse_positive_field",
    "parse_record_index",
    "parse_record_key",
    "parse_seed_u32",
    "parse_shm_segment_name",
    "parse_unit_interval_ratio",
    "parse_worker_id",
]
