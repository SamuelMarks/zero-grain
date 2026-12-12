"""Orbax-compatible checkpoint handler, frozen CheckpointState ADT, JsonCodec, and CheckedIso witnesses."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TypeVar

import zero_chex
from ml_switcheroo_compiler.contracts import CheckedIso
from ml_switcheroo_compiler.core.errors import (
    ArchiveCodecFault,
    CompilerDomainError,
    InvariantViolationFault,
)
from ml_switcheroo_compiler.serialization.codecs import UTF8_BYTES_STR_CODEC
from ml_switcheroo_ir import (
    Codec,
    CodecError,
    Eq,
    Err,
    Invalid,
    JsonCodec,
    NonEmpty,
    NonNegativeInt,
    Ok,
    Ordering,
    Pretty,
    Result,
    Valid,
    Validation,
    collect_unit_validations_ne,
    invalid_one,
    is_non_bool_int,
)
from ml_switcheroo_ir.typeclasses.codec import JsonValue as IrJsonValue
from ml_switcheroo_ir.typeclasses.codec import compose_codec
from zero_orbax.checkpoint import (
    AsyncCheckpointHandler,
    CheckpointHandlerRegistry,
    DefaultCheckpointHandlerRegistry,
    _CheckpointArgsBase,
)
from zero_orbax.checkpoint import args as orbax_args
from zero_orbax.core import AtomicWrite, FileSystemIO
from zero_orbax.types import GrainIteratorProtocol, PathLike, PyTree
from zero_orbax.types import JsonValue as OrbaxJsonValue

from zero_grain._errors import (
    CheckpointCodecFault,
    CheckpointStateMismatchFault,
    GrainDomainError,
)
from zero_grain._exceptions import raise_grain_boundary, raise_grain_validation_boundary
from zero_grain._identifiers import WORKER_ID_ORD, WorkerId, as_non_negative_int
from zero_grain._types import CheckpointStateDict, ElementTree

_V_co = TypeVar("_V_co", covariant=True)


def _sort_worker_indices(
    entries: tuple[tuple[WorkerId, int], ...],
) -> tuple[tuple[WorkerId, int], ...]:
    """Insertion-sort ``(WorkerId, last_seen_index)`` pairs deterministically using ``WORKER_ID_ORD``.

    Args:
        entries (tuple[tuple[WorkerId, int], ...]): Unsorted worker index pairs.

    Returns:
        tuple[tuple[WorkerId, int], ...]: Worker index pairs ordered ascending by ``WORKER_ID_ORD``.
    """
    ordered: list[tuple[WorkerId, int]] = []
    for candidate in entries:
        pos = len(ordered)
        while pos > 0 and WORKER_ID_ORD.compare(candidate[0], ordered[pos - 1][0]) is Ordering.LT:
            pos -= 1
        ordered.insert(pos, candidate)
    return tuple(ordered)


@dataclass(frozen=True, slots=True)
class CheckpointState:
    """Immutable algebraic representation of a serialized Grain iterator checkpoint.

    Attributes:
        version (NonNegativeInt): Checkpoint format schema version (canonical ``2``).
        last_seen_indices (tuple[tuple[WorkerId, int], ...]):
            Deterministically sorted ``(worker_id, last_seen_index)`` pairs.
        last_worker_index (int): Index of the worker stream that emitted the most recent element.
        worker_count (NonNegativeInt): Number of configured worker processes.
        sampler_repr (str): Canonical ``repr`` of the iterator's ``Sampler``.
        data_source_repr (str): Canonical ``repr`` of the iterator's ``RandomAccessDataSource``.
    """

    version: NonNegativeInt = as_non_negative_int(2)
    last_seen_indices: tuple[tuple[WorkerId, int], ...] = ()
    last_worker_index: int = -1
    worker_count: NonNegativeInt = as_non_negative_int(0)
    sampler_repr: str = ""
    data_source_repr: str = ""


def _render_checkpoint_state(state: CheckpointState) -> str:
    """Format ``state`` into the canonical multi-line ``PyGrainDatasetIterator(state={...})`` string.

    Args:
        state (CheckpointState): Frozen checkpoint state value.

    Returns:
        str: Canonical multi-line formatted iterator state string.
    """
    ordered = _sort_worker_indices(state.last_seen_indices)
    lines = [
        "PyGrainDatasetIterator(state={",
        f'    "version": {int(state.version)},',
        '    "last_seen_indices": {',
    ]
    for idx, (w_id, seen) in enumerate(ordered):
        comma = "," if idx < len(ordered) - 1 else ""
        lines.append(f'        "{int(w_id)}": {seen}{comma}')
    lines.append("    },")
    lines.append(f'    "last_worker_index": {state.last_worker_index},')
    lines.append(f'    "worker_count": {int(state.worker_count)},')
    lines.append(f'    "sampler": "{state.sampler_repr}",')
    lines.append(f'    "data_source": "{state.data_source_repr}"')
    lines.append("})")
    return chr(10).join(lines)


def _checkpoint_state_eq(lhs: CheckpointState, rhs: CheckpointState) -> bool:
    """Compare two ``CheckpointState`` values structurally up to canonical worker index ordering.

    Args:
        lhs (CheckpointState): First checkpoint state.
        rhs (CheckpointState): Second checkpoint state.

    Returns:
        bool: True when all fields and canonicalized worker index maps match.
    """
    return (
        int(lhs.version) == int(rhs.version)
        and _sort_worker_indices(lhs.last_seen_indices) == _sort_worker_indices(rhs.last_seen_indices)
        and lhs.last_worker_index == rhs.last_worker_index
        and int(lhs.worker_count) == int(rhs.worker_count)
        and lhs.sampler_repr == rhs.sampler_repr
        and lhs.data_source_repr == rhs.data_source_repr
    )


CHECKPOINT_STATE_EQ: Eq[CheckpointState] = Eq(eq=_checkpoint_state_eq)
CHECKPOINT_STATE_PRETTY: Pretty[CheckpointState] = Pretty(render=_render_checkpoint_state)


def _encode_checkpoint_state_json(state: CheckpointState) -> IrJsonValue:
    """Encode a ``CheckpointState`` into a JSON-compatible dictionary value.

    Args:
        state (CheckpointState): Frozen checkpoint state to serialize.

    Returns:
        IrJsonValue: JSON object payload matching upstream Grain wire format.
    """
    indices_obj: dict[str, IrJsonValue] = {
        str(int(w_id)): int(seen) for w_id, seen in _sort_worker_indices(state.last_seen_indices)
    }
    return {
        "version": int(state.version),
        "last_seen_indices": indices_obj,
        "last_worker_index": int(state.last_worker_index),
        "worker_count": int(state.worker_count),
        "sampler": state.sampler_repr,
        "data_source": state.data_source_repr,
    }


def _decode_checkpoint_state_json(raw: IrJsonValue) -> Result[CodecError, CheckpointState]:
    """Decode a ``JsonValue`` payload into a validated ``CheckpointState`` with path breadcrumbs.

    Args:
        raw (IrJsonValue): Parsed JSON wire payload.

    Returns:
        Result[CodecError, CheckpointState]: ``Ok(CheckpointState)`` or ``Err(CodecError)``.
    """
    if not isinstance(raw, Mapping):
        return Err(
            CodecError(
                path=(),
                expected="JSON object",
                actual_description=str(type(raw)),
                message="Checkpoint payload must be a JSON object.",
            )
        )
    ver_raw = raw.get("version", 2)
    if not is_non_bool_int(ver_raw) or ver_raw < 0:
        return Err(
            CodecError(
                path=("version",),
                expected="non-negative integer",
                actual_description=repr(ver_raw),
                message=f"Checkpoint version must be non-negative, got {ver_raw}",
            )
        )
    indices_raw = raw.get("last_seen_indices")
    if not isinstance(indices_raw, Mapping):
        return Err(
            CodecError(
                path=("last_seen_indices",),
                expected="JSON object mapping worker id strings to integers",
                actual_description=repr(indices_raw),
                message="Checkpoint last_seen_indices must be a dict",
            )
        )
    parsed_pairs: list[tuple[WorkerId, int]] = []
    for k_str, v_val in indices_raw.items():
        if not k_str.isdigit():
            return Err(
                CodecError(
                    path=("last_seen_indices", str(k_str)),
                    expected="non-negative integer worker id string",
                    actual_description=repr(k_str),
                    message=f"Invalid worker id key {k_str!r}",
                )
            )
        if not is_non_bool_int(v_val):
            return Err(
                CodecError(
                    path=("last_seen_indices", k_str),
                    expected="integer last_seen_index",
                    actual_description=repr(v_val),
                    message=f"Invalid last_seen_index {v_val!r} for worker {k_str}",
                )
            )
        parsed_pairs.append((WorkerId(as_non_negative_int(int(k_str))), int(v_val)))

    last_w_raw = raw.get("last_worker_index", -1)
    if not is_non_bool_int(last_w_raw):
        return Err(
            CodecError(
                path=("last_worker_index",),
                expected="integer",
                actual_description=repr(last_w_raw),
                message="last_worker_index must be an integer",
            )
        )
    w_cnt_raw = raw.get("worker_count", 0)
    if not is_non_bool_int(w_cnt_raw) or w_cnt_raw < 0:
        return Err(
            CodecError(
                path=("worker_count",),
                expected="non-negative integer",
                actual_description=repr(w_cnt_raw),
                message=f"worker_count must be non-negative, got {w_cnt_raw!r}",
            )
        )
    sampler_raw = raw.get("sampler", "")
    source_raw = raw.get("data_source", "")
    if not isinstance(sampler_raw, str) or not isinstance(source_raw, str):
        return Err(
            CodecError(
                path=("sampler" if not isinstance(sampler_raw, str) else "data_source",),
                expected="string",
                actual_description=repr(sampler_raw if not isinstance(sampler_raw, str) else source_raw),
                message="sampler and data_source fields must be strings",
            )
        )
    return Ok(
        CheckpointState(
            version=NonNegativeInt(ver_raw),
            last_seen_indices=_sort_worker_indices(tuple(parsed_pairs)),
            last_worker_index=int(last_w_raw),
            worker_count=NonNegativeInt(w_cnt_raw),
            sampler_repr=sampler_raw,
            data_source_repr=source_raw,
        )
    )


def _encode_json_text(val: IrJsonValue) -> str:
    """Serialize a ``JsonValue`` into deterministically indented JSON text.

    Args:
        val (IrJsonValue): JSON value to format.

    Returns:
        str: Formatted JSON string.
    """
    return json.dumps(val, indent=2)


def _decode_json_text(text: str) -> Result[CodecError, IrJsonValue]:
    """Parse raw JSON text into a ``JsonValue`` wrapped in ``Result``.

    Args:
        text (str): Raw UTF-8 JSON string.

    Returns:
        Result[CodecError, IrJsonValue]: ``Ok(JsonValue)`` or ``Err(CodecError)``.
    """
    try:
        loaded: IrJsonValue = json.loads(text)
    except json.JSONDecodeError as exc:
        return Err(
            CodecError(
                path=(),
                expected="valid JSON text",
                actual_description=f"line {exc.lineno} col {exc.colno}",
                message=exc.msg,
            )
        )
    return Ok(loaded)


_JSON_TEXT_CODEC: Codec[str, IrJsonValue] = Codec(
    encode=_encode_json_text,
    decode=_decode_json_text,
)

CHECKPOINT_STATE_JSON_CODEC: JsonCodec[CheckpointState] = Codec(
    encode=_encode_checkpoint_state_json,
    decode=_decode_checkpoint_state_json,
)

CHECKPOINT_STATE_STR_CODEC: Codec[str, CheckpointState] = compose_codec(
    _JSON_TEXT_CODEC,
    CHECKPOINT_STATE_JSON_CODEC,
)

CHECKPOINT_STATE_BYTES_CODEC: Codec[bytes, CheckpointState] = compose_codec(
    UTF8_BYTES_STR_CODEC,
    CHECKPOINT_STATE_STR_CODEC,
)


def checkpoint_state_to_dict(state: CheckpointState) -> CheckpointStateDict:
    """Project a frozen ``CheckpointState`` into the public upstream ``CheckpointStateDict``.

    Args:
        state (CheckpointState): Frozen algebraic checkpoint state.

    Returns:
        CheckpointStateDict: Upstream-compatible state dictionary.
    """
    return {
        "version": int(state.version),
        "last_seen_indices": {
            str(int(w_id)): int(seen) for w_id, seen in _sort_worker_indices(state.last_seen_indices)
        },
        "last_worker_index": int(state.last_worker_index),
        "worker_count": int(state.worker_count),
        "sampler": state.sampler_repr,
        "data_source": state.data_source_repr,
    }


def checkpoint_state_from_dict_result(
    state_dict: CheckpointStateDict,
) -> Result[GrainDomainError, CheckpointState]:
    """Parse and validate a ``CheckpointStateDict`` into ``Result[GrainDomainError, CheckpointState]``.

    Args:
        state_dict (CheckpointStateDict): Candidate public checkpoint state dictionary.

    Returns:
        Result[GrainDomainError, CheckpointState]: ``Ok(CheckpointState)`` or ``Err(CheckpointCodecFault)``.
    """
    ver_val = state_dict.get("version", 2)
    if not is_non_bool_int(ver_val) or ver_val < 0:
        return Err(
            CheckpointCodecFault(
                reason=f"Checkpoint version must be non-negative, got {ver_val}",
            )
        )
    raw_indices = state_dict.get("last_seen_indices")
    if not isinstance(raw_indices, dict):
        return Err(CheckpointCodecFault(reason="Checkpoint last_seen_indices must be a dict"))
    pairs: list[tuple[WorkerId, int]] = []
    for k_str, v_int in raw_indices.items():
        if not k_str.isdigit() or not is_non_bool_int(v_int):
            return Err(
                CheckpointCodecFault(
                    reason=f"Invalid worker entry ({k_str!r}: {v_int!r}) in last_seen_indices",
                )
            )
        pairs.append((WorkerId(as_non_negative_int(int(k_str))), int(v_int)))

    last_w = state_dict.get("last_worker_index", -1)
    w_cnt = state_dict.get("worker_count", 0)
    if not is_non_bool_int(last_w) or not is_non_bool_int(w_cnt) or w_cnt < 0:
        return Err(
            CheckpointCodecFault(
                reason=f"Invalid worker metadata last_worker_index={last_w!r}, worker_count={w_cnt!r}",
            )
        )
    sampler_str = state_dict.get("sampler", "")
    source_str = state_dict.get("data_source", "")
    return Ok(
        CheckpointState(
            version=NonNegativeInt(ver_val),
            last_seen_indices=_sort_worker_indices(tuple(pairs)),
            last_worker_index=int(last_w),
            worker_count=NonNegativeInt(w_cnt),
            sampler_repr=str(sampler_str),
            data_source_repr=str(source_str),
        )
    )


def _iso_to_dict(state: CheckpointState) -> Result[CompilerDomainError, CheckpointStateDict]:
    """Forward arrow ``CheckpointState -> Result[CompilerDomainError, CheckpointStateDict]``.

    Args:
        state (CheckpointState): Frozen checkpoint state.

    Returns:
        Result[CompilerDomainError, CheckpointStateDict]: Always ``Ok(CheckpointStateDict)``.
    """
    return Ok(checkpoint_state_to_dict(state))


def _iso_from_dict(state_dict: CheckpointStateDict) -> Result[CompilerDomainError, CheckpointState]:
    """Inverse arrow ``CheckpointStateDict -> Result[CompilerDomainError, CheckpointState]``.

    Args:
        state_dict (CheckpointStateDict): Public checkpoint state dictionary.

    Returns:
        Result[CompilerDomainError, CheckpointState]: ``Ok(CheckpointState)`` or ``Err(CompilerDomainError)``.
    """
    parsed = checkpoint_state_from_dict_result(state_dict)
    if isinstance(parsed, Err):
        return Err(
            InvariantViolationFault(
                subsystem="zero_grain.checkpoint",
                invariant="valid_checkpoint_state_dict",
                context=str(parsed.error),
            )
        )
    return Ok(parsed.value)


CHECKPOINT_STATE_DICT_ISO: CheckedIso[CheckpointState, CheckpointStateDict] = CheckedIso(
    to_target=_iso_to_dict,
    from_target=_iso_from_dict,
)


def CHECKPOINT_STATE_DICT_EQ_FN(lhs: CheckpointStateDict, rhs: CheckpointStateDict) -> bool:
    """Compare two ``CheckpointStateDict`` mappings by canonicalized field values.

    Args:
        lhs (CheckpointStateDict): First checkpoint state dictionary.
        rhs (CheckpointStateDict): Second checkpoint state dictionary.

    Returns:
        bool: True when both dictionaries have identical checkpoint fields.
    """
    return (
        lhs.get("version", 2) == rhs.get("version", 2)
        and dict(lhs.get("last_seen_indices", {})) == dict(rhs.get("last_seen_indices", {}))
        and lhs.get("last_worker_index", -1) == rhs.get("last_worker_index", -1)
        and lhs.get("worker_count", 0) == rhs.get("worker_count", 0)
        and lhs.get("sampler", "") == rhs.get("sampler", "")
        and lhs.get("data_source", "") == rhs.get("data_source", "")
    )


CHECKPOINT_STATE_DICT_EQ: Eq[CheckpointStateDict] = Eq(eq=CHECKPOINT_STATE_DICT_EQ_FN)


def validate_checkpoint_state_pure(
    state: CheckpointState,
    expected: CheckpointState | None,
    *,
    check_worker_count: bool = False,
) -> Validation[NonEmpty[GrainDomainError], CheckpointState]:
    """Applicatively validate ``state`` against an optional ``expected`` iterator state.

    Args:
        state (CheckpointState): Restored checkpoint state under verification.
        expected (CheckpointState | None): Reference state of the target iterator, or ``None``.
        check_worker_count (bool): Whether to enforce ``worker_count`` equality when ``expected`` is given.

    Returns:
        Validation[NonEmpty[GrainDomainError], CheckpointState]:
            ``Valid(state)`` or ``Invalid(NonEmpty[GrainDomainError])`` accumulating all mismatches.
    """
    if expected is None:
        return Valid(state)

    checks: list[Validation[NonEmpty[GrainDomainError], None]] = []
    if int(state.version) != int(expected.version):
        checks.append(
            invalid_one(
                CheckpointStateMismatchFault(
                    field_name="version",
                    expected=int(expected.version),
                    actual=int(state.version),
                    message=(
                        f"Checkpoint version {int(state.version)} does not match expected {int(expected.version)}"
                    ),
                )
            )
        )
    if check_worker_count and int(state.worker_count) != int(expected.worker_count):
        checks.append(
            invalid_one(
                CheckpointStateMismatchFault(
                    field_name="worker_count",
                    expected=int(expected.worker_count),
                    actual=int(state.worker_count),
                    message=(
                        f"Checkpoint worker_count {int(state.worker_count)} does not match "
                        f"DataLoader worker_count {int(expected.worker_count)}"
                    ),
                )
            )
        )
    if state.sampler_repr and expected.sampler_repr and state.sampler_repr != expected.sampler_repr:
        checks.append(
            invalid_one(
                CheckpointStateMismatchFault(
                    field_name="sampler",
                    expected=expected.sampler_repr,
                    actual=state.sampler_repr,
                    message=(
                        f"Checkpoint sampler {state.sampler_repr} does not match "
                        f"DataLoader sampler {expected.sampler_repr}"
                    ),
                )
            )
        )
    if state.data_source_repr and expected.data_source_repr and state.data_source_repr != expected.data_source_repr:
        checks.append(
            invalid_one(
                CheckpointStateMismatchFault(
                    field_name="data_source",
                    expected=expected.data_source_repr,
                    actual=state.data_source_repr,
                    message=(
                        f"Checkpoint data_source {state.data_source_repr} does not match "
                        f"DataLoader data_source {expected.data_source_repr}"
                    ),
                )
            )
        )
    combined = collect_unit_validations_ne(checks)
    if isinstance(combined, Invalid):
        return Invalid(combined.errors)
    return Valid(state)


def _state_to_json_dict(state: CheckpointStateDict) -> dict[str, OrbaxJsonValue]:
    """Convert a ``CheckpointStateDict`` into a shallow ``dict[str, OrbaxJsonValue]`` copy.

    Args:
        state (CheckpointStateDict): Source checkpoint state dictionary.

    Returns:
        dict[str, OrbaxJsonValue]: Copy with ``OrbaxJsonValue``-typed entries.
    """
    return {
        "version": state.get("version", 2),
        "last_seen_indices": dict(state.get("last_seen_indices", {})),
        "last_worker_index": state.get("last_worker_index", -1),
        "worker_count": state.get("worker_count", 0),
        "sampler": state.get("sampler", ""),
        "data_source": state.get("data_source", ""),
    }


def _extract_process_shard(
    pos_args: tuple[PyTree | _CheckpointArgsBase | ElementTree, ...],
    kwargs: dict[str, PyTree | _CheckpointArgsBase | ElementTree],
) -> tuple[int, int]:
    """Extract ``(process_index, process_count)`` from positional or keyword arguments.

    Args:
        pos_args (tuple[PyTree | _CheckpointArgsBase | ElementTree, ...]): Positional arguments.
        kwargs (dict[str, PyTree | _CheckpointArgsBase | ElementTree]): Keyword arguments.

    Returns:
        tuple[int, int]: ``(process_index, process_count)``.
    """
    kw_idx = kwargs.get("process_index")
    kw_cnt = kwargs.get("process_count")
    proc_idx = (
        int(pos_args[0])
        if len(pos_args) >= 1 and is_non_bool_int(pos_args[0])
        else (int(kw_idx) if is_non_bool_int(kw_idx) else 0)
    )
    proc_cnt = (
        int(pos_args[1])
        if len(pos_args) >= 2 and is_non_bool_int(pos_args[1])
        else (int(kw_cnt) if is_non_bool_int(kw_cnt) else 1)
    )
    return proc_idx, proc_cnt


def _coerce_state_dict(
    raw_map: CheckpointStateDict | Mapping[str, _V_co],
) -> CheckpointStateDict | None:
    """Coerce a mapping into a ``CheckpointStateDict`` if it represents iterator state.

    Args:
        raw_map (CheckpointStateDict | Mapping[str, _V_co]):
            Candidate state mapping.

    Returns:
        CheckpointStateDict | None: Coerced ``CheckpointStateDict`` or None.
    """
    raw_indices = raw_map.get("last_seen_indices")
    if not isinstance(raw_indices, Mapping):
        return None
    ver = raw_map.get("version", 2)
    last_w = raw_map.get("last_worker_index", -1)
    w_cnt = raw_map.get("worker_count", 0)
    sampler_str = raw_map.get("sampler", "")
    source_str = raw_map.get("data_source", "")
    return {
        "version": int(ver) if is_non_bool_int(ver) else 2,
        "last_seen_indices": {str(k): int(v) for k, v in raw_indices.items() if is_non_bool_int(v)},
        "last_worker_index": int(last_w) if is_non_bool_int(last_w) else -1,
        "worker_count": int(w_cnt) if is_non_bool_int(w_cnt) else 0,
        "sampler": str(sampler_str) if isinstance(sampler_str, str) else "",
        "data_source": str(source_str) if isinstance(source_str, str) else "",
    }


def _unwrap_iterator_arg(
    item: GrainIteratorProtocol | _CheckpointArgsBase | ElementTree | PyTree,
    pos_args: tuple[GrainIteratorProtocol | _CheckpointArgsBase | ElementTree | PyTree, ...],
    kwargs: dict[str, GrainIteratorProtocol | _CheckpointArgsBase | ElementTree | PyTree],
) -> tuple[GrainIteratorProtocol | None, CheckpointStateDict | None]:
    """Extract a ``GrainIteratorProtocol`` or ``CheckpointStateDict`` from positional or keyword ``CheckpointArgs``.

    Args:
        item (GrainIteratorProtocol | _CheckpointArgsBase | ElementTree | PyTree): Primary item or args wrapper.
        pos_args (tuple[GrainIteratorProtocol | _CheckpointArgsBase | ElementTree | PyTree, ...]): Extra positional args.
        kwargs (dict[str, GrainIteratorProtocol | _CheckpointArgsBase | ElementTree | PyTree]): Keyword args.

    Returns:
        tuple[GrainIteratorProtocol | None, CheckpointStateDict | None]:
            Pair of ``(iterator_or_none, explicit_state_dict_or_none)``.
    """
    candidate: GrainIteratorProtocol | _CheckpointArgsBase | ElementTree | PyTree = item
    if candidate is None:
        if "args" in kwargs:
            candidate = kwargs["args"]
        elif len(pos_args) >= 1:
            candidate = pos_args[0]
    if isinstance(candidate, _CheckpointArgsBase):
        candidate = candidate.item
    if isinstance(candidate, GrainIteratorProtocol):
        return candidate, None
    if isinstance(candidate, Mapping):
        return None, _coerce_state_dict(candidate)
    return None, None


def _decode_bytes_to_state_result(raw_bytes: bytes) -> Result[GrainDomainError, CheckpointState]:
    """Decode UTF-8 JSON bytes into ``CheckpointState`` via ``CHECKPOINT_STATE_BYTES_CODEC``.

    Args:
        raw_bytes (bytes): Raw checkpoint file bytes.

    Returns:
        Result[GrainDomainError, CheckpointState]: ``Ok(CheckpointState)`` or ``Err(CheckpointCodecFault)``.
    """
    decoded = CHECKPOINT_STATE_BYTES_CODEC.decode(raw_bytes)
    if isinstance(decoded, Err):
        return Err(CheckpointCodecFault(reason=decoded.error.message))
    return Ok(decoded.value)


def validate_restored_state(
    state: CheckpointStateDict,
    iterator: GrainIteratorProtocol | None = None,
) -> None:
    """Validate a restored ``CheckpointStateDict`` using pure ``CheckpointState`` + ``zero_chex`` assertions.

    Args:
        state (CheckpointStateDict): Restored checkpoint state dictionary.
        iterator (GrainIteratorProtocol | None): Target iterator to validate against when provided.
    """
    version_val = state.get("version", 2)
    zero_chex.assert_scalar_non_negative(
        version_val,
        custom_message=f"Checkpoint version must be non-negative, got {version_val}",
        exception_type=ValueError,
    )
    indices = state.get("last_seen_indices")
    zero_chex.assert_equal(
        isinstance(indices, dict),
        True,
        custom_message="Checkpoint last_seen_indices must be a dict",
        exception_type=ValueError,
    )
    parsed_state = raise_grain_boundary(checkpoint_state_from_dict_result(state))
    expected_state: CheckpointState | None = None
    if iterator is not None:
        raw_exp = iterator.get_state()
        coerced_exp = _coerce_state_dict(raw_exp)
        if coerced_exp is not None:
            exp_res = checkpoint_state_from_dict_result(coerced_exp)
            expected_state = exp_res.value if isinstance(exp_res, Ok) else None
    raise_grain_validation_boundary(validate_checkpoint_state_pure(parsed_state, expected_state))


class CheckpointHandler(AsyncCheckpointHandler):
    """CheckpointHandler saving and restoring iterator states via ``CHECKPOINT_STATE_BYTES_CODEC``."""

    def __init__(self, *args: ElementTree, **kwargs: ElementTree) -> None:
        """Initialize ``CheckpointHandler``.

        Args:
            *args (ElementTree): Optional positional initialization arguments.
            **kwargs (ElementTree): Optional keyword initialization arguments.
        """
        super().__init__()
        self._args = args
        self._kwargs = kwargs
        self._last_state: CheckpointState | None = None

    def _resolve_checkpoint_filename(
        self,
        process_index: int = 0,
        process_count: int = 1,
    ) -> str:
        """Construct the checkpoint filename for a given process shard.

        Args:
            process_index (int): Zero-based process index.
            process_count (int): Total number of processes.

        Returns:
            str: Checkpoint JSON filename.
        """
        return f"process_{process_index}-of-{process_count}.json"

    def save(
        self,
        directory: PathLike | None = None,
        item: PyTree | _CheckpointArgsBase | ElementTree = None,
        *pos_args: PyTree | _CheckpointArgsBase | ElementTree,
        **kwargs: PyTree | _CheckpointArgsBase | ElementTree,
    ) -> None:
        """Save the state of ``item`` to ``directory`` using ``CHECKPOINT_STATE_BYTES_CODEC`` and ``AtomicWrite``.

        Args:
            directory (PathLike | None): Target checkpoint directory or virtual URI.
            item (PyTree | _CheckpointArgsBase | ElementTree): Iterator, state dict, or ``CheckpointArgs`` to save.
            *pos_args (PyTree | _CheckpointArgsBase | ElementTree): Additional positional arguments.
            **kwargs (PyTree | _CheckpointArgsBase | ElementTree): Additional keyword arguments.
        """
        target_item, explicit_state = _unwrap_iterator_arg(item, pos_args, kwargs)
        if directory is None or (target_item is None and explicit_state is None):
            return
        proc_idx, proc_cnt = _extract_process_shard(pos_args, kwargs)
        dir_str = os.fspath(directory) if isinstance(directory, os.PathLike) else str(directory)
        FileSystemIO().makedirs(dir_str, exist_ok=True)
        raw_dict: CheckpointStateDict = (
            (_coerce_state_dict(target_item.get_state()) or {"last_seen_indices": {}})
            if target_item is not None
            else (explicit_state or {"last_seen_indices": {}})
        )
        adt_state = raise_grain_boundary(checkpoint_state_from_dict_result(raw_dict))
        self._last_state = adt_state
        filename = self._resolve_checkpoint_filename(
            process_index=proc_idx,
            process_count=proc_cnt,
        )
        checkpoint_file = f"{dir_str.rstrip('/')}/{filename}"
        AtomicWrite().atomic_write_bytes(
            checkpoint_file,
            CHECKPOINT_STATE_BYTES_CODEC.encode(adt_state),
        )

    def restore(
        self,
        directory: PathLike | None = None,
        item: PyTree | _CheckpointArgsBase | ElementTree = None,
        *pos_args: PyTree | _CheckpointArgsBase | ElementTree,
        **kwargs: PyTree | _CheckpointArgsBase | ElementTree,
    ) -> PyTree:
        """Restore the state of ``item`` from ``directory`` using ``CHECKPOINT_STATE_BYTES_CODEC``.

        Args:
            directory (PathLike | None): Source checkpoint directory or virtual URI.
            item (PyTree | _CheckpointArgsBase | ElementTree): Optional iterator or ``CheckpointArgs``.
            *pos_args (PyTree | _CheckpointArgsBase | ElementTree): Additional positional arguments.
            **kwargs (PyTree | _CheckpointArgsBase | ElementTree): Additional keyword arguments.

        Returns:
            PyTree: Restored iterator if ``item`` was given, state dict if only ``directory`` was given, or None.
        """
        target_item, _ = _unwrap_iterator_arg(item, pos_args, kwargs)
        if directory is None:
            return target_item
        proc_idx, proc_cnt = _extract_process_shard(pos_args, kwargs)
        dir_str = os.fspath(directory) if isinstance(directory, os.PathLike) else str(directory)
        filename = self._resolve_checkpoint_filename(
            process_index=proc_idx,
            process_count=proc_cnt,
        )
        checkpoint_file = f"{dir_str.rstrip('/')}/{filename}"
        io = FileSystemIO()
        if not io.exists(checkpoint_file):
            return target_item
        raw_bytes = io.read(checkpoint_file)
        adt_state = raise_grain_boundary(_decode_bytes_to_state_result(raw_bytes))
        self._last_state = adt_state
        state_dict = checkpoint_state_to_dict(adt_state)
        if target_item is not None:
            validate_restored_state(state_dict, target_item)
            target_item.set_state(state_dict)
            return target_item
        validate_restored_state(state_dict, None)
        state_pytree: dict[str, PyTree] = {
            "version": int(adt_state.version),
            "last_seen_indices": {str(int(w_id)): int(seen) for w_id, seen in adt_state.last_seen_indices},
            "last_worker_index": adt_state.last_worker_index,
            "worker_count": int(adt_state.worker_count),
            "sampler": adt_state.sampler_repr,
            "data_source": adt_state.data_source_repr,
        }
        return state_pytree

    def structure(
        self,
        directory: PathLike | None = None,
    ) -> PyTree:
        """Return the structural checkpoint state dictionary stored in ``directory``.

        Args:
            directory (PathLike | None): Checkpoint directory or virtual URI.

        Returns:
            PyTree: Restored checkpoint state dictionary, or empty dict if not found.
        """
        if directory is None:
            return {}
        restored = self.restore(directory)
        if isinstance(restored, dict):
            return restored
        return {}

    def metadata(
        self,
        directory: PathLike | None = None,
    ) -> dict[str, OrbaxJsonValue] | None:
        """Return checkpoint state metadata associated with ``directory``.

        Args:
            directory (PathLike | None): Checkpoint directory or virtual URI.

        Returns:
            dict[str, OrbaxJsonValue] | None: Checkpoint state dictionary if available, otherwise None.
        """
        if directory is not None:
            dir_str = os.fspath(directory) if isinstance(directory, os.PathLike) else str(directory)
            filename = self._resolve_checkpoint_filename()
            checkpoint_file = f"{dir_str.rstrip('/')}/{filename}"
            io = FileSystemIO()
            if io.exists(checkpoint_file):
                adt_state = raise_grain_boundary(_decode_bytes_to_state_result(io.read(checkpoint_file)))
                return _state_to_json_dict(checkpoint_state_to_dict(adt_state))
            return super().metadata(dir_str)
        if self._last_state is not None:
            return _state_to_json_dict(checkpoint_state_to_dict(self._last_state))
        return super().metadata(None)

    def close(self) -> None:
        """Release any resources held by the handler."""
        super().close()


PyGrainCheckpointHandler = CheckpointHandler


@orbax_args.register_with_handler(PyGrainCheckpointHandler, for_save=True)
class PyGrainCheckpointSave(orbax_args.CheckpointArgs):
    """``zero_orbax`` ``CheckpointArgs`` wrapper for saving a Grain iterator or state dictionary."""

    def __init__(
        self,
        item: GrainIteratorProtocol | CheckpointStateDict | PyTree = None,
    ) -> None:
        """Initialize ``PyGrainCheckpointSave``.

        Args:
            item (GrainIteratorProtocol | CheckpointStateDict | PyTree): Grain iterator or state dict to checkpoint.
        """
        coerced = _coerce_state_dict(item) if isinstance(item, Mapping) else None
        resolved_item: PyTree = (
            _state_to_json_dict(coerced) if coerced is not None else (item if not isinstance(item, Mapping) else None)
        )
        super().__init__(item=resolved_item)


@orbax_args.register_with_handler(PyGrainCheckpointHandler, for_restore=True)
class PyGrainCheckpointRestore(orbax_args.CheckpointArgs):
    """``zero_orbax`` ``CheckpointArgs`` wrapper for restoring a Grain iterator."""

    def __init__(
        self,
        item: GrainIteratorProtocol | PyTree = None,
    ) -> None:
        """Initialize ``PyGrainCheckpointRestore``.

        Args:
            item (GrainIteratorProtocol | PyTree): Grain iterator to restore in-place.
        """
        super().__init__(item=item)


def register_with_orbax(
    registry: CheckpointHandlerRegistry | None = None,
    item_name: str | None = None,
) -> CheckpointHandlerRegistry:
    """Register ``PyGrainCheckpointHandler``, ``PyGrainCheckpointSave``, and ``PyGrainCheckpointRestore`` in ``registry``.

    Args:
        registry (CheckpointHandlerRegistry | None): Target ``CheckpointHandlerRegistry`` (or new default registry).
        item_name (str | None): Optional named checkpoint item (e.g. ``"iterator"`` or ``"dataset"``).

    Returns:
        CheckpointHandlerRegistry: Registry populated with ``PyGrainCheckpointHandler`` bindings.
    """
    target_registry: CheckpointHandlerRegistry = (
        registry if registry is not None else DefaultCheckpointHandlerRegistry()
    )
    target_registry.add(item_name, PyGrainCheckpointSave, PyGrainCheckpointHandler, override=True)
    target_registry.add(item_name, PyGrainCheckpointRestore, PyGrainCheckpointHandler, override=True)
    if item_name is not None:
        target_registry.add(item_name, None, PyGrainCheckpointHandler, override=True)
    return target_registry


_DEFAULT_GRAIN_HANDLER_REGISTRY: CheckpointHandlerRegistry = register_with_orbax()


__all__ = [
    "ArchiveCodecFault",
    "CHECKPOINT_STATE_BYTES_CODEC",
    "CHECKPOINT_STATE_DICT_EQ",
    "CHECKPOINT_STATE_DICT_ISO",
    "CHECKPOINT_STATE_EQ",
    "CHECKPOINT_STATE_JSON_CODEC",
    "CHECKPOINT_STATE_PRETTY",
    "CHECKPOINT_STATE_STR_CODEC",
    "CheckpointHandler",
    "CheckpointState",
    "PyGrainCheckpointHandler",
    "PyGrainCheckpointRestore",
    "PyGrainCheckpointSave",
    "checkpoint_state_from_dict_result",
    "checkpoint_state_to_dict",
    "register_with_orbax",
    "validate_checkpoint_state_pure",
    "validate_restored_state",
]
