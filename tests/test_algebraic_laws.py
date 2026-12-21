"""Algebraic law, typeclass witness, sum-type exhaustiveness, CheckedIso, Codec, and ProvenGraph test suite."""

from __future__ import annotations

from pathlib import Path

import pytest
from ml_switcheroo_compiler.contracts import verify_checked_iso_laws
from ml_switcheroo_compiler.core.device import Device as CompilerDevice
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.errors import InvariantViolationFault
from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.core.tensor import Tensor as CompilerTensor
from ml_switcheroo_compiler.core.tensor import TensorConfig as CompilerTensorConfig
from ml_switcheroo_compiler.ops import array as compiler_array
from ml_switcheroo_ir import (
    AcyclicSortedPhase,
    Err,
    IdentifierKind,
    IdentifierParseError,
    Invalid,
    LogicalEdge,
    LogicalGraph,
    LogicalNode,
    NonEmpty,
    Ok,
    OpName,
    Ordering,
    ProvenGraph,
    Result,
    Valid,
    Validation,
    invalid_one,
)
from zero_jax._algebra.dialect import COMPILER_TENSOR_VALUE_EQ, ZERO_JAX_ARRAY_EQ
from zero_jax.numpy import ndarray as JaxArray

from zero_grain import (
    BatchDataset,
    BatchOperation,
    DataLoader,
    DataLoaderIterator,
    InMemoryDataSource,
    MapDataset,
    MapOperation,
    Record,
    RecordMetadata,
    SequentialSampler,
)
from zero_grain._dialect import (
    ZERO_GRAIN_DEVICE_CODEC,
    ZERO_GRAIN_DIALECT_CONTRACT,
    ZERO_GRAIN_DTYPE_CODEC,
    ZERO_GRAIN_TENSOR_ISO,
    _affine_batch_forward,
    _extract_tensor_dict,
    build_grain_dialect_samples,
    functionalize_grain_module,
    verify_zero_grain_dialect_contract,
)
from zero_grain._errors import (
    GRAIN_DOMAIN_ERROR_EQ,
    GRAIN_DOMAIN_ERROR_PRETTY,
    BatchGrainFault,
    BatchStructureMismatchFault,
    CheckpointCodecFault,
    CheckpointStateMismatchFault,
    CompilerUpstreamGrainFault,
    DataSourceConfigurationFault,
    FanOutExceededFault,
    FilterThresholdExceededFault,
    GrainDomainError,
    IndexOutOfBoundsFault,
    InhomogeneousBatchShapeFault,
    IrUpstreamGrainFault,
    MixingWeightsFault,
    RefinedScalarFault,
    SamplerConfigurationFault,
    ShardingBoundsFault,
    UnsupportedArrayConversionFault,
    WorkerSerializationFault,
    WorkerTerminationFault,
    fold_grain_error,
    format_grain_error,
)
from zero_grain._exceptions import (
    raise_compiler_boundary,
    raise_grain_boundary,
    raise_grain_validation_boundary,
    to_grain_boundary_exception,
)
from zero_grain._identifiers import (
    EPOCH_COUNT_EQ,
    EPOCH_COUNT_HASH,
    EPOCH_COUNT_ORD,
    FEISTEL_ROUNDS_EQ,
    FEISTEL_ROUNDS_HASH,
    FEISTEL_ROUNDS_ORD,
    NON_ZERO_STEP_EQ,
    NON_ZERO_STEP_HASH,
    NON_ZERO_STEP_ORD,
    RECORD_INDEX_EQ,
    RECORD_INDEX_HASH,
    RECORD_INDEX_ORD,
    RECORD_KEY_EQ,
    RECORD_KEY_HASH,
    RECORD_KEY_ORD,
    SEED_U32_EQ,
    SEED_U32_HASH,
    SEED_U32_ORD,
    SHM_SEGMENT_NAME_EQ,
    SHM_SEGMENT_NAME_HASH,
    SHM_SEGMENT_NAME_ORD,
    UNIT_INTERVAL_RATIO_EQ,
    UNIT_INTERVAL_RATIO_HASH,
    UNIT_INTERVAL_RATIO_ORD,
    WORKER_ID_EQ,
    WORKER_ID_HASH,
    WORKER_ID_ORD,
    as_non_negative_int,
    parse_epoch_count,
    parse_feistel_rounds,
    parse_non_negative_field,
    parse_non_zero_step,
    parse_positive_field,
    parse_record_index,
    parse_record_key,
    parse_seed_u32,
    parse_shm_segment_name,
    parse_unit_interval_ratio,
    parse_worker_id,
)
from zero_grain._ir_lowering import (
    _LoweringState,
    frozen_pipeline_graphs_equal,
    lower_dataset_to_ir,
    prove_dataset_pipeline,
    prove_logical_graph_pipeline,
    render_frozen_pipeline_graph,
)
from zero_grain._rng import (
    DETERMINISTIC_GENERATOR_EQ,
    GRAIN_RNG_DISCIPLINE,
    index_shuffle_result,
)
from zero_grain._stages import (
    STAGE_LENGTH_FOLD,
    BatchStage,
    MixStage,
    OpsStage,
    RepeatStage,
    ShuffleStage,
    SliceStage,
    SourceStage,
    compact_stage_non_none,
    evaluate_stage_at,
    extract_stage_filter_options,
    stage_cumulative_ops,
    stage_length,
    stage_needs_graph_evaluation,
)
from zero_grain._tree import (
    collate_elements_result,
    compiler_tree_all_leaves,
    compiler_trees_same_structure,
    describe_compiler_tree_def,
    pad_batch_elements_result,
    traverse_compiler_tree_result,
    traverse_compiler_tree_validation,
)
from zero_grain._types import CheckpointStateDict
from zero_grain.checkpoint import (
    CHECKPOINT_STATE_BYTES_CODEC,
    CHECKPOINT_STATE_DICT_EQ,
    CHECKPOINT_STATE_DICT_ISO,
    CHECKPOINT_STATE_EQ,
    CHECKPOINT_STATE_JSON_CODEC,
    CHECKPOINT_STATE_PRETTY,
    CHECKPOINT_STATE_STR_CODEC,
    CheckpointState,
    checkpoint_state_from_dict_result,
    checkpoint_state_to_dict,
    validate_checkpoint_state_pure,
)
from zero_grain.dataset import DatasetSelectionMap, extract_weight_float_result
from zero_grain.experimental import (
    validate_first_fit_pack_options_pure,
    validate_interleave_options_pure,
)
from zero_grain.options import (
    validate_dataset_options_pure,
    validate_multiprocessing_options_pure,
    validate_read_options_pure,
)
from zero_grain.record import (
    RECORD_METADATA_PYTREE_TYPECLASS,
    RECORD_PYTREE_TYPECLASS,
    register_record_pytrees,
)
from zero_grain.samplers import validate_index_sampler_pure, validate_sequential_sampler_pure
from zero_grain.sharding import validate_shard_options_pure


def _all_domain_error_samples() -> tuple[GrainDomainError, ...]:
    """Construct representative frozen instances for every ``GrainDomainError`` sum-type variant.

    Returns:
        tuple[GrainDomainError, ...]: Tuple containing all 18 ``GrainDomainError`` variants.
    """
    ir_err = IdentifierParseError(kind=IdentifierKind.NODE_ID, raw_value="", reason="empty node id")
    comp_err = InvariantViolationFault(subsystem="grain", invariant="inv", context="ctx")
    leaf_a = RefinedScalarFault(field_name="x", raw_value=-1, reason="x must be >= 0", is_type_error=False)
    leaf_b = RefinedScalarFault(field_name="x", raw_value="bad", reason="x must be int", is_type_error=True)
    return (
        IrUpstreamGrainFault(error=ir_err),
        CompilerUpstreamGrainFault(error=comp_err),
        leaf_a,
        leaf_b,
        ShardingBoundsFault(shard_index=2, shard_count=2, reason="shard_index < shard_count"),
        IndexOutOfBoundsFault(container_name="Range", index=9, length=3),
        IndexOutOfBoundsFault(container_name="Range", index=9, length=3, message="custom oob"),
        SamplerConfigurationFault(sampler_name="IndexSampler", field_name="num_records", detail="num_records <= 0"),
        DataSourceConfigurationFault(source_name="ArrayRecordDataSource", detail="invalid path"),
        FilterThresholdExceededFault(observed_ratio=0.95, total_filtered=19, total_seen=20, threshold=0.9),
        FanOutExceededFault(observed_fan_out=12, max_fan_out=8),
        MixingWeightsFault(num_weights=1, num_parents=2, detail="negative weight"),
        BatchStructureMismatchFault(
            first_repr="{'a': 1}",
            mismatched_positions=(1,),
            mismatched_reprs=("{'b': 2}",),
        ),
        InhomogeneousBatchShapeFault(expected_shape=(2,), actual_shape=(3,)),
        UnsupportedArrayConversionFault(type_name="OpaqueBuf"),
        CheckpointCodecFault(reason="corrupt json", raw_payload="{bad}"),
        CheckpointStateMismatchFault(field_name="version", expected=2, actual=99),
        CheckpointStateMismatchFault(field_name="version", expected=2, actual=99, message="explicit msg"),
        WorkerSerializationFault(operation_repr="LambdaOp()", reason="unpicklable"),
        WorkerTerminationFault(exit_code=137),
        BatchGrainFault(errors=NonEmpty(head=leaf_a, tail=(leaf_b,))),
    )


def test_grain_domain_error_catamorphism_eq_pretty_and_boundary() -> None:
    """Verify total folding, formatting, equality laws, and exception boundary projection over ``GrainDomainError``."""
    samples = _all_domain_error_samples()
    for idx, sample in enumerate(samples):
        tag = fold_grain_error(
            sample,
            on_ir_upstream=lambda _: "ir",
            on_compiler_upstream=lambda _: "compiler",
            on_refined_scalar=lambda _: "scalar",
            on_sharding_bounds=lambda _: "sharding",
            on_index_out_of_bounds=lambda _: "oob",
            on_sampler_config=lambda _: "sampler",
            on_data_source_config=lambda _: "datasource",
            on_filter_threshold=lambda _: "filter",
            on_fan_out=lambda _: "fanout",
            on_mixing_weights=lambda _: "weights",
            on_batch_structure=lambda _: "batch_struct",
            on_inhomogeneous_shape=lambda _: "inhomogeneous",
            on_unsupported_array=lambda _: "unsupported_arr",
            on_checkpoint_codec=lambda _: "ckpt_codec",
            on_checkpoint_mismatch=lambda _: "ckpt_mismatch",
            on_worker_serialization=lambda _: "worker_ser",
            on_worker_termination=lambda _: "worker_term",
            on_batch_fault=lambda _: "batch_fault",
        )
        assert len(tag) > 0
        rendered = GRAIN_DOMAIN_ERROR_PRETTY.render(sample)
        assert rendered == format_grain_error(sample) and len(rendered) > 0

        # Eq reflexivity & symmetry
        assert GRAIN_DOMAIN_ERROR_EQ.eq(sample, sample) is True
        other = samples[(idx + 1) % len(samples)]
        assert GRAIN_DOMAIN_ERROR_EQ.eq(sample, other) == GRAIN_DOMAIN_ERROR_EQ.eq(other, sample)
        assert GRAIN_DOMAIN_ERROR_EQ.eq(sample, other) is False

        exc = to_grain_boundary_exception(sample)
        assert isinstance(exc, (ValueError, TypeError, IndexError, RuntimeError))
        with pytest.raises(type(exc)):
            raise_grain_boundary(Err(sample))

    assert raise_grain_boundary(Ok(123)) == 123
    assert raise_compiler_boundary(Ok(456)) == 456
    with pytest.raises(ValueError):
        raise_compiler_boundary(Err(InvariantViolationFault(subsystem="g", invariant="i", context="c")))
    assert raise_grain_validation_boundary(Valid("ok")) == "ok"
    with pytest.raises(ValueError):
        raise_grain_validation_boundary(invalid_one(samples[2]))
    with pytest.raises(ValueError):
        raise_grain_validation_boundary(Invalid(NonEmpty(head=samples[2], tail=(samples[4],))))


def test_refined_identifiers_ord_hash_and_bool_rejection() -> None:
    """Verify all 9 refined ``NewType`` smart constructors, ``bool`` rejection, and ``Eq``/``Ord``/``Hash`` laws."""
    assert int(as_non_negative_int(-5)) == 0
    assert int(as_non_negative_int(True)) == 0
    assert int(as_non_negative_int(7)) == 7

    # SeedU32
    s0 = parse_seed_u32(0)
    s1 = parse_seed_u32(42)
    s1_dup = parse_seed_u32(42)
    assert isinstance(s0, Ok) and isinstance(s1, Ok) and isinstance(s1_dup, Ok)
    assert SEED_U32_EQ.eq(s1.value, s1_dup.value)
    assert SEED_U32_ORD.compare(s0.value, s1.value) is Ordering.LT
    assert SEED_U32_ORD.compare(s1.value, s0.value) is Ordering.GT
    assert SEED_U32_ORD.compare(s1.value, s1_dup.value) is Ordering.EQ
    assert SEED_U32_HASH.hash_value(s1.value) == SEED_U32_HASH.hash_value(s1_dup.value)
    assert isinstance(parse_seed_u32(True), Err)
    assert isinstance(parse_seed_u32(-1), Err)
    assert isinstance(parse_seed_u32(2**32), Err)

    # FeistelRounds
    r4 = parse_feistel_rounds(4)
    r4_dup = parse_feistel_rounds(4)
    r8 = parse_feistel_rounds(8)
    assert isinstance(r4, Ok) and isinstance(r4_dup, Ok) and isinstance(r8, Ok)
    assert FEISTEL_ROUNDS_EQ.eq(r4.value, r4_dup.value)
    assert FEISTEL_ROUNDS_ORD.compare(r4.value, r8.value) is Ordering.LT
    assert FEISTEL_ROUNDS_HASH.hash_value(r4.value) == FEISTEL_ROUNDS_HASH.hash_value(r4_dup.value)
    assert isinstance(parse_feistel_rounds(False), Err)
    assert isinstance(parse_feistel_rounds(2), Err)
    assert isinstance(parse_feistel_rounds(5), Err)
    assert isinstance(parse_feistel_rounds(2048), Err)

    # NonZeroStep
    st_neg = parse_non_zero_step(-2)
    st_pos = parse_non_zero_step(3)
    st_pos_dup = parse_non_zero_step(3)
    assert isinstance(st_neg, Ok) and isinstance(st_pos, Ok) and isinstance(st_pos_dup, Ok)
    assert NON_ZERO_STEP_EQ.eq(st_pos.value, st_pos_dup.value)
    assert NON_ZERO_STEP_ORD.compare(st_neg.value, st_pos.value) is Ordering.LT
    assert NON_ZERO_STEP_HASH.hash_value(st_pos.value) == NON_ZERO_STEP_HASH.hash_value(st_pos_dup.value)
    assert isinstance(parse_non_zero_step(True), Err)
    assert isinstance(parse_non_zero_step(0), Err)

    # UnitIntervalRatio
    u_lo = parse_unit_interval_ratio("ratio", 0.25)
    u_lo_dup = parse_unit_interval_ratio("ratio", 0.25)
    u_hi = parse_unit_interval_ratio("ratio", 0.75)
    assert isinstance(u_lo, Ok) and isinstance(u_lo_dup, Ok) and isinstance(u_hi, Ok)
    assert UNIT_INTERVAL_RATIO_EQ.eq(u_lo.value, u_lo_dup.value)
    assert UNIT_INTERVAL_RATIO_ORD.compare(u_lo.value, u_hi.value) is Ordering.LT
    assert UNIT_INTERVAL_RATIO_ORD.compare(u_hi.value, u_lo.value) is Ordering.GT
    assert UNIT_INTERVAL_RATIO_ORD.compare(u_lo.value, u_lo_dup.value) is Ordering.EQ
    assert UNIT_INTERVAL_RATIO_HASH.hash_value(u_lo.value) == UNIT_INTERVAL_RATIO_HASH.hash_value(u_lo_dup.value)
    assert isinstance(parse_unit_interval_ratio("ratio", True), Err)
    assert isinstance(parse_unit_interval_ratio("ratio", float("nan")), Err)
    assert isinstance(parse_unit_interval_ratio("ratio", -0.1), Err)
    assert isinstance(parse_unit_interval_ratio("ratio", 1.1), Err)

    # WorkerId, RecordIndex, RecordKey, EpochCount, ShmSegmentName
    w0, w0_dup, w1 = parse_worker_id(0), parse_worker_id(0), parse_worker_id(1)
    assert isinstance(w0, Ok) and isinstance(w0_dup, Ok) and isinstance(w1, Ok)
    assert WORKER_ID_EQ.eq(w0.value, w0_dup.value)
    assert WORKER_ID_ORD.compare(w0.value, w1.value) is Ordering.LT
    assert WORKER_ID_HASH.hash_value(w0.value) == WORKER_ID_HASH.hash_value(w0_dup.value)
    assert isinstance(parse_worker_id(True), Err) and isinstance(parse_worker_id(-1), Err)

    ri0, ri0_dup, ri1 = parse_record_index(0), parse_record_index(0), parse_record_index(5)
    assert isinstance(ri0, Ok) and isinstance(ri0_dup, Ok) and isinstance(ri1, Ok)
    assert RECORD_INDEX_EQ.eq(ri0.value, ri0_dup.value)
    assert RECORD_INDEX_ORD.compare(ri0.value, ri1.value) is Ordering.LT
    assert RECORD_INDEX_HASH.hash_value(ri0.value) == RECORD_INDEX_HASH.hash_value(ri0_dup.value)
    assert isinstance(parse_record_index(False), Err) and isinstance(parse_record_index(-2), Err)

    rk0, rk0_dup, rk1 = parse_record_key(1), parse_record_key(1), parse_record_key(9)
    assert isinstance(rk0, Ok) and isinstance(rk0_dup, Ok) and isinstance(rk1, Ok)
    assert RECORD_KEY_EQ.eq(rk0.value, rk0_dup.value)
    assert RECORD_KEY_ORD.compare(rk0.value, rk1.value) is Ordering.LT
    assert RECORD_KEY_HASH.hash_value(rk0.value) == RECORD_KEY_HASH.hash_value(rk0_dup.value)
    assert isinstance(parse_record_key(True), Err) and isinstance(parse_record_key(-1), Err)

    ep1, ep1_dup, ep3 = parse_epoch_count(1), parse_epoch_count(1), parse_epoch_count(3)
    assert isinstance(ep1, Ok) and isinstance(ep1_dup, Ok) and isinstance(ep3, Ok)
    assert EPOCH_COUNT_EQ.eq(ep1.value, ep1_dup.value)
    assert EPOCH_COUNT_ORD.compare(ep1.value, ep3.value) is Ordering.LT
    assert EPOCH_COUNT_HASH.hash_value(ep1.value) == EPOCH_COUNT_HASH.hash_value(ep1_dup.value)
    assert isinstance(parse_epoch_count(True), Err) and isinstance(parse_epoch_count(0), Err)

    shm_a, shm_a_dup, shm_b = (
        parse_shm_segment_name("grain_shm_a"),
        parse_shm_segment_name("grain_shm_a"),
        parse_shm_segment_name("grain_shm_b"),
    )
    assert isinstance(shm_a, Ok) and isinstance(shm_a_dup, Ok) and isinstance(shm_b, Ok)
    assert SHM_SEGMENT_NAME_EQ.eq(shm_a.value, shm_a_dup.value)
    assert SHM_SEGMENT_NAME_ORD.compare(shm_a.value, shm_b.value) is Ordering.LT
    assert SHM_SEGMENT_NAME_HASH.hash_value(shm_a.value) == SHM_SEGMENT_NAME_HASH.hash_value(shm_a_dup.value)
    assert isinstance(parse_shm_segment_name(""), Err)
    assert isinstance(parse_shm_segment_name("   "), Err)
    assert isinstance(parse_shm_segment_name("bad" + chr(0) + "nul"), Err)

    assert isinstance(parse_non_negative_field("f", True), Err)
    assert isinstance(parse_positive_field("f", False), Err)


def test_applicative_validation_accumulates_multiple_errors() -> None:
    """Verify applicative ``Validation[NonEmpty[GrainDomainError], ...]`` accumulates all field faults."""
    ro_inv = validate_read_options_pure(num_threads=-2, prefetch_buffer_size=-5)
    assert isinstance(ro_inv, Invalid) and len(ro_inv.errors.to_tuple()) == 2

    mp_inv = validate_multiprocessing_options_pure(num_workers=-1, per_worker_buffer_size=-3)
    assert isinstance(mp_inv, Invalid) and len(mp_inv.errors.to_tuple()) == 2

    ds_inv = validate_dataset_options_pure(filter_warn_threshold_ratio=1.5, filter_raise_threshold_ratio=-0.5)
    assert isinstance(ds_inv, Invalid) and len(ds_inv.errors.to_tuple()) == 2

    il_inv = validate_interleave_options_pure(cycle_length=0, num_make_iter_threads=-1, iter_buffer_size=0)
    assert isinstance(il_inv, Invalid) and len(il_inv.errors.to_tuple()) == 3

    sh_inv = validate_shard_options_pure(shard_index=-1, shard_count=0)
    assert isinstance(sh_inv, Invalid) and len(sh_inv.errors.to_tuple()) >= 1

    seq_inv = validate_sequential_sampler_pure(num_records=0, num_epochs=0)
    assert isinstance(seq_inv, Invalid) and len(seq_inv.errors.to_tuple()) == 2

    smp_inv = validate_index_sampler_pure(num_records=0, num_epochs=0, seed=True)
    assert isinstance(smp_inv, Invalid) and len(smp_inv.errors.to_tuple()) == 3

    pack_inv = validate_first_fit_pack_options_pure(num_packing_bins=0, max_sequences_per_bin=-2)
    assert isinstance(pack_inv, Invalid) and len(pack_inv.errors.to_tuple()) == 2


def test_checkpoint_codecs_checked_iso_and_pure_validation() -> None:
    """Verify ``CHECKPOINT_STATE_*`` codecs, ``CHECKPOINT_STATE_DICT_ISO`` laws, and error diagnostics."""
    w0 = parse_worker_id(0)
    w1 = parse_worker_id(1)
    assert isinstance(w0, Ok) and isinstance(w1, Ok)
    state_a = CheckpointState(
        version=as_non_negative_int(2),
        last_seen_indices=((w1.value, 9), (w0.value, 4)),
        last_worker_index=1,
        worker_count=as_non_negative_int(2),
        sampler_repr="IndexSampler(10)",
        data_source_repr="RangeDataSource(0, 10, 1)",
    )
    state_b = CheckpointState(
        version=as_non_negative_int(0),
        last_seen_indices=(),
        last_worker_index=-1,
        worker_count=as_non_negative_int(0),
        sampler_repr="",
        data_source_repr="",
    )

    iso_law_res = verify_checked_iso_laws(
        CHECKPOINT_STATE_DICT_ISO,
        CHECKPOINT_STATE_EQ,
        CHECKPOINT_STATE_DICT_EQ,
        (state_a, state_b),
        (checkpoint_state_to_dict(state_a), checkpoint_state_to_dict(state_b)),
    )
    assert isinstance(iso_law_res, Valid)

    # Bytes & string codec round-trips
    encoded_bytes = CHECKPOINT_STATE_BYTES_CODEC.encode(state_a)
    decoded_bytes = CHECKPOINT_STATE_BYTES_CODEC.decode(encoded_bytes)
    assert isinstance(decoded_bytes, Ok) and CHECKPOINT_STATE_EQ.eq(decoded_bytes.value, state_a)
    assert "PyGrainDatasetIterator" in CHECKPOINT_STATE_PRETTY.render(state_a)

    # Invalid codec inputs
    assert isinstance(CHECKPOINT_STATE_STR_CODEC.decode("{bad_json"), Err)
    assert isinstance(CHECKPOINT_STATE_JSON_CODEC.decode([1, 2]), Err)
    assert isinstance(CHECKPOINT_STATE_JSON_CODEC.decode({"version": -1}), Err)
    assert isinstance(CHECKPOINT_STATE_JSON_CODEC.decode({"version": 2, "last_seen_indices": []}), Err)
    assert isinstance(CHECKPOINT_STATE_JSON_CODEC.decode({"version": 2, "last_seen_indices": {"bad": 1}}), Err)
    assert isinstance(CHECKPOINT_STATE_JSON_CODEC.decode({"version": 2, "last_seen_indices": {"0": True}}), Err)
    assert isinstance(
        CHECKPOINT_STATE_JSON_CODEC.decode({"version": 2, "last_seen_indices": {}, "last_worker_index": True}),
        Err,
    )
    assert isinstance(
        CHECKPOINT_STATE_JSON_CODEC.decode({"version": 2, "last_seen_indices": {}, "worker_count": -1}),
        Err,
    )
    assert isinstance(
        CHECKPOINT_STATE_JSON_CODEC.decode({"version": 2, "last_seen_indices": {}, "sampler": 123}),
        Err,
    )

    # checkpoint_state_from_dict_result error branches
    bad_d1: CheckpointStateDict = {"version": -2}
    assert isinstance(checkpoint_state_from_dict_result(bad_d1), Err)
    assert isinstance(checkpoint_state_from_dict_result({}), Err)
    bad_d2: CheckpointStateDict = {"last_seen_indices": {"bad": 1}}
    assert isinstance(checkpoint_state_from_dict_result(bad_d2), Err)
    bad_d3: CheckpointStateDict = {"last_seen_indices": {"0": 1}, "worker_count": -1}
    assert isinstance(checkpoint_state_from_dict_result(bad_d3), Err)
    assert isinstance(CHECKPOINT_STATE_DICT_ISO.from_target(bad_d3), Err)

    # validate_checkpoint_state_pure multi-fault accumulation
    mismatched_state = CheckpointState(
        version=as_non_negative_int(99),
        last_seen_indices=(),
        last_worker_index=0,
        worker_count=as_non_negative_int(8),
        sampler_repr="WrongSampler()",
        data_source_repr="WrongSource()",
    )
    pure_val = validate_checkpoint_state_pure(mismatched_state, state_a, check_worker_count=True)
    assert isinstance(pure_val, Invalid) and len(pure_val.errors.to_tuple()) == 4


def test_dialect_contract_rng_discipline_and_tensor_iso_laws() -> None:
    """Verify ``ZERO_GRAIN_DIALECT_CONTRACT``, ``GRAIN_RNG_DISCIPLINE``, and ``ZERO_GRAIN_TENSOR_ISO`` laws."""
    contract_val = verify_zero_grain_dialect_contract()
    assert isinstance(contract_val, Valid)

    samples = build_grain_dialect_samples()
    iso_val = verify_checked_iso_laws(
        ZERO_GRAIN_TENSOR_ISO,
        ZERO_JAX_ARRAY_EQ,
        COMPILER_TENSOR_VALUE_EQ,
        samples.frontend_tensors,
        samples.compiler_tensors,
    )
    assert isinstance(iso_val, Valid)

    for rng_sample in samples.sample_rngs:
        seed_res = GRAIN_RNG_DISCIPLINE.to_canonical_seed(rng_sample)
        assert isinstance(seed_res, Ok)
        restored_rng = GRAIN_RNG_DISCIPLINE.from_canonical_seed(seed_res.value)
        assert isinstance(restored_rng, Ok) and DETERMINISTIC_GENERATOR_EQ.eq(restored_rng.value, rng_sample)
        split_res = GRAIN_RNG_DISCIPLINE.split_key(rng_sample, 2)
        assert isinstance(split_res, Ok) and len(split_res.value) == 2
        assert not DETERMINISTIC_GENERATOR_EQ.eq(split_res.value[0], split_res.value[1])

    # Error branches in _dialect.py and _rng.py
    assert isinstance(_extract_tensor_dict(compiler_array([1.0]), "sub"), Err)
    assert isinstance(_extract_tensor_dict({"bad": (compiler_array([1.0]),)}, "sub"), Err)
    assert isinstance(_affine_batch_forward(compiler_array([1.0]), {}, ()), Err)
    t_s = compiler_array([[1.0]], dtype=CompilerDType.float32)
    t_b = compiler_array([0.0], dtype=CompilerDType.float32)
    assert isinstance(_affine_batch_forward({"scale": t_s, "shift": t_b}, {}, ()), Err)

    mod = samples.sample_modules[0]
    fn_mod = functionalize_grain_module(mod)
    assert isinstance(fn_mod, Ok)
    assert isinstance(fn_mod.value.reconstruct(compiler_array([1.0]), {}), Err)
    assert isinstance(fn_mod.value.reconstruct(mod.params, compiler_array([1.0])), Err)

    bad_seed_shape = CompilerTensor(
        [1, 2, 3], CompilerTensorConfig((3,), CompilerDType("int64"), CompilerDevice("cpu"))
    )
    assert isinstance(GRAIN_RNG_DISCIPLINE.from_canonical_seed(bad_seed_shape), Err)
    bad_seed_payload = CompilerTensor(99, CompilerTensorConfig((2,), CompilerDType("int64"), CompilerDevice("cpu")))
    assert isinstance(GRAIN_RNG_DISCIPLINE.from_canonical_seed(bad_seed_payload), Err)

    # index_shuffle_result bijectivity & bounds check
    seed_ok = parse_seed_u32(17)
    rounds_ok = parse_feistel_rounds(4)
    max_ok = parse_non_negative_field("max_index", 15)
    assert isinstance(seed_ok, Ok) and isinstance(rounds_ok, Ok) and isinstance(max_ok, Ok)
    seen_outputs: set[int] = set()
    for i in range(16):
        idx_ok = parse_non_negative_field("index", i)
        assert isinstance(idx_ok, Ok)
        shuf_res = index_shuffle_result(idx_ok.value, max_ok.value, seed_ok.value, rounds_ok.value)
        assert isinstance(shuf_res, Ok)
        seen_outputs.add(int(shuf_res.value))
    assert seen_outputs == set(range(16))

    too_big = parse_non_negative_field("index", 20)
    assert isinstance(too_big, Ok)
    assert isinstance(index_shuffle_result(too_big.value, max_ok.value, seed_ok.value, rounds_ok.value), Err)

    assert ZERO_GRAIN_DIALECT_CONTRACT.dialect_name == "zero_grain"
    assert isinstance(ZERO_GRAIN_DTYPE_CODEC.decode(CompilerDType.float32), Ok)
    assert isinstance(ZERO_GRAIN_DEVICE_CODEC.decode(CompilerDevice("cpu", 0)), Ok)


def test_pytree_typeclasses_and_traversable_combinators() -> None:
    """Verify ``RECORD_*_PYTREE_TYPECLASS`` round-trips and ``_tree.py`` Foldable/Traversable helpers."""
    meta_tc, rec_tc = register_record_pytrees()
    assert meta_tc == RECORD_METADATA_PYTREE_TYPECLASS
    assert rec_tc == RECORD_PYTREE_TYPECLASS

    meta = RecordMetadata(index=3, record_key=7)
    assert meta.model_dump() == {"index": 3, "record_key": 7}
    m_children, m_aux = meta_tc.flatten_fn(meta)
    rebuilt_meta = meta_tc.unflatten_fn(m_aux, m_children)
    assert rebuilt_meta.index == 3 and rebuilt_meta.record_key == 7

    rec_int: Record[int] = Record(metadata=meta, data=42)
    assert rec_int.model_dump() == {"index": 3, "record_key": 7}
    rec_none: Record[int] = Record(metadata=None, data=9)
    assert rec_none.model_dump() == {"index": None, "record_key": None}

    r_children, r_aux = RECORD_PYTREE_TYPECLASS.flatten_fn(Record(metadata=meta, data=11))
    rebuilt_rec = RECORD_PYTREE_TYPECLASS.unflatten_fn(r_aux, r_children)
    assert rebuilt_rec.data == 11 and rebuilt_rec.metadata is not None and rebuilt_rec.metadata.index == 3

    jax_arr = JaxArray(compiler_array([1, 2], dtype=CompilerDType.int32))
    r_jax_ch, r_jax_aux = RECORD_PYTREE_TYPECLASS.flatten_fn(Record(metadata=None, data=jax_arr))
    rebuilt_jax_rec = RECORD_PYTREE_TYPECLASS.unflatten_fn(r_jax_aux, r_jax_ch)
    assert rebuilt_jax_rec.metadata is None and isinstance(rebuilt_jax_rec.data, CompilerTensor)

    r_other_ch, r_other_aux = RECORD_PYTREE_TYPECLASS.flatten_fn(Record(metadata=None, data=[1, 2]))
    rebuilt_other = RECORD_PYTREE_TYPECLASS.unflatten_fn(r_other_aux, r_other_ch)
    assert rebuilt_other.data is None

    # zero_jax tree_flatten / tree_unflatten on RecordMetadata and Record
    jm_ch, jm_aux = meta.tree_flatten()
    assert RecordMetadata.tree_unflatten(jm_aux, jm_ch).index == 3
    jr_ch, jr_aux = rec_int.tree_flatten()
    assert Record.tree_unflatten(jr_aux, jr_ch).data == 42

    # Compiler tree_util combinators in _tree.py
    tree_1 = {"a": 1, "b": (2, 3)}
    tree_2 = {"a": 10, "b": (20, 30)}
    tree_3 = {"a": 10, "c": (20, 30)}
    t_def, pretty, h_val = describe_compiler_tree_def(tree_1)
    assert len(pretty) > 0 and h_val == describe_compiler_tree_def(tree_2)[2] and t_def is not None
    assert compiler_trees_same_structure(tree_1, tree_2) is True
    assert compiler_trees_same_structure(tree_1, tree_3) is False
    assert compiler_tree_all_leaves(lambda leaf: isinstance(leaf, int) and leaf > 0, tree_1) is True
    assert compiler_tree_all_leaves(lambda leaf: isinstance(leaf, int) and leaf > 2, tree_1) is False

    def _inc_leaf(leaf: OpValue) -> Result[GrainDomainError, OpValue]:
        """Increment positive integer leaf or return ``Err``.

        Args:
            leaf (OpValue): Input leaf.

        Returns:
            Result[GrainDomainError, OpValue]: Incremented leaf or fault.
        """
        if isinstance(leaf, int) and leaf > 0:
            return Ok(leaf + 1)
        return Err(RefinedScalarFault(field_name="leaf", raw_value=str(leaf), reason="non-positive"))

    trav_ok = traverse_compiler_tree_result(_inc_leaf, tree_1)
    assert isinstance(trav_ok, Ok) and trav_ok.value == {"a": 2, "b": (3, 4)}
    trav_err = traverse_compiler_tree_result(_inc_leaf, {"a": 0, "b": -1})
    assert isinstance(trav_err, Err)

    def _val_leaf(leaf: OpValue) -> Validation[NonEmpty[GrainDomainError], OpValue]:
        """Validate positive integer leaf or return ``Invalid``.

        Args:
            leaf (OpValue): Input leaf.

        Returns:
            Validation[NonEmpty[GrainDomainError], OpValue]: Validated leaf or error.
        """
        if isinstance(leaf, int) and leaf > 0:
            return Valid(leaf * 10)
        return invalid_one(RefinedScalarFault(field_name="leaf", raw_value=str(leaf), reason="bad"))

    val_ok = traverse_compiler_tree_validation(_val_leaf, tree_1)
    assert isinstance(val_ok, Valid) and val_ok.value == {"a": 10, "b": (20, 30)}
    val_inv = traverse_compiler_tree_validation(_val_leaf, {"a": 0, "b": -2})
    assert isinstance(val_inv, Invalid) and len(val_inv.errors.to_tuple()) == 2

    # Pure collation / padding Result helpers
    col_ok = collate_elements_result([1, 2, 3])
    assert isinstance(col_ok, Ok)
    pad_ok = pad_batch_elements_result([1, 2], batch_size=4, pad_value=0)
    assert isinstance(pad_ok, Ok)
    assert isinstance(extract_weight_float_result(float("nan")), Err)


def test_dataset_stages_fold_and_ir_lowering_proofs() -> None:
    """Verify ``DatasetStage`` catamorphisms, ``lower_dataset_to_ir``, and ``prove_dataset_pipeline``."""
    base_ds = MapDataset.range(6)
    sliced_ds = base_ds.slice(slice(1, 5))
    shuffled_ds = sliced_ds.shuffle(seed=11)
    repeated_ds = shuffled_ds.repeat(2)
    mapped_ds: MapDataset[int] = repeated_ds.map(lambda x: int(x) * 2 if isinstance(x, int) else 0)
    batched_ds: BatchDataset[list[int]] = mapped_ds.batch(batch_size=3, drop_remainder=False)

    assert isinstance(base_ds.stage, SourceStage)
    assert isinstance(sliced_ds.stage, SliceStage)
    assert isinstance(shuffled_ds.stage, ShuffleStage)
    assert isinstance(repeated_ds.stage, RepeatStage)
    assert isinstance(mapped_ds.stage, OpsStage)
    assert isinstance(batched_ds.stage, BatchStage)

    assert int(STAGE_LENGTH_FOLD.fold(batched_ds.stage)) == 3
    assert int(stage_length(batched_ds.stage)) == 3
    assert len(stage_cumulative_ops(batched_ds.stage)) >= 2
    assert extract_stage_filter_options(batched_ds.stage) is None
    assert stage_needs_graph_evaluation(batched_ds.stage) is False
    assert stage_needs_graph_evaluation(mapped_ds.shuffle(seed=9).stage) is True
    assert len(compact_stage_non_none(base_ds.stage, cache={})) == 6
    assert isinstance(evaluate_stage_at(base_ds.stage, 99), Err)

    # Empty MixStage and orphan BatchStage evaluation / lowering
    empty_mix = MixStage(parents=(), selection_map=DatasetSelectionMap(parent_lengths=[]))
    assert int(STAGE_LENGTH_FOLD.fold(empty_mix)) == 0
    assert isinstance(evaluate_stage_at(empty_mix, 0), Err)
    empty_mix_ds: MapDataset[int] = MapDataset(_stage=empty_mix)
    assert isinstance(prove_dataset_pipeline(empty_mix_ds), Ok)

    pos_bs = parse_positive_field("batch_size", 2)
    assert isinstance(pos_bs, Ok)
    orphan_batch = BatchStage(
        parent=None,
        fallback_base_len=as_non_negative_int(0),
        cumulative_ops=(),
        batch_size=pos_bs.value,
        drop_remainder=False,
        batch_op=BatchOperation(batch_size=2),
    )
    assert int(STAGE_LENGTH_FOLD.fold(orphan_batch)) == 0
    assert evaluate_stage_at(orphan_batch, 0) == Ok([])
    orphan_batch_ds: MapDataset[int] = MapDataset(_stage=orphan_batch)
    assert isinstance(prove_dataset_pipeline(orphan_batch_ds), Ok)

    # Multi-parent mixed MapDataset, IterDataset, and DataLoader IR proofs
    mixed_ds = MapDataset.mix([MapDataset.range(3), MapDataset.range(3)])
    frozen_map_1 = lower_dataset_to_ir(batched_ds)
    frozen_map_2 = lower_dataset_to_ir(batched_ds)
    frozen_mix = lower_dataset_to_ir(mixed_ds)
    assert isinstance(frozen_map_1, Ok) and isinstance(frozen_map_2, Ok) and isinstance(frozen_mix, Ok)
    assert frozen_pipeline_graphs_equal(frozen_map_1.value, frozen_map_2.value) is True
    assert frozen_pipeline_graphs_equal(frozen_map_1.value, frozen_mix.value) is False
    pretty_ir, ir_hash = render_frozen_pipeline_graph(frozen_map_1.value)
    assert "batch" in pretty_ir and isinstance(ir_hash, int)

    proven_map = prove_dataset_pipeline(batched_ds)
    assert isinstance(proven_map, Ok)
    covariant_view: ProvenGraph[AcyclicSortedPhase] = proven_map.value
    assert len(covariant_view.ordered_node_ids) >= 2

    proven_mix = prove_dataset_pipeline(mixed_ds)
    assert isinstance(proven_mix, Ok)

    # OpsStage containing a BatchOperation and empty OpsStage
    ops_with_batch_ds: MapDataset[int] = MapDataset(
        _stage=OpsStage(
            parent=base_ds.stage,
            local_ops=(BatchOperation(batch_size=2),),
            cumulative_ops=(BatchOperation(batch_size=2),),
            seed=None,
        )
    )
    assert isinstance(prove_dataset_pipeline(ops_with_batch_ds), Ok)
    empty_ops_ds: MapDataset[int] = MapDataset(
        _stage=OpsStage(parent=base_ds.stage, local_ops=(), cumulative_ops=(), seed=None)
    )
    assert isinstance(prove_dataset_pipeline(empty_ops_ds), Ok)

    iter_ds = batched_ds.to_iter_dataset()
    assert isinstance(prove_dataset_pipeline(iter_ds), Ok)

    dl = DataLoader(
        data_source=InMemoryDataSource([1, 2, 3, 4]),
        sampler=SequentialSampler(num_records=4),
        operations=[MapOperation(lambda x: x), BatchOperation(batch_size=2)],
    )
    assert isinstance(prove_dataset_pipeline(dl), Ok)

    # _LoweringState total builders and prove_logical_graph_pipeline (cycle & schema error)
    st = _LoweringState()
    n_in = st.add_input_node("src")
    n_map = st.add_grain_node(OpName("MapDataset"), (n_in,))
    assert str(n_in) == "src_0" and str(n_map) == "grain_MapDataset_1"

    cyclic_graph = LogicalGraph(
        name="cyclic",
        nodes={
            "n0": LogicalNode(id="n0", op_type="MapDataset", domain="grain", inputs=["n1"], outputs=["n0_out"]),
            "n1": LogicalNode(id="n1", op_type="MapDataset", domain="grain", inputs=["n0"], outputs=["n1_out"]),
        },
        edges=[
            LogicalEdge(source="n0", target="n1", source_idx=0, target_idx=0, value_name="n0_out"),
            LogicalEdge(source="n1", target="n0", source_idx=0, target_idx=0, value_name="n1_out"),
        ],
        inputs=[],
        outputs=["n1"],
    )
    cyc_res = prove_logical_graph_pipeline(cyclic_graph)
    assert isinstance(cyc_res, Err) and isinstance(cyc_res.error, IrUpstreamGrainFault)

    bad_schema_graph = LogicalGraph(
        name="bad_schema",
        nodes={
            "src": LogicalNode(id="src", op_type="Input", domain="ai.onnx", inputs=[], outputs=["src_out"]),
            "b": LogicalNode(
                id="b",
                op_type="batch",
                domain="grain",
                inputs=["src_out"],
                outputs=["b_out"],
                attributes={},
            ),
        },
        edges=[LogicalEdge(source="src", target="b", source_idx=0, target_idx=0, value_name="src_out")],
        inputs=["src"],
        outputs=["b"],
    )
    schema_res = prove_logical_graph_pipeline(bad_schema_graph)
    assert isinstance(schema_res, Err) and isinstance(schema_res.error, IrUpstreamGrainFault)


def test_remaining_pure_and_boundary_branches(tmp_path: Path) -> None:
    """Exercise remaining pure error, stage, collation, checkpoint, RNG, and testing branches.

    Args:
        tmp_path (Path): Pytest temporary directory fixture.
    """
    from collections.abc import Iterator
    from typing import NamedTuple

    import numpy as np
    import zero_chex

    from tests.conftest import Param
    from zero_grain import (
        DatasetOptions,
        MapWithIndexOperation,
        PyGrainCheckpointHandler,
        assert_equal_output_after_checkpoint,
    )
    from zero_grain._rng import DeterministicGenerator, _as_jax_key, index_shuffle
    from zero_grain._types import _ZERO_JAX_NUMPY_ADAPTER, ElementTree
    from zero_grain.checkpoint import CHECKPOINT_STATE_DICT_EQ, validate_restored_state
    from zero_grain.record import _from_op_value_child
    from zero_grain.shared_memory_array import SharedMemoryArrayMetadata, _release_shared_memory_segment
    from zero_grain.testing import _trees_equal

    # 1. BatchGrainFault projecting TypeError, IndexError, and RuntimeError at boundary
    type_batch = BatchGrainFault(errors=NonEmpty(head=UnsupportedArrayConversionFault(type_name="X"), tail=()))
    idx_batch = BatchGrainFault(
        errors=NonEmpty(head=IndexOutOfBoundsFault(container_name="C", index=1, length=0), tail=())
    )
    rt_batch = BatchGrainFault(errors=NonEmpty(head=WorkerTerminationFault(exit_code=9), tail=()))
    assert isinstance(to_grain_boundary_exception(type_batch), TypeError)
    assert isinstance(to_grain_boundary_exception(idx_batch), IndexError)
    assert isinstance(to_grain_boundary_exception(rt_batch), RuntimeError)

    # 2. _rng.py edge branches: _as_jax_key(CompilerTensor), _as_jax_key(scalar ToListProtocol), _as_jax_key(None)
    t_key = compiler_array([0, 7], dtype=CompilerDType.uint32)
    assert _as_jax_key(t_key).shape == (2,)

    class _ScalarToList:
        """ZeroJaxToListProtocol stub whose tolist() returns a scalar integer."""

        @property
        def shape(self) -> tuple[int, ...]:
            """Return empty scalar shape.

            Returns:
                tuple[int, ...]: Empty shape.
            """
            return ()

        @property
        def dtype(self) -> str:
            """Return dtype string.

            Returns:
                str: ``"uint32"``.
            """
            return "uint32"

        def tolist(self) -> int:
            """Return scalar int instead of a sequence.

            Returns:
                int: Scalar ``5``.
            """
            return 5

    assert _as_jax_key(_ScalarToList()).shape == (2,)
    assert _as_jax_key(None).shape == (2,)
    with pytest.raises(TypeError, match="seed must be an integer"):
        index_shuffle(0, 5, True)
    assert isinstance(GRAIN_RNG_DISCIPLINE.split_key(DeterministicGenerator(seed=5), 0), Err)

    # 3. _stages.py edge branches: cache=None, filtered BatchStage fold, empty RepeatStage, OOB OpsStage & BatchStage,
    #    OpsStage dataset_options, and shuffle -> map_with_index graph flag
    base = MapDataset.range(4)
    assert len(compact_stage_non_none(base.stage, cache=None)) == 4
    filt_b: BatchDataset[list[int]] = base.filter(lambda x: isinstance(x, int) and x % 2 == 0).batch(2)
    assert int(STAGE_LENGTH_FOLD.fold(filt_b.stage)) == 1

    ep_one = parse_epoch_count(1)
    pos_two = parse_positive_field("batch_size", 2)
    assert isinstance(ep_one, Ok) and isinstance(pos_two, Ok)
    empty_src = SourceStage(source=InMemoryDataSource([]), num_epochs=ep_one.value, slice_range=None)
    rep_empty = RepeatStage(parent=empty_src, step_epochs=ep_one.value, reassemble_every_epoch=True)
    assert isinstance(evaluate_stage_at(rep_empty, 0), Err)
    ops_oob = OpsStage(parent=base.stage, local_ops=(MapOperation(lambda x: x),), cumulative_ops=(), seed=None)
    assert isinstance(evaluate_stage_at(ops_oob, 99), Err)

    class _NegSelectMap:
        """Selection map returning negative source index to trigger child OOB inside BatchStage."""

        def length(self) -> int:
            """Return logical length 2.

            Returns:
                int: Length 2.
            """
            return 2

        def select(self, index: int) -> tuple[int, int]:
            """Select parent 0 at negative index ``-1``.

            Args:
                index (int): Requested index.

            Returns:
                tuple[int, int]: ``(0, -1)``.
            """
            del index
            return (0, -1)

    bad_mix = MixStage(parents=(base.stage,), selection_map=_NegSelectMap())
    batch_over_bad = BatchStage(
        parent=bad_mix,
        fallback_base_len=as_non_negative_int(2),
        cumulative_ops=(),
        batch_size=pos_two.value,
        drop_remainder=False,
        batch_op=BatchOperation(batch_size=2),
    )
    assert isinstance(evaluate_stage_at(batch_over_bad, 0), Err)

    ds_opts = DatasetOptions(filter_warn_threshold_ratio=0.5)
    ops_with_opts = OpsStage(
        parent=base.stage,
        local_ops=(),
        cumulative_ops=(),
        seed=None,
        dataset_options=ds_opts,
    )
    assert extract_stage_filter_options(ops_with_opts) is ds_opts
    assert stage_needs_graph_evaluation(ops_with_opts) is False
    orphan_b = BatchStage(
        parent=None,
        fallback_base_len=as_non_negative_int(0),
        cumulative_ops=(),
        batch_size=pos_two.value,
        drop_remainder=False,
        batch_op=BatchOperation(batch_size=2),
    )
    assert extract_stage_filter_options(orphan_b) is None
    shuf_mwi: MapDataset[int] = base.shuffle(seed=3).map_with_index(MapWithIndexOperation(lambda i, x: i))
    assert stage_needs_graph_evaluation(shuf_mwi.stage) is True
    filt_shuf_iter = base.filter(lambda x: True, dataset_options=ds_opts).shuffle(seed=2).to_iter_dataset()
    assert sorted(int(v) for v in filt_shuf_iter if isinstance(v, int)) == [0, 1, 2, 3]
    mixed_filt_iter = MapDataset.mix([base, base]).filter(lambda x: True, dataset_options=ds_opts).to_iter_dataset()
    assert len(list(mixed_filt_iter)) == 8

    from unittest import mock

    from zero_orbax.core import GlobalArraySharding

    from zero_grain import put_batch_on_sharding

    gs = GlobalArraySharding()
    with mock.patch("zero_orbax.core.GlobalArraySharding.get_local_shard", return_value=None):
        placed_batch = put_batch_on_sharding(JaxArray(compiler_array([1.0, 2.0])), gs)
    assert isinstance(placed_batch, JaxArray)

    # 4. _tree.py inhomogeneous nested leaf errors across FlaxVariable, chex.dataclass, dict, NamedTuple, tuple, pad
    j2 = JaxArray(compiler_array([1.0, 2.0], dtype=CompilerDType.float32))
    j3 = JaxArray(compiler_array([1.0, 2.0, 3.0], dtype=CompilerDType.float32))
    v2 = Param(j2)
    v3 = Param(j3)
    assert isinstance(collate_elements_result([v2, v3]), Err)

    @zero_chex.dataclass
    class _Box:
        """Sample mappable dataclass holding an array.

        Attributes:
            arr (ElementTree): Wrapped array leaf.
        """

        arr: ElementTree

    class _PairNT(NamedTuple):
        """Sample NamedTuple holding an array.

        Attributes:
            arr (ElementTree): Wrapped array leaf.
        """

        arr: ElementTree

    assert isinstance(collate_elements_result([_Box(arr=j2), _Box(arr=j3)]), Err)
    assert isinstance(collate_elements_result([{"k": j2}, {"k": j3}]), Err)
    assert isinstance(collate_elements_result([_PairNT(arr=j2), _PairNT(arr=j3)]), Err)
    assert isinstance(collate_elements_result([(j2,), (j3,)]), Err)
    assert isinstance(pad_batch_elements_result([j2, j3], batch_size=4, as_jax_array=True), Err)

    # 5. _types.py stack along axis=1
    j_a = _ZERO_JAX_NUMPY_ADAPTER.array([1, 2])
    j_b = _ZERO_JAX_NUMPY_ADAPTER.array([3, 4])
    assert _ZERO_JAX_NUMPY_ADAPTER.stack([j_a, j_b], axis=1).shape == (2, 2)

    # 6. checkpoint.py, data_loader.py, options.py, record.py, shared_memory_array.py, testing.py
    d_state: CheckpointStateDict = {"version": 2, "last_seen_indices": {"0": 1}}
    assert CHECKPOINT_STATE_DICT_EQ.eq(d_state, {"version": 2, "last_seen_indices": {"0": 1}}) is True

    corrupt_dir = tmp_path / "corrupt_ckpt"
    corrupt_dir.mkdir()
    (corrupt_dir / "process_0-of-1.json").write_bytes(b"{corrupt")
    with pytest.raises(ValueError):
        PyGrainCheckpointHandler().restore(corrupt_dir)

    class _EmptyStateIter:
        """GrainIteratorProtocol stub returning non-checkpoint state dict."""

        def __iter__(self) -> Iterator[ElementTree]:
            """Return self iterator.

            Returns:
                Iterator[ElementTree]: Empty iterator.
            """
            return iter(())

        def __next__(self) -> ElementTree:
            """Raise StopIteration.

            Returns:
                ElementTree: Never returns.

            Raises:
                StopIteration: Always.
            """
            raise StopIteration

        def get_state(self) -> CheckpointStateDict:
            """Return empty ``CheckpointStateDict`` so ``_coerce_state_dict`` returns ``None``.

            Returns:
                CheckpointStateDict: Empty checkpoint mapping.
            """
            return {}

        def set_state(self, state: CheckpointStateDict) -> None:
            """No-op set_state.

            Args:
                state (CheckpointStateDict): State mapping.
            """
            del state

    validate_restored_state(d_state, _EmptyStateIter())

    dl_check = DataLoader(data_source=InMemoryDataSource([1, 2]), sampler=SequentialSampler(num_records=2))
    dl_it = iter(dl_check)
    with pytest.raises(ValueError, match="worker_count"):
        dl_it.set_state({"version": 2, "last_seen_indices": {"0": 0}, "worker_count": -1})

    assert isinstance(validate_dataset_options_pure(None, None), Valid)
    assert _from_op_value_child((1, 2)) is None

    _release_shared_memory_segment("")
    assert SharedMemoryArrayMetadata(name="nonexistent_grain_shm_seg").get_bytes() == b""

    assert _trees_equal(np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)) is True
    assert _trees_equal(np.zeros((0, 3), dtype=np.float32), np.zeros((0, 4), dtype=np.float32)) is False
    empty_jax = _ZERO_JAX_NUMPY_ADAPTER.asarray([], dtype="float32")
    assert _trees_equal(empty_jax, empty_jax) is True

    class _PlainIterLoader(DataLoader[int]):
        """DataLoader subclass whose ``__iter__`` returns a non-DataLoaderIterator object in typing fallback."""

        def __iter__(self) -> DataLoaderIterator[int]:
            """Delegate to parent iterator.

            Returns:
                DataLoaderIterator[int]: Iterator.
            """
            return super().__iter__()

    assert_equal_output_after_checkpoint(_PlainIterLoader(data_source=InMemoryDataSource([1, 2])))


def test_wave08_tier0_witnesses_and_v0_2_19_surface(tmp_path: Path) -> None:
    """Verify Wave 08 Tier-0 ``ml_switcheroo_types`` witnesses and all Grain ``v0.2.19`` APIs and branches.

    Args:
        tmp_path (Path): Pytest temporary directory fixture.
    """
    import struct
    from collections.abc import Iterator

    from zero_grain import (
        Batch,
        DatasetOptions,
        FlatMapTransform,
        ReadOptions,
        ShardOptions,
        Transformations,
    )
    from zero_grain._identifiers import (
        FLOAT_EQ,
        FLOAT_HASH,
        FLOAT_ORD,
        NON_NEGATIVE_FLOAT_EQ,
        NON_NEGATIVE_FLOAT_HASH,
        NON_NEGATIVE_FLOAT_ORD,
        NON_NEGATIVE_INT_EQ,
        NON_NEGATIVE_INT_HASH,
        NON_NEGATIVE_INT_ORD,
        POSITIVE_INT_EQ,
        POSITIVE_INT_HASH,
        POSITIVE_INT_ORD,
        SEED_U32_EQ,
        SEED_U32_HASH,
        SEED_U32_ORD,
        UNIT_INTERVAL_FLOAT_EQ,
        UNIT_INTERVAL_FLOAT_HASH,
        UNIT_INTERVAL_FLOAT_ORD,
        NonNegativeFloat,
        NonNegativeInt,
        PositiveInt,
        SeedU32,
        UnitIntervalFloat,
        parse_non_negative_float,
        parse_tier0_seed_u32,
        parse_unit_interval_float,
    )
    from zero_grain._types import (
        _ZERO_JAX_NUMPY_ADAPTER,
        DEVICE_STR_CODEC,
        DTYPE_STR_CODEC,
        TREE_DEF_EQ,
        TREE_DEF_HASH,
        TREE_DEF_PRETTY,
        UTF8_BYTES_STR_CODEC,
        Codec,
        CodecError,
        DType,
        ElementTree,
        TensorShape,
        TreeDef,
        ValidatedShape,
        validate_concrete_shape,
    )
    from zero_grain.experimental import (
        BestFitPackIterDataset,
        BOSHandling,
        CacheIterDataset,
        ConcatThenSplitIterDataset,
        ElasticIterator,
        ExecutionTrackingMode,
        FirstFitPackIterDataset,
        FlatMapIterDataset,
        FlatMapMapDataset,
        HFIterableDatasetProtocol,
        HFIterDataset,
        InterleaveIterDataset,
        LimitIterDataset,
        PackAndBatchOperation,
        ParquetIterDataset,
        PerformanceConfig,
        RebatchIterDataset,
        RepeatIterDataset,
        RngPool,
        ShapeDtypeStruct,
        ShapeDtypeStructProtocol,
        TFRecordIterDataset,
        ThreadPrefetchDatasetIterator,
        ThreadPrefetchIterDataset,
        WindowShuffleIterDataset,
        WindowShuffleMapDataset,
        WithOptionsIterDataset,
        ZipIterDataset,
        ZipMapDataset,
        device_put,
        get_next_index,
        multithread_prefetch,
        pick_performance_config,
        set_next_index,
    )

    # 1. Tier-0 ml_switcheroo_types witnesses re-exported from _identifiers.py and _types.py
    assert FLOAT_EQ.eq(1.5, 1.5) is True
    assert FLOAT_EQ.eq(float("nan"), float("nan")) is True
    assert FLOAT_ORD.compare(1.25, 2.5) is Ordering.LT
    assert FLOAT_ORD.compare(2.5, 1.25) is Ordering.GT
    assert FLOAT_ORD.compare(1.5, 1.5) is Ordering.EQ
    assert FLOAT_HASH.hash_value(0.0) == FLOAT_HASH.hash_value(-0.0)

    p1 = parse_positive_field("p", 3)
    p2 = parse_positive_field("p", 5)
    assert isinstance(p1, Ok) and isinstance(p2, Ok)
    pos_val: PositiveInt = p1.value
    assert POSITIVE_INT_EQ.eq(pos_val, p1.value) is True
    assert POSITIVE_INT_ORD.compare(pos_val, p2.value) is Ordering.LT
    assert POSITIVE_INT_HASH.hash_value(pos_val) == POSITIVE_INT_HASH.hash_value(p1.value)

    nn1 = parse_non_negative_field("n", 0)
    nn2 = parse_non_negative_field("n", 4)
    assert isinstance(nn1, Ok) and isinstance(nn2, Ok)
    nn_val: NonNegativeInt = nn1.value
    assert NON_NEGATIVE_INT_EQ.eq(nn_val, nn1.value) is True
    assert NON_NEGATIVE_INT_ORD.compare(nn_val, nn2.value) is Ordering.LT
    assert NON_NEGATIVE_INT_HASH.hash_value(nn_val) == NON_NEGATIVE_INT_HASH.hash_value(nn1.value)

    s_tier0 = parse_tier0_seed_u32(123)
    assert isinstance(s_tier0, Ok)
    seed_val: SeedU32 = s_tier0.value
    assert SEED_U32_EQ.eq(seed_val, s_tier0.value) is True
    assert SEED_U32_ORD.compare(seed_val, s_tier0.value) is Ordering.EQ
    assert SEED_U32_HASH.hash_value(seed_val) == SEED_U32_HASH.hash_value(s_tier0.value)

    u_tier0 = parse_unit_interval_float(0.5)
    assert isinstance(u_tier0, Ok)
    u_val: UnitIntervalFloat = u_tier0.value
    assert UNIT_INTERVAL_FLOAT_EQ.eq(u_val, u_tier0.value) is True
    assert UNIT_INTERVAL_FLOAT_ORD.compare(u_val, u_tier0.value) is Ordering.EQ
    assert UNIT_INTERVAL_FLOAT_HASH.hash_value(u_val) == UNIT_INTERVAL_FLOAT_HASH.hash_value(u_tier0.value)

    nnf_tier0 = parse_non_negative_float(2.5)
    assert isinstance(nnf_tier0, Ok)
    nnf_val: NonNegativeFloat = nnf_tier0.value
    assert NON_NEGATIVE_FLOAT_EQ.eq(nnf_val, nnf_tier0.value) is True
    assert NON_NEGATIVE_FLOAT_ORD.compare(nnf_val, nnf_tier0.value) is Ordering.EQ
    assert NON_NEGATIVE_FLOAT_HASH.hash_value(nnf_val) == NON_NEGATIVE_FLOAT_HASH.hash_value(nnf_tier0.value)

    dt_dec = DTYPE_STR_CODEC.decode("float32")
    assert isinstance(dt_dec, Ok) and dt_dec.value == DType("float32")
    dev_dec = DEVICE_STR_CODEC.decode("cpu:0")
    assert isinstance(dev_dec, Ok) and DEVICE_STR_CODEC.encode(dev_dec.value) == "cpu:0"
    utf8_codec: Codec[bytes, str] = UTF8_BYTES_STR_CODEC
    assert utf8_codec.decode(utf8_codec.encode("grain")) == Ok("grain")
    assert CodecError(path=(), expected="str", actual_description="int", message="bad").message == "bad"
    raw_shape = TensorShape((2, 4))
    assert raw_shape.dims == (2, 4)
    v_shape_res = validate_concrete_shape((2, 4))
    assert isinstance(v_shape_res, Valid)
    v_shape: ValidatedShape = v_shape_res.value
    assert tuple(v_shape) == (2, 4)
    td_leaf = TreeDef(node_type=type(None))
    assert TREE_DEF_EQ.eq(td_leaf, td_leaf) is True
    assert isinstance(TREE_DEF_HASH.hash_value(td_leaf), int)
    assert len(TREE_DEF_PRETTY.render(td_leaf)) > 0

    # 2. ExecutionTrackingMode, DatasetOptions.min_shm_size, Transformations, FlatMapTransform(max_fan_out=...)
    opts = DatasetOptions(
        filter_warn_threshold_ratio=0.8,
        filter_raise_threshold_ratio=0.95,
        execution_tracking_mode=ExecutionTrackingMode.STAGE_TIMING,
        min_shm_size=2048,
    )
    assert opts.execution_tracking_mode is ExecutionTrackingMode.STAGE_TIMING and opts.min_shm_size == 2048
    with pytest.raises(ValueError, match="min_shm_size"):
        DatasetOptions(min_shm_size=-1)

    t_seq = Transformations(Batch(2), named=Batch(4))
    assert len(t_seq) == 2

    class _BoundedFlatMap(FlatMapTransform[ElementTree, ElementTree]):
        """Sample ``FlatMapTransform`` overriding ``max_fan_out`` via ``__init__``."""

        def flat_map(self, element: ElementTree) -> list[ElementTree]:
            """Expand ``element`` into a two-item list.

            Args:
                element (ElementTree): Input element.

            Returns:
                list[ElementTree]: Two-element expansion.
            """
            return [element, element]

    fm_custom = _BoundedFlatMap(max_fan_out=3)
    assert fm_custom.max_fan_out == 3
    assert list(FlatMapIterDataset(MapDataset.range(2), fm_custom)) == [0, 0, 1, 1]
    assert list(FlatMapMapDataset(MapDataset.range(2), fm_custom)) == [0, 0, 1, 1]
    with pytest.raises(ValueError, match="max_fan_out"):
        _BoundedFlatMap(max_fan_out=0)

    # 3. ShapeDtypeStruct, HFIterDataset, PerformanceConfig, pick_performance_config, RngPool
    sds = ShapeDtypeStruct(shape=(4, 8), dtype="float32")
    sds_proto: ShapeDtypeStructProtocol = sds
    assert isinstance(sds_proto, ShapeDtypeStructProtocol)
    assert sds_proto.shape == (4, 8) and sds_proto.dtype == "float32"

    class _StubHFStream:
        """Streaming dataset satisfying ``HFIterableDatasetProtocol``."""

        def __iter__(self) -> Iterator[ElementTree]:
            """Yield two dictionary rows.

            Returns:
                Iterator[ElementTree]: Row iterator.
            """
            return iter([{"tok": 1}, {"tok": 2}])

    hf_stub: HFIterableDatasetProtocol = _StubHFStream()
    assert isinstance(hf_stub, HFIterableDatasetProtocol)
    hf_iter_ds = HFIterDataset(hf_stub)
    assert list(hf_iter_ds) == [{"tok": 1}, {"tok": 2}]

    assert PerformanceConfig().read_options is None
    perf_a: PerformanceConfig = pick_performance_config(
        MapDataset.range(10),
        ram_budget_mb=256,
        max_workers=None,
        max_buffer_size=None,
        samples_to_check=2,
    )
    assert isinstance(perf_a, PerformanceConfig)
    assert perf_a.multiprocessing_options is not None and perf_a.multiprocessing_options.num_workers == 0
    perf_b = pick_performance_config(
        MapDataset.range(2),
        ram_budget_mb=512,
        max_workers=2,
        max_buffer_size=4,
        samples_to_check=5,
    )
    assert perf_b.multiprocessing_options is not None and perf_b.multiprocessing_options.num_workers == 2
    assert perf_b.read_options is not None and perf_b.read_options.prefetch_buffer_size == 4

    pool = RngPool(seed=99)
    assert pool.seed == 99 and pool.acquire(0).integers(0, 1000) == pool.acquire(0).integers(0, 1000)

    # 4. InterleaveIterDataset(make_iter_buffer_size=...), FirstFitPackIterDataset, BestFitPackIterDataset
    il_ds = InterleaveIterDataset(
        [MapDataset.range(2), MapDataset.range(10, 12)],
        cycle_length=2,
        num_make_iter_threads=1,
        make_iter_buffer_size=2,
        iter_buffer_size=1,
    )
    assert list(il_ds) == [0, 10, 1, 11]

    ff_ds = FirstFitPackIterDataset(
        MapDataset.source([[1, 2], [3], [4, 5, 6]]),
        length_struct=3,
        num_packing_bins=2,
        seed=11,
        shuffle_bins=False,
        shuffle_bins_group_by_feature="grp",
        meta_features=("meta",),
        pack_alignment_struct=1,
        padding_struct=0,
    )
    assert list(ff_ds) == [[1, 2, 3], [4, 5, 6]]

    bf_scalar = BestFitPackIterDataset(
        MapDataset.source([[5, 5], [6, 6, 6], [7], [8]]),
        length_struct=4,
        num_packing_bins=2,
        seed=5,
        shuffle_bins=False,
        padding_struct=0,
    )
    assert list(bf_scalar) == [[5, 5, 8, 0], [6, 6, 6, 7]]

    bf_dict = BestFitPackIterDataset(
        MapDataset.source([{"a": [1, 2]}, {"a": [3]}, {"a": [4, 5]}]),
        length_struct={"a": 3},
        num_packing_bins=2,
        seed=3,
        shuffle_bins=True,
        padding_struct={"a": 0},
    )
    assert len(list(bf_dict)) == 2

    # 5. ConcatThenSplitIterDataset (int & dict length_struct, BOSHandling modes)
    cts_int_plain = ConcatThenSplitIterDataset(
        MapDataset.source([[10, 11], 12, [13, 14, 15]]),
        length_struct=3,
        bos_handling=BOSHandling.DO_NOTHING,
    )
    assert list(cts_int_plain) == [[10, 11, 12], [13, 14, 15]]

    cts_int_bos = ConcatThenSplitIterDataset(
        MapDataset.source([[10, 11], [12, 13]]),
        length_struct=2,
        bos_handling=BOSHandling.REPLACE_FIRST_TOKEN_WITH_BOS,
        bos_token_id=99,
    )
    assert list(cts_int_bos) == [[99, 11], [99, 13]]

    cts_dict_bos = ConcatThenSplitIterDataset(
        MapDataset.source(["skip_non_mapping", {"x": [1, 2, 3], "y": 10}, {"x": 4, "y": [20, 30, 40]}]),
        length_struct={"x": 2, "y": 2},
        bos_handling=BOSHandling.REPLACE_FIRST_TOKEN_WITH_BOS,
        bos_features=("x",),
        bos_token_id=77,
    )
    assert list(cts_dict_bos) == [{"x": [77, 2], "y": [10, 20]}, {"x": [77, 4], "y": [30, 40]}]

    cts_dict_plain = ConcatThenSplitIterDataset(
        MapDataset.source([{"x": [1, 2]}]),
        length_struct={"x": 2},
        bos_handling=BOSHandling.DO_NOTHING,
    )
    assert list(cts_dict_plain) == [{"x": [1, 2]}]

    # 6. CacheIterDataset, LimitIterDataset, RepeatIterDataset, RebatchIterDataset, PackAndBatchOperation
    cache_ds = CacheIterDataset(MapDataset.range(3))
    assert list(cache_ds) == [0, 1, 2]
    assert list(cache_ds._iter_cached()) == [0, 1, 2]

    assert list(LimitIterDataset(MapDataset.range(5), count=0)) == []
    assert list(LimitIterDataset(MapDataset.range(5), count=2)) == [0, 1]
    assert list(LimitIterDataset(MapDataset.range(2), count=5)) == [0, 1]

    assert list(RepeatIterDataset(MapDataset.range(2))) == [0, 1]
    assert list(RepeatIterDataset(MapDataset.range(2), num_epochs=2)) == [0, 1, 0, 1]

    arr_1d = _ZERO_JAX_NUMPY_ADAPTER.array([1, 2])
    arr_0d = _ZERO_JAX_NUMPY_ADAPTER.array(3)
    rebatch_parent = MapDataset.source([arr_1d, arr_0d, [4, 5], 6, 7])
    assert list(RebatchIterDataset(rebatch_parent, batch_size=3, drop_remainder=False)) == [
        [1, 2, 3],
        [4, 5, 6],
        [7],
    ]
    assert list(RebatchIterDataset(rebatch_parent, batch_size=3, drop_remainder=True)) == [
        [1, 2, 3],
        [4, 5, 6],
    ]

    pab_op = PackAndBatchOperation(length_struct=3, batch_size=2, max_sequences_per_bin=2)
    pab_out_1 = list(
        pab_op(
            [
                None,
                Record(metadata=None, data=[1, 2]),
                Record(metadata=None, data=[3]),
                Record(metadata=None, data=[4, 5, 6]),
            ]
        )
    )
    assert len(pab_out_1) == 1 and pab_out_1[0].data == [[1, 2, 3], [4, 5, 6]]
    pab_plain = PackAndBatchOperation(length_struct=2, batch_size=1)
    pab_out_2 = list(pab_plain([Record(metadata=RecordMetadata(index=0, record_key=0), data=[9, 8])]))
    assert len(pab_out_2) == 1 and pab_out_2[0].metadata is not None and pab_out_2[0].metadata.index == 0

    # 7. ParquetIterDataset & TFRecordIterDataset
    with pytest.raises(ValueError, match="Parquet file does not exist"):
        ParquetIterDataset(tmp_path / "missing.parquet")
    pq_file = tmp_path / "rows.parquet"
    pq_file.write_text('\n{"id": 1}\n   \n{"id": 2}\n', encoding="utf-8")
    assert list(ParquetIterDataset(pq_file)) == [{"id": 1}, {"id": 2}]

    with pytest.raises(ValueError, match="TFRecord file does not exist"):
        TFRecordIterDataset(tmp_path / "missing.tfrecord")
    tfr_file = tmp_path / "data.tfrecord"
    rec1 = b"alpha"
    rec2 = b"beta"
    tfr_bytes = (
        struct.pack("<QI", len(rec1), 0)
        + rec1
        + struct.pack("<I", 0)
        + struct.pack("<QI", len(rec2), 0)
        + rec2
        + struct.pack("<I", 0)
    )
    tfr_file.write_bytes(tfr_bytes)
    assert list(TFRecordIterDataset(tfr_file)) == [b"alpha", b"beta"]

    trunc_tfr = tmp_path / "trunc.tfrecord"
    trunc_tfr.write_bytes(struct.pack("<QI", 64, 0) + b"short")
    with pytest.raises(ValueError, match="Truncated TFRecord"):
        list(TFRecordIterDataset(trunc_tfr))

    # 8. Prefetch, WindowShuffle, WithOptions, Zip, ElasticIterator, device_put, get_next_index, set_next_index
    mp_ds = multithread_prefetch(MapDataset.range(3), num_threads=1, buffer_size=2, sequential_slice=True)
    tp_iter_ds = ThreadPrefetchIterDataset(mp_ds, prefetch_buffer_size=2)
    tp_it = ThreadPrefetchDatasetIterator(tp_iter_ds, prefetch_buffer_size=2)
    assert list(tp_it) == [0, 1, 2]

    ws_map = WindowShuffleMapDataset(MapDataset.range(5), window_size=2, seed=7)
    assert sorted(int(v) for v in ws_map if isinstance(v, int)) == [0, 1, 2, 3, 4]
    ws_iter_rev = WindowShuffleIterDataset(MapDataset.range(5), window_size=2, seed=7, reverse=True)
    assert sorted(int(v) for v in ws_iter_rev if isinstance(v, int)) == [0, 1, 2, 3, 4]
    ws_iter_fwd = WindowShuffleIterDataset(MapDataset.range(4), window_size=2, seed=7, reverse=False)
    assert sorted(int(v) for v in ws_iter_fwd if isinstance(v, int)) == [0, 1, 2, 3]

    with_opts_ds = WithOptionsIterDataset(MapDataset.range(3), opts)
    assert list(with_opts_ds) == [0, 1, 2] and with_opts_ds.options is opts

    assert list(ZipMapDataset([])) == []
    assert list(ZipMapDataset([MapDataset.range(3), MapDataset.range(10, 12)])) == [(0, 10), (1, 11)]
    assert list(ZipIterDataset([])) == []
    assert list(ZipIterDataset([MapDataset.range(2), MapDataset.range(10, 12)], strict=True)) == [(0, 10), (1, 11)]
    assert list(ZipIterDataset([MapDataset.range(2), MapDataset.range(10, 14)], strict=False)) == [(0, 10), (1, 11)]
    with pytest.raises(ValueError, match="expected"):
        list(ZipIterDataset([MapDataset.range(2), MapDataset.range(10, 14)], strict=True))

    with pytest.raises(ValueError, match="expected"):
        ElasticIterator(MapDataset.range(6), global_batch_size=3, shard_options=ShardOptions(0, 2))
    el_s0 = ElasticIterator(
        MapDataset.range(5),
        global_batch_size=4,
        shard_options=ShardOptions(shard_index=0, shard_count=2, drop_remainder=True),
        read_options=ReadOptions(num_threads=1, prefetch_buffer_size=2),
    )
    assert list(el_s0) == [[0, 1]]
    el_s1 = ElasticIterator(
        MapDataset.range(5),
        global_batch_size=4,
        shard_options=ShardOptions(shard_index=1, shard_count=2, drop_remainder=False),
    )
    assert list(el_s1) == [[2, 3]]

    dev_ds = device_put(
        MapDataset.source([{"n": 5, "tag": "cpu"}]),
        device="cpu",
        cpu_buffer_size=2,
        device_buffer_size=2,
    )
    dev_items = list(dev_ds)
    assert len(dev_items) == 1 and isinstance(dev_items[0], dict) and dev_items[0]["tag"] == "cpu"
    assert isinstance(dev_items[0]["n"], JaxArray)

    ds_seek_it = iter(MapDataset.range(4).to_iter_dataset())
    assert get_next_index(ds_seek_it) == 0
    assert next(ds_seek_it) == 0 and get_next_index(ds_seek_it) == 1
    set_next_index(ds_seek_it, 3)
    assert get_next_index(ds_seek_it) == 3 and next(ds_seek_it) == 3
    set_next_index(ds_seek_it, 0)
    assert get_next_index(ds_seek_it) == 0 and next(ds_seek_it) == 0

    dl_seek = DataLoader(data_source=InMemoryDataSource([10, 20, 30]), sampler=SequentialSampler(num_records=3))
    dl_seek_it = iter(dl_seek)
    set_next_index(dl_seek_it, 2)
    assert get_next_index(dl_seek_it) == 2 and next(dl_seek_it) == 30
