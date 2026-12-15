"""ml-switcheroo-compiler v0.0.5 FrontendDialectContract, CheckedIso, and Codec witnesses for zero-grain."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ml_switcheroo_compiler.contracts import (
    CheckedIso,
    DialectEqualityWitnesses,
    DialectLawSamples,
    FrontendDialectContract,
    FunctionalizedModule,
    PureForwardFn,
    SpatialLayout,
    StateParadigm,
    TensorTree,
    verify_frontend_dialect_laws,
)
from ml_switcheroo_compiler.core.device import Device as CompilerDevice
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    InvariantViolationFault,
)
from ml_switcheroo_compiler.core.tensor import Tensor as CompilerTensor
from ml_switcheroo_compiler.ops import add as _compiler_add
from ml_switcheroo_compiler.ops import array as _compiler_array
from ml_switcheroo_compiler.ops import matmul as _compiler_matmul
from ml_switcheroo_ir import (
    Codec,
    Err,
    NonEmpty,
    Ok,
    Result,
    Validation,
)
from zero_jax._algebra.dialect import (
    COMPILER_TENSOR_VALUE_EQ,
    ZERO_JAX_ARRAY_EQ,
    ZERO_JAX_DEVICE_CODEC,
    ZERO_JAX_DEVICE_EQ,
    ZERO_JAX_DTYPE_CODEC,
    ZERO_JAX_DTYPE_STR_EQ,
)
from zero_jax.api.core import Device as JaxDevice
from zero_jax.numpy import ndarray as JaxArray

from zero_grain._rng import (
    DETERMINISTIC_GENERATOR_EQ,
    GRAIN_RNG_DISCIPLINE,
    DeterministicGenerator,
)
from zero_grain._types import JAX_COMPILER_TENSOR_ISO

ZERO_GRAIN_TENSOR_ISO: CheckedIso[JaxArray, CompilerTensor] = JAX_COMPILER_TENSOR_ISO
ZERO_GRAIN_DTYPE_CODEC: Codec[CompilerDType, str] = ZERO_JAX_DTYPE_CODEC
ZERO_GRAIN_DEVICE_CODEC: Codec[CompilerDevice, JaxDevice] = ZERO_JAX_DEVICE_CODEC


@dataclass(frozen=True, slots=True)
class GrainPipelineModule:
    """Pure functional PyTree pipeline transform module witnessing ``StateParadigm.PURE_PYTREE``.

    Attributes:
        params (dict[str, CompilerTensor]): Immutable mapping of transform parameter tensors.
        buffers (dict[str, CompilerTensor]): Immutable mapping of non-trainable pipeline state buffers.
        forward_fn (PureForwardFn): Pure transition function ``(params, buffers, inputs) -> Result[..., (out, buffers)]``.
    """

    params: dict[str, CompilerTensor]
    buffers: dict[str, CompilerTensor]
    forward_fn: PureForwardFn


def _extract_tensor_dict(
    tree: TensorTree,
    subsystem: str,
) -> Result[CompilerDomainError, dict[str, CompilerTensor]]:
    """Validate and extract a flat ``dict[str, CompilerTensor]`` from a ``TensorTree`` mapping.

    Args:
        tree (TensorTree): Candidate tensor tree expected to be a string-keyed mapping of ``CompilerTensor``.
        subsystem (str): Diagnostic subsystem identifier.

    Returns:
        Result[CompilerDomainError, dict[str, CompilerTensor]]: ``Ok`` tensor dictionary or ``Err``.
    """
    if not isinstance(tree, Mapping):
        return Err(
            InvariantViolationFault(
                subsystem=subsystem,
                invariant="expected_mapping_tensor_tree",
                context=f"Expected Mapping[str, Tensor], got {type(tree)}",
            )
        )
    extracted: dict[str, CompilerTensor] = {}
    for key, val in tree.items():
        if not isinstance(val, CompilerTensor):
            return Err(
                InvariantViolationFault(
                    subsystem=subsystem,
                    invariant="expected_tensor_leaf",
                    context=f"Key {key!r} did not hold a CompilerTensor leaf",
                )
            )
        extracted[str(key)] = val
    return Ok(extracted)


def functionalize_grain_module(
    module: GrainPipelineModule,
) -> Result[CompilerDomainError, FunctionalizedModule[GrainPipelineModule]]:
    """Decompose a ``GrainPipelineModule`` into a ``FunctionalizedModule`` witness record.

    Args:
        module (GrainPipelineModule): Pure PyTree pipeline transform module.

    Returns:
        Result[CompilerDomainError, FunctionalizedModule[GrainPipelineModule]]: ``Ok`` functionalized witness.
    """

    def _reconstruct(
        params_tree: TensorTree,
        buffers_tree: TensorTree,
    ) -> Result[CompilerDomainError, GrainPipelineModule]:
        """Reconstruct ``GrainPipelineModule`` from updated parameter and buffer trees.

        Args:
            params_tree (TensorTree): Reconstructed trainable parameter tree.
            buffers_tree (TensorTree): Reconstructed non-trainable buffer tree.

        Returns:
            Result[CompilerDomainError, GrainPipelineModule]: ``Ok`` rebuilt module or ``Err``.
        """
        params_res = _extract_tensor_dict(params_tree, "zero_grain.functionalize.params")
        if isinstance(params_res, Err):
            return params_res
        buffers_res = _extract_tensor_dict(buffers_tree, "zero_grain.functionalize.buffers")
        if isinstance(buffers_res, Err):
            return buffers_res
        return Ok(
            GrainPipelineModule(
                params=params_res.value,
                buffers=buffers_res.value,
                forward_fn=module.forward_fn,
            )
        )

    return Ok(
        FunctionalizedModule(
            trainable_params=dict(module.params),
            non_trainable_buffers=dict(module.buffers),
            pure_forward=module.forward_fn,
            reconstruct=_reconstruct,
        )
    )


ZERO_GRAIN_EQUALITY_WITNESSES: DialectEqualityWitnesses[
    JaxArray,
    str,
    JaxDevice,
    DeterministicGenerator,
] = DialectEqualityWitnesses(
    frontend_tensor_eq=ZERO_JAX_ARRAY_EQ,
    compiler_tensor_eq=COMPILER_TENSOR_VALUE_EQ,
    dtype_eq=ZERO_JAX_DTYPE_STR_EQ,
    device_eq=ZERO_JAX_DEVICE_EQ,
    rng_eq=DETERMINISTIC_GENERATOR_EQ,
)

ZERO_GRAIN_DIALECT_CONTRACT: FrontendDialectContract[
    JaxArray,
    str,
    JaxDevice,
    GrainPipelineModule,
    DeterministicGenerator,
] = FrontendDialectContract(
    dialect_name="zero_grain",
    spatial_layout=SpatialLayout.NHWC,
    state_paradigm=StateParadigm.PURE_PYTREE,
    tensor_iso=ZERO_GRAIN_TENSOR_ISO,
    dtype_codec=ZERO_GRAIN_DTYPE_CODEC,
    device_codec=ZERO_GRAIN_DEVICE_CODEC,
    functionalize_module=functionalize_grain_module,
    rng_discipline=GRAIN_RNG_DISCIPLINE,
)


def _affine_batch_forward(
    params: TensorTree,
    buffers: TensorTree,
    inputs: tuple[CompilerTensor, ...],
) -> Result[CompilerDomainError, tuple[TensorTree, TensorTree]]:
    """Execute a pure affine batch normalization transform ``x @ scale + shift``.

    Args:
        params (TensorTree): Mapping containing ``"scale"`` and ``"shift"`` tensors.
        buffers (TensorTree): Mapping of non-trainable pipeline step buffers.
        inputs (tuple[CompilerTensor, ...]): Single-element input batch tensor tuple.

    Returns:
        Result[CompilerDomainError, tuple[TensorTree, TensorTree]]: ``Ok((transformed, buffers))`` or ``Err``.
    """
    p_res = _extract_tensor_dict(params, "zero_grain.sample_module.params")
    if isinstance(p_res, Err):
        return p_res
    if not inputs:
        return Err(
            InvariantViolationFault(
                subsystem="zero_grain.sample_module",
                invariant="non_empty_inputs",
                context="Expected at least one input batch tensor",
            )
        )
    prod = _compiler_matmul(inputs[0], p_res.value["scale"])
    out = _compiler_add(prod, p_res.value["shift"])
    return Ok((out, buffers))


def build_grain_dialect_samples() -> DialectLawSamples[
    JaxArray,
    str,
    JaxDevice,
    GrainPipelineModule,
    DeterministicGenerator,
]:
    """Construct canonical sample values covering all five ``FrontendDialectContract`` law axes.

    Returns:
        DialectLawSamples[JaxArray, str, JaxDevice, GrainPipelineModule, DeterministicGenerator]:
            Sample suite for verifying ``ZERO_GRAIN_DIALECT_CONTRACT``.
    """
    t_a = _compiler_array([[1.0, 2.0], [3.0, 4.0]], dtype=CompilerDType.float32)
    t_b = _compiler_array([10, 20, 30], dtype=CompilerDType.int32)
    t_scale = _compiler_array([[0.5, -1.0], [1.5, 2.0]], dtype=CompilerDType.float32)
    t_shift = _compiler_array([0.25, -0.25], dtype=CompilerDType.float32)
    t_epoch = _compiler_array([1], dtype=CompilerDType.int32)
    sample_mod = GrainPipelineModule(
        params={"scale": t_scale, "shift": t_shift},
        buffers={"epoch": t_epoch},
        forward_fn=_affine_batch_forward,
    )
    return DialectLawSamples(
        frontend_tensors=(JaxArray(t_a), JaxArray(t_b)),
        compiler_tensors=(t_a, t_b),
        frontend_dtypes=("float32", "float64", "int32", "bool"),
        compiler_dtypes=(
            CompilerDType.float32,
            CompilerDType.float64,
            CompilerDType.int32,
            CompilerDType.bool,
        ),
        frontend_devices=(JaxDevice("cpu", 0), JaxDevice("cpu", 1)),
        compiler_devices=(CompilerDevice("cpu", 0), CompilerDevice("cpu", 1)),
        sample_modules=(sample_mod,),
        sample_inputs=(t_a,),
        sample_rngs=(
            DeterministicGenerator(seed=0),
            DeterministicGenerator(seed=42),
            DeterministicGenerator(seed=None),
        ),
    )


def verify_zero_grain_dialect_contract() -> Validation[NonEmpty[CompilerDomainError], None]:
    """Verify that ``ZERO_GRAIN_DIALECT_CONTRACT`` satisfies all ``FrontendDialectContract`` round-trip laws.

    Returns:
        Validation[NonEmpty[CompilerDomainError], None]: ``Valid(None)`` when all laws hold.
    """
    return verify_frontend_dialect_laws(
        ZERO_GRAIN_DIALECT_CONTRACT,
        ZERO_GRAIN_EQUALITY_WITNESSES,
        build_grain_dialect_samples(),
    )


__all__ = [
    "GrainPipelineModule",
    "ZERO_GRAIN_DEVICE_CODEC",
    "ZERO_GRAIN_DIALECT_CONTRACT",
    "ZERO_GRAIN_DTYPE_CODEC",
    "ZERO_GRAIN_EQUALITY_WITNESSES",
    "ZERO_GRAIN_TENSOR_ISO",
    "build_grain_dialect_samples",
    "functionalize_grain_module",
    "verify_zero_grain_dialect_contract",
]
