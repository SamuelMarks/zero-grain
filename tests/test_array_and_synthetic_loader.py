"""Unit and typing tests for InMemoryArrayDataSource, synthetic_batch_loader, and zero-copy tensor stacking."""

from __future__ import annotations

import pytest
import zero_jax.numpy as jnp
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.tensor import Tensor as CompilerTensor
from ml_switcheroo_compiler.core.tensor import TensorConfig as CompilerTensorConfig
from ml_switcheroo_ir import Err, Ok

import zero_grain
from zero_grain import (
    InMemoryArrayDataSource,
    SyntheticBatchDataSource,
    SyntheticBatchLoader,
    load,
    synthetic_batch_loader,
)
from zero_grain._errors import InhomogeneousBatchShapeFault
from zero_grain._tree import convert_leaf_batch_result
from zero_grain.data_sources import validate_in_memory_array_records_pure


def test_in_memory_array_data_source_jax_compiler_and_column_mappings() -> None:
    """Verify O(1) zero-copy slicing, negative indexing, and error validation on InMemoryArrayDataSource."""
    arr_src = InMemoryArrayDataSource(jnp.array([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]], dtype="float32"))
    assert len(arr_src) == 3
    assert repr(arr_src) == "InMemoryArrayDataSource(len=3)"
    first_row: jnp.ndarray = arr_src[0]
    last_row: jnp.ndarray = arr_src[-1]
    assert isinstance(first_row, jnp.ndarray)
    assert first_row.tolist() == [10.0, 20.0]
    assert last_row.tolist() == [50.0, 60.0]

    with pytest.raises(IndexError, match="out of range"):
        _ = arr_src[3]
    with pytest.raises(IndexError, match="out of range"):
        _ = arr_src[-4]

    ct_matrix = CompilerTensor([[1.0, 2.0], [3.0, 4.0]], CompilerTensorConfig((2, 2), CompilerDType.Float32, None))
    ct_src = InMemoryArrayDataSource(ct_matrix)
    assert len(ct_src) == 2
    ct_row: CompilerTensor = ct_src[1]
    assert isinstance(ct_row, CompilerTensor)
    assert ct_row.shape == (2,)

    col_src = InMemoryArrayDataSource(
        {
            "inputs": jnp.array([[1.0, 2.0], [3.0, 4.0]], dtype="float32"),
            "targets": jnp.array([0, 1], dtype="int32"),
        }
    )
    assert len(col_src) == 2
    assert repr(col_src) == "InMemoryArrayDataSource(columns=[inputs,targets], len=2)"
    rec0: dict[str, jnp.ndarray] = col_src[0]
    assert isinstance(rec0["inputs"], jnp.ndarray)
    assert rec0["inputs"].tolist() == [1.0, 2.0]
    assert rec0["targets"].scalar_int() == 0

    # Validation failures: 0-D array, empty mapping, 0-D column, mismatched column lengths
    scalar_arr = jnp.array(1.0, dtype="float32")
    assert isinstance(validate_in_memory_array_records_pure(scalar_arr), Err)
    with pytest.raises(ValueError, match="ndim >= 1"):
        _ = InMemoryArrayDataSource(scalar_arr)

    empty_cols: dict[str, jnp.ndarray] = {}
    with pytest.raises(ValueError, match="at least one column"):
        _ = InMemoryArrayDataSource(empty_cols)

    with pytest.raises(ValueError, match="Column 'bad'"):
        _ = InMemoryArrayDataSource({"bad": scalar_arr})

    with pytest.raises(ValueError, match="does not match expected length"):
        _ = InMemoryArrayDataSource(
            {
                "a": jnp.zeros((2, 3), dtype="float32"),
                "b": jnp.zeros((4, 3), dtype="float32"),
            }
        )


def test_zero_copy_compiler_tensor_batch_stacking_and_load_as_jax_array() -> None:
    """Verify convert_leaf_batch_result stacks CompilerTensor directly and load(..., as_jax_array=True) yields JaxArray."""
    t0 = CompilerTensor([1.5, 2.5], CompilerTensorConfig((2,), CompilerDType.Float32, None))
    t1 = CompilerTensor([3.5, 4.5], CompilerTensorConfig((2,), CompilerDType.Float32, None))
    stacked_res = convert_leaf_batch_result([t0, t1])
    assert isinstance(stacked_res, Ok)
    assert isinstance(stacked_res.value, CompilerTensor)
    assert stacked_res.value.shape == (2, 2)

    s0 = CompilerTensor(1.0, CompilerTensorConfig((), CompilerDType.Float32, None))
    s1 = CompilerTensor(2.0, CompilerTensorConfig((), CompilerDType.Float32, None))
    stacked_0d = convert_leaf_batch_result([s0, s1])
    assert isinstance(stacked_0d, Ok)
    assert isinstance(stacked_0d.value, CompilerTensor)
    assert stacked_0d.value.shape == (2,)

    bad_t = CompilerTensor([1.0, 2.0, 3.0], CompilerTensorConfig((3,), CompilerDType.Float32, None))
    inhom_res = convert_leaf_batch_result([t0, bad_t])
    assert isinstance(inhom_res, Err)
    assert isinstance(inhom_res.error, InhomogeneousBatchShapeFault)

    # zero_grain.load(..., as_jax_array=True) stacks raw Python numeric sequences into jnp.ndarray batches
    jax_loader = load([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], batch_size=2, as_jax_array=True)
    batches = list(jax_loader)
    assert len(batches) == 2
    assert isinstance(batches[0], jnp.ndarray)
    assert batches[0].shape == (2, 2)


def test_synthetic_batch_loader_determinism_modes_and_edge_cases() -> None:
    """Verify SyntheticBatchDataSource and synthetic_batch_loader classification, regression, empty, and error modes."""
    assert zero_grain.python.InMemoryArrayDataSource is InMemoryArrayDataSource
    assert zero_grain.python.SyntheticBatchDataSource is SyntheticBatchDataSource
    assert zero_grain.python.SyntheticBatchLoader is SyntheticBatchLoader
    assert zero_grain.python.synthetic_batch_loader is synthetic_batch_loader

    # 1. Classification mode with num_classes=5 and deterministic seed reproducibility
    cls_loader_a: SyntheticBatchLoader = synthetic_batch_loader(
        num_records=5,
        batch_size=2,
        input_shape=(3, 4),
        num_classes=5,
        seed=42,
        shuffle=True,
        drop_remainder=True,
    )
    assert isinstance(cls_loader_a, SyntheticBatchLoader)
    cls_loader_b: SyntheticBatchLoader = synthetic_batch_loader(
        num_records=5,
        batch_size=2,
        input_shape=(3, 4),
        num_classes=5,
        seed=42,
        shuffle=True,
        drop_remainder=True,
    )
    batches_a: list[dict[str, jnp.ndarray]] = list(cls_loader_a)
    batches_b: list[dict[str, jnp.ndarray]] = list(cls_loader_b)
    assert len(batches_a) == 2
    assert batches_a[0]["inputs"].shape == (2, 3, 4)
    assert batches_a[0]["targets"].shape == (2,)
    assert batches_a[0]["inputs"].tolist() == batches_b[0]["inputs"].tolist()
    assert batches_a[0]["targets"].tolist() == batches_b[0]["targets"].tolist()

    # 2. Continuous regression mode with explicit target_shape and default target_shape=None
    reg_loader = synthetic_batch_loader(
        num_records=4,
        batch_size=2,
        input_shape=(6,),
        target_shape=(2,),
        seed=7,
    )
    reg_batches = list(reg_loader)
    assert len(reg_batches) == 2
    assert reg_batches[0]["inputs"].shape == (2, 6)
    assert reg_batches[0]["targets"].shape == (2, 2)

    auto_tgt_src = SyntheticBatchDataSource(num_records=2, input_shape=(3,), seed=9)
    assert auto_tgt_src[0]["targets"].shape == (3,)

    # 3. Empty num_records == 0 handling in both classification and regression modes
    empty_cls = synthetic_batch_loader(num_records=0, batch_size=2, input_shape=(4,), num_classes=3)
    assert list(empty_cls) == []
    empty_reg = synthetic_batch_loader(num_records=0, batch_size=2, input_shape=(4,))
    assert list(empty_reg) == []

    # 4. Invalid argument rejection (num_records < 0, batch_size <= 0, num_classes <= 0)
    with pytest.raises(ValueError, match="num_records"):
        _ = synthetic_batch_loader(num_records=-1, batch_size=2, input_shape=(4,))
    with pytest.raises(ValueError, match="batch_size"):
        _ = synthetic_batch_loader(num_records=4, batch_size=0, input_shape=(4,))
    with pytest.raises(ValueError, match="num_classes"):
        _ = synthetic_batch_loader(num_records=4, batch_size=2, input_shape=(4,), num_classes=0)
