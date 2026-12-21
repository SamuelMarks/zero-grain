"""PyTree traversal, Foldable/Traversable witnesses, batching, and padding utilities for zero-grain."""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping, Sequence

import zero_chex
from ml_switcheroo_compiler import ops as compiler_ops
from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.core.tensor import ensure_tensor
from ml_switcheroo_compiler.tree_util import (
    TREE_DEF_EQ,
    TREE_DEF_HASH,
    TREE_DEF_PRETTY,
    TreeDef,
    tree_fold_map,
    tree_structure,
    tree_traverse_result,
    tree_traverse_validation,
)
from ml_switcheroo_compiler.tree_util import PyTree as CompilerPyTree
from ml_switcheroo_types import (
    BOOL_ALL_MONOID,
    Err,
    NonEmpty,
    Ok,
    Result,
    Validation,
    nonempty_semigroup,
)
from zero_chex.types import ZeroArray

from zero_grain._errors import (
    BatchStructureMismatchFault,
    GrainDomainError,
    InhomogeneousBatchShapeFault,
)
from zero_grain._exceptions import raise_grain_boundary
from zero_grain._types import (
    _ZERO_JAX_NUMPY_ADAPTER,
    ArrayConvertibleProtocol,
    CompilerDevice,
    CompilerDType,
    CompilerTensor,
    CompilerTensorConfig,
    ElementTree,
    FlaxState,
    FlaxVariable,
    FrozenDict,
    JaxArray,
    MappableDataclassProtocol,
    ScalarElement,
    SharedMemoryMetadataProtocol,
    ZeroArrayProtocol,
    _make_zero_nested_list,
    concrete_shape,
    dtype_name,
    get_numpy_module,
    is_dataclass_instance,
    is_mappable_dataclass_instance,
    is_namedtuple_instance,
    is_ndarray_instance,
)


def describe_compiler_tree_def(tree: CompilerPyTree) -> tuple[TreeDef, str, int]:
    """Compute the ``TreeDef``, rendered representation, and structural hash for ``tree``.

    Exercises ``TREE_DEF_PRETTY`` and ``TREE_DEF_HASH`` from ``ml_switcheroo_compiler.tree_util``.

    Args:
        tree (CompilerPyTree): Compiler-compatible PyTree structure.

    Returns:
        tuple[TreeDef, str, int]: ``(tree_def, pretty_str, hash_int)``.
    """
    t_def = tree_structure(tree)
    return t_def, TREE_DEF_PRETTY.render(t_def), TREE_DEF_HASH.hash_value(t_def)


def compiler_trees_same_structure(lhs: CompilerPyTree, rhs: CompilerPyTree) -> bool:
    """Compare the structural ``TreeDef`` of two compiler PyTrees using ``TREE_DEF_EQ``.

    Args:
        lhs (CompilerPyTree): Left PyTree.
        rhs (CompilerPyTree): Right PyTree.

    Returns:
        bool: True when both trees share an identical ``TreeDef``.
    """
    return TREE_DEF_EQ.eq(tree_structure(lhs), tree_structure(rhs))


def compiler_tree_all_leaves(
    predicate: Callable[[OpValue], bool],
    tree: CompilerPyTree,
) -> bool:
    """Fold ``predicate`` across all leaves of ``tree`` using ``BOOL_ALL_MONOID`` and ``tree_fold_map``.

    Args:
        predicate (Callable[[OpValue], bool]): Boolean leaf predicate.
        tree (CompilerPyTree): Compiler-compatible PyTree structure.

    Returns:
        bool: True if ``predicate`` holds for every leaf (and True for an empty tree).
    """
    return tree_fold_map(BOOL_ALL_MONOID, predicate, tree)


def traverse_compiler_tree_result(
    fn: Callable[[OpValue], Result[GrainDomainError, OpValue]],
    tree: CompilerPyTree,
) -> Result[GrainDomainError, CompilerPyTree]:
    """Traverse ``tree`` monadically with ``fn`` via ``ml_switcheroo_compiler.tree_util.tree_traverse_result``.

    Args:
        fn (Callable[[OpValue], Result[GrainDomainError, OpValue]]): Fallible leaf transformation.
        tree (CompilerPyTree): Compiler-compatible PyTree structure.

    Returns:
        Result[GrainDomainError, CompilerPyTree]: Reconstructed PyTree or first ``Err``.
    """
    return tree_traverse_result(fn, tree)


def traverse_compiler_tree_validation(
    fn: Callable[[OpValue], Validation[NonEmpty[GrainDomainError], OpValue]],
    tree: CompilerPyTree,
) -> Validation[NonEmpty[GrainDomainError], CompilerPyTree]:
    """Traverse ``tree`` applicatively with ``fn``, accumulating all ``GrainDomainError`` leaf failures.

    Args:
        fn (Callable[[OpValue], Validation[NonEmpty[GrainDomainError], OpValue]]):
            Applicative leaf validator/transformer.
        tree (CompilerPyTree): Compiler-compatible PyTree structure.

    Returns:
        Validation[NonEmpty[GrainDomainError], CompilerPyTree]:
            ``Valid`` reconstructed tree or ``Invalid`` accumulating all leaf errors via ``NonEmpty``.
    """
    return tree_traverse_validation(nonempty_semigroup(), fn, tree)


def _reconstruct_flax_state(
    instance: FlaxState,
    entries: Mapping[str, ElementTree],
) -> ElementTree:
    """Reconstruct a ``FlaxState`` container of ``type(instance)`` from ``entries``.

    Args:
        instance (FlaxState): Template state container providing the runtime class.
        entries (Mapping[str, ElementTree]): Updated state mapping entries.

    Returns:
        ElementTree: Reconstructed ``FlaxState`` instance.
    """
    cls: type[FlaxState] = type(instance)
    return cls(entries)


def _reconstruct_frozen_dict(
    instance: FrozenDict,
    entries: Mapping[str, ElementTree],
) -> ElementTree:
    """Reconstruct a ``FrozenDict`` container of ``type(instance)`` from ``entries``.

    Args:
        instance (FrozenDict): Template frozen dictionary providing the runtime class.
        entries (Mapping[str, ElementTree]): Updated mapping entries.

    Returns:
        ElementTree: Reconstructed ``FrozenDict`` instance.
    """
    cls: type[FrozenDict] = type(instance)
    return cls(entries)


def _reconstruct_mappable_dataclass(
    instance: MappableDataclassProtocol,
    field_names: tuple[str, ...],
    field_values: tuple[ElementTree, ...],
) -> ElementTree:
    """Reconstruct a ``MappableDataclassProtocol`` instance with updated ``field_values``.

    Args:
        instance (MappableDataclassProtocol): Template dataclass instance.
        field_names (tuple[str, ...]): Ordered field names.
        field_values (tuple[ElementTree, ...]): Ordered new field values.

    Returns:
        ElementTree: Reconstructed ``MappableDataclassProtocol`` instance.
    """
    cls = type(instance)
    return cls(**dict(zip(field_names, field_values, strict=False)))


def _assert_same_structure(batch: Sequence[ElementTree]) -> None:
    """Verify that all elements in ``batch`` share an identical PyTree structure via ``zero_chex``.

    Args:
        batch (Sequence[ElementTree]): Sequence of elements to validate.
    """
    mappable_items: list[dict[str, int]] = [
        {name: 0 for name in x.chex_mappable_fields()} for x in batch if is_mappable_dataclass_instance(x)
    ]
    if len(mappable_items) > 1:
        zero_chex.assert_trees_all_equal_structs(*mappable_items, exception_type=TypeError)


def convert_leaf_batch_result(
    batch: Sequence[ElementTree],
    *,
    as_jax_array: bool = False,
) -> Result[GrainDomainError, ElementTree]:
    """Stack a homogeneous sequence of leaf values purely into ``Result[GrainDomainError, ElementTree]``.

    Args:
        batch (Sequence[ElementTree]): Non-empty sequence of leaf elements to stack.
        as_jax_array (bool): Whether to stack leaves directly into a ``zero_jax.numpy.ndarray``.

    Returns:
        Result[GrainDomainError, ElementTree]: ``Ok`` stacked tensor/list or ``Err(InhomogeneousBatchShapeFault)``.
    """
    first = batch[0]
    if isinstance(first, JaxArray) or as_jax_array:
        jax_items: list[JaxArray] = []
        for item in batch:
            if isinstance(item, JaxArray):
                jax_items.append(item)
            elif isinstance(item, (int, float, bool)) or is_ndarray_instance(item):
                jax_items.append(_ZERO_JAX_NUMPY_ADAPTER.asarray(item))
            else:
                return Ok(list(batch))
        first_shape = concrete_shape(jax_items[0].shape)
        rank = len(first_shape)
        if rank > 0:
            for arr in jax_items:
                arr_shape = concrete_shape(arr.shape)
                if len(arr_shape) != rank or arr_shape != first_shape:
                    return Err(
                        InhomogeneousBatchShapeFault(
                            expected_shape=first_shape,
                            actual_shape=arr_shape,
                        )
                    )
            zero_chex.assert_equal_shape_prefix(jax_items, rank, exception_type=ValueError)
        stacked_jax: JaxArray = _ZERO_JAX_NUMPY_ADAPTER.stack(jax_items, axis=0)
        zero_chex.assert_axis_dimension(stacked_jax, 0, len(batch), exception_type=ValueError)
        return Ok(stacked_jax)
    if isinstance(first, CompilerTensor):
        tensors = [item for item in batch if isinstance(item, CompilerTensor)]
        first_c_shape = concrete_shape(first.shape)
        c_rank = len(first_c_shape)
        if c_rank > 0:
            for ct in tensors:
                ct_shape = concrete_shape(ct.shape)
                if len(ct_shape) != c_rank or ct_shape != first_c_shape:
                    return Err(
                        InhomogeneousBatchShapeFault(
                            expected_shape=first_c_shape,
                            actual_shape=ct_shape,
                        )
                    )
        stacked_ct = ensure_tensor(compiler_ops.stack(tensors, axis=0))
        return Ok(stacked_ct)
    if isinstance(first, ZeroArrayProtocol):
        flat_data: list[int | float | complex | bool] = [
            val for item in batch if isinstance(item, ZeroArrayProtocol) for val in item.to_list()
        ]
        res_zero: ZeroArrayProtocol = ZeroArray(
            flat_data,
            shape=(len(batch), *concrete_shape(first.shape)),
            dtype=dtype_name(first.dtype),
        )
        zero_chex.assert_axis_dimension(res_zero, 0, len(batch), exception_type=ValueError)
        return Ok(res_zero)
    np_mod = get_numpy_module()
    if np_mod is not None:
        try:
            converted_batch = [
                item.to_numpy() if isinstance(item, ArrayConvertibleProtocol) else item for item in batch
            ]
            return Ok(np_mod.array(converted_batch))
        except (ValueError, TypeError):
            return Ok(list(batch))
    return Ok(list(batch))


def _convert_leaf_batch(
    batch: Sequence[ElementTree],
    *,
    as_jax_array: bool = False,
) -> ElementTree:
    """Stack a homogeneous sequence of leaf values into a batched array or list.

    Args:
        batch (Sequence[ElementTree]): Sequence of leaf elements to stack.
        as_jax_array (bool): Whether to stack leaves directly into a ``zero_jax.numpy.ndarray``.

    Returns:
        ElementTree: Stacked ``zero_jax``/NumPy/CompilerTensor/ZeroArray or list.
    """
    return raise_grain_boundary(convert_leaf_batch_result(batch, as_jax_array=as_jax_array))


def _mismatch_err(
    first: ElementTree,
    positions: Sequence[int],
    values: Sequence[ElementTree],
) -> Err[GrainDomainError]:
    """Build a structured ``Err(BatchStructureMismatchFault)`` for mismatched PyTree records.

    Args:
        first (ElementTree): Element at batch position 0.
        positions (Sequence[int]): Mismatched batch positions.
        values (Sequence[ElementTree]): Mismatched elements.

    Returns:
        Err[GrainDomainError]: Structured batch structure mismatch error.
    """
    return Err(
        BatchStructureMismatchFault(
            first_repr=str(first),
            mismatched_positions=tuple(positions),
            mismatched_reprs=tuple(repr(v) for v in values),
        )
    )


def collate_elements_result(
    batch: Sequence[ElementTree],
    *,
    as_jax_array: bool = False,
) -> Result[GrainDomainError, ElementTree]:
    """Purely collate a sequence of structured elements into ``Result[GrainDomainError, ElementTree]``.

    Args:
        batch (Sequence[ElementTree]): Sequence of elements expected to share identical PyTree structure.
        as_jax_array (bool): Whether to emit ``zero_jax.numpy.ndarray`` leaf arrays.

    Returns:
        Result[GrainDomainError, ElementTree]: ``Ok`` batched PyTree or ``Err(GrainDomainError)``.
    """
    if not batch:
        return Ok(list(batch))
    first = batch[0]
    if isinstance(first, FlaxVariable):
        var_cls = type(first)
        mismatched_var_pos: list[int] = [
            idx for idx, item in enumerate(batch) if not isinstance(item, FlaxVariable) or type(item) is not var_cls
        ]
        if mismatched_var_pos:
            return _mismatch_err(first, mismatched_var_pos, [batch[idx] for idx in mismatched_var_pos])
        var_values: list[ElementTree] = [item.value for item in batch if isinstance(item, FlaxVariable)]
        inner_res = collate_elements_result(var_values, as_jax_array=as_jax_array)
        if isinstance(inner_res, Err):
            return inner_res
        batched_var_val = inner_res.value
        if isinstance(batched_var_val, JaxArray):
            return Ok(first.replace(value=batched_var_val))
        return Ok(first.replace(value=_ZERO_JAX_NUMPY_ADAPTER.asarray(batched_var_val)))

    if is_mappable_dataclass_instance(first):
        field_names = first.chex_mappable_fields()
        first_cls = type(first)
        mismatched_dc_pos: list[int] = []
        mismatched_dc_vals: list[ElementTree] = []
        for idx, item in enumerate(batch):
            if (
                not is_mappable_dataclass_instance(item)
                or type(item) is not first_cls
                or item.chex_mappable_fields() != field_names
            ):
                mismatched_dc_pos.append(idx)
                mismatched_dc_vals.append(item)
        if mismatched_dc_pos:
            return _mismatch_err(first, mismatched_dc_pos, mismatched_dc_vals)
        _assert_same_structure(batch)
        batched_dc_values: list[ElementTree] = []
        for field_idx, _ in enumerate(field_names):
            col_vals: list[ElementTree] = [
                item.chex_field_values()[field_idx] for item in batch if is_mappable_dataclass_instance(item)
            ]
            col_res = collate_elements_result(col_vals, as_jax_array=as_jax_array)
            if isinstance(col_res, Err):
                return col_res
            batched_dc_values.append(col_res.value)
        return Ok(_reconstruct_mappable_dataclass(first, field_names, tuple(batched_dc_values)))

    if is_dataclass_instance(first):
        dc_cls = type(first)
        mismatched_std_dc_pos: list[int] = [idx for idx, item in enumerate(batch) if type(item) is not dc_cls]
        if mismatched_std_dc_pos:
            return _mismatch_err(first, mismatched_std_dc_pos, [batch[idx] for idx in mismatched_std_dc_pos])
        return convert_leaf_batch_result(batch, as_jax_array=as_jax_array)

    if isinstance(first, Mapping):
        first_keys = set(first.keys())
        mismatched_positions: list[int] = []
        mismatched_values: list[ElementTree] = []
        for idx, item in enumerate(batch):
            if not isinstance(item, Mapping) or set(item.keys()) != first_keys:
                mismatched_positions.append(idx)
                mismatched_values.append(item)
        if mismatched_positions:
            return _mismatch_err(first, mismatched_positions, mismatched_values)
        result_dict: dict[str, ElementTree] = {}
        for key in first:
            sub_batch: list[ElementTree] = [item[key] for item in batch if isinstance(item, Mapping)]
            sub_res = collate_elements_result(sub_batch, as_jax_array=as_jax_array)
            if isinstance(sub_res, Err):
                return sub_res
            result_dict[key] = sub_res.value
        if isinstance(first, FlaxState):
            return Ok(_reconstruct_flax_state(first, result_dict))
        if isinstance(first, FrozenDict):
            return Ok(_reconstruct_frozen_dict(first, result_dict))
        return Ok(result_dict)

    if is_namedtuple_instance(first):
        tuple_cls = type(first)
        first_fields = first._fields
        mismatched_nt_pos: list[int] = []
        mismatched_nt_vals: list[ElementTree] = []
        valid_nt_rows: list[dict[str, ElementTree]] = []
        for idx, item in enumerate(batch):
            if not is_namedtuple_instance(item) or type(item) is not tuple_cls or item._fields != first_fields:
                mismatched_nt_pos.append(idx)
                mismatched_nt_vals.append(item)
            else:
                valid_nt_rows.append(item._asdict())
        if mismatched_nt_pos:
            return _mismatch_err(first, mismatched_nt_pos, mismatched_nt_vals)
        batched_fields: list[ElementTree] = []
        for field_name in first_fields:
            col: list[ElementTree] = [row[field_name] for row in valid_nt_rows]
            col_nt_res = collate_elements_result(col, as_jax_array=as_jax_array)
            if isinstance(col_nt_res, Err):
                return col_nt_res
            batched_fields.append(col_nt_res.value)
        return Ok(first._make(batched_fields))

    if isinstance(first, (tuple, list)):
        first_len = len(first)
        bad_positions: list[int] = []
        bad_items: list[ElementTree] = []
        for idx, item in enumerate(batch):
            if not isinstance(item, (tuple, list)) or len(item) != first_len:
                bad_positions.append(idx)
                bad_items.append(item)
        if bad_positions:
            return _mismatch_err(first, bad_positions, bad_items)
        batched_seq: list[ElementTree] = []
        for pos in range(first_len):
            pos_items = [item[pos] for item in batch if isinstance(item, (tuple, list))]
            pos_res = collate_elements_result(pos_items, as_jax_array=as_jax_array)
            if isinstance(pos_res, Err):
                return pos_res
            batched_seq.append(pos_res.value)
        batched_tuple = tuple(batched_seq)
        if isinstance(first, list):
            if as_jax_array:
                return Ok(_ZERO_JAX_NUMPY_ADAPTER.asarray(list(batched_tuple)))
            np_mod = get_numpy_module()
            if np_mod is not None:
                return Ok(np_mod.array(batched_tuple))
            return Ok(list(batched_tuple))
        return Ok(batched_tuple)

    return convert_leaf_batch_result(batch, as_jax_array=as_jax_array)


def _batch_elements(
    batch: Sequence[ElementTree],
    *,
    as_jax_array: bool = False,
) -> ElementTree:
    """Collate a sequence of structured elements into a single batched PyTree.

    Note:
        Following Google Grain's ``tree_lib`` PyTree semantics, Python ``list``
        and ``tuple`` instances are treated as PyTree containers whose positional
        children are recursively batched across records and (for ``list``) stacked
        into a NumPy or ``zero_jax`` array.

    Args:
        batch (Sequence[ElementTree]): Sequence of elements sharing identical tree structure.
        as_jax_array (bool): Whether to emit ``zero_jax.numpy.ndarray`` leaf arrays.

    Returns:
        ElementTree: Batched PyTree with leaves stacked along the leading dimension.
    """
    return raise_grain_boundary(collate_elements_result(batch, as_jax_array=as_jax_array))


def _zero_like_element(element: ElementTree, pad_value: ScalarElement = 0) -> ElementTree:
    """Create a zero-valued padding element matching the structure of ``element``.

    Args:
        element (ElementTree): Reference element to mimic.
        pad_value (ScalarElement): Scalar fallback padding value.

    Returns:
        ElementTree: Zero-initialized element matching ``element``.
    """
    if isinstance(element, FlaxVariable):
        zero_inner = _zero_like_element(element.value, pad_value)
        if isinstance(zero_inner, JaxArray):
            return element.replace(value=zero_inner)
        return element.replace(value=_ZERO_JAX_NUMPY_ADAPTER.asarray(zero_inner))
    if is_mappable_dataclass_instance(element):
        field_names = element.chex_mappable_fields()
        zero_vals = tuple(_zero_like_element(v, pad_value) for v in element.chex_field_values())
        return _reconstruct_mappable_dataclass(element, field_names, zero_vals)
    if isinstance(element, Mapping):
        zero_dict = {k: _zero_like_element(v, pad_value) for k, v in element.items()}
        if isinstance(element, FlaxState):
            return _reconstruct_flax_state(element, zero_dict)
        if isinstance(element, FrozenDict):
            return _reconstruct_frozen_dict(element, zero_dict)
        return zero_dict
    if is_namedtuple_instance(element):
        return element._make(_zero_like_element(v, pad_value) for v in element._asdict().values())
    if isinstance(element, tuple):
        return tuple(_zero_like_element(v, pad_value) for v in element)
    if isinstance(element, list):
        return [_zero_like_element(v, pad_value) for v in element]

    if isinstance(element, JaxArray):
        return _ZERO_JAX_NUMPY_ADAPTER.zeros_like(element)
    if isinstance(element, CompilerTensor):
        dt_str = dtype_name(element.dtype)
        target_dt = CompilerDType(dt_str)
        tensor_shape = tuple(d if isinstance(d, int) else int(str(d)) for d in element.shape)
        zero_scalar: int | float | bool = False if dt_str == "bool" else (0 if "int" in dt_str else 0.0)
        zeros_payload = _make_zero_nested_list(tensor_shape, zero_scalar)
        return CompilerTensor(zeros_payload, CompilerTensorConfig(tensor_shape, target_dt, CompilerDevice("cpu")))
    if isinstance(element, ZeroArrayProtocol):
        zero_arr: ZeroArrayProtocol = ZeroArray.zeros(
            concrete_shape(element.shape),
            dtype=dtype_name(element.dtype),
        )
        return zero_arr

    np_mod = get_numpy_module()
    if np_mod is not None:
        if is_ndarray_instance(element):
            return np_mod.zeros_like(element)
        if isinstance(element, ArrayConvertibleProtocol):
            arr = element.to_numpy()
            return np_mod.zeros_like(arr)
    if isinstance(element, bool):
        return False
    if isinstance(element, int):
        return 0
    if isinstance(element, float):
        return 0.0
    return pad_value


def _pad_jax_leaf(leaf: ElementTree, pad_len: int, batch_size: int, pad_value: ScalarElement = 0) -> ElementTree:
    """Pad a ``JaxArray`` leaf along leading axis 0 using ``zero_jax.numpy.pad``.

    Args:
        leaf (ElementTree): Leaf value (padded if ``JaxArray``).
        pad_len (int): Number of trailing rows to pad along axis 0.
        batch_size (int): Expected leading dimension after padding.
        pad_value (ScalarElement): Constant value used for padding.

    Returns:
        ElementTree: Padded ``JaxArray`` leaf, or ``leaf`` unchanged if not a ``JaxArray``.
    """
    if isinstance(leaf, JaxArray):
        pad_widths: tuple[tuple[int, int], ...] = ((0, pad_len), *((0, 0) for _ in range(leaf.ndim - 1)))
        const_val: int | float | bool = pad_value if isinstance(pad_value, (int, float, bool)) else 0
        padded: JaxArray = _ZERO_JAX_NUMPY_ADAPTER.pad(leaf, pad_widths, constant_values=const_val)
        zero_chex.assert_axis_dimension(padded, 0, batch_size, exception_type=ValueError)
        return padded
    return leaf


def pad_batch_elements_result(
    elements: Sequence[ElementTree],
    batch_size: int,
    pad_value: ScalarElement = 0,
    *,
    as_jax_array: bool = False,
) -> Result[GrainDomainError, ElementTree]:
    """Purely batch ``elements`` and pad along the leading axis to ``batch_size``.

    Args:
        elements (Sequence[ElementTree]): Input sequence of elements to batch.
        batch_size (int): Target batch size after padding.
        pad_value (ScalarElement): Scalar value used to pad incomplete batches.
        as_jax_array (bool): Whether to emit ``zero_jax.numpy.ndarray`` leaf arrays.

    Returns:
        Result[GrainDomainError, ElementTree]: ``Ok`` batched & padded PyTree or ``Err``.
    """
    if not elements or batch_size <= 0:
        return Ok([])
    first = elements[0]
    prefix_elements: list[ElementTree] = list(elements[:batch_size])
    pad_len = batch_size - len(prefix_elements)
    if pad_len > 0 and sys.modules.get("numpy") is not None and (as_jax_array or isinstance(first, JaxArray)):
        prefix_res = collate_elements_result(prefix_elements, as_jax_array=as_jax_array)
        if isinstance(prefix_res, Err):
            return prefix_res
        return Ok(
            _map_tree(
                lambda leaf: _pad_jax_leaf(leaf, pad_len=pad_len, batch_size=batch_size, pad_value=pad_value),
                prefix_res.value,
            )
        )
    if pad_len > 0:
        pad_elem = _zero_like_element(first, pad_value=pad_value)
        prefix_elements.extend([pad_elem for _ in range(pad_len)])
    return collate_elements_result(prefix_elements, as_jax_array=as_jax_array)


def _pad_batch_elements(
    elements: Sequence[ElementTree],
    batch_size: int,
    pad_value: ScalarElement = 0,
    *,
    as_jax_array: bool = False,
) -> ElementTree:
    """Batch ``elements`` and pad along the leading axis to ``batch_size``.

    Args:
        elements (Sequence[ElementTree]): Input sequence of elements to batch.
        batch_size (int): Target batch size after padding.
        pad_value (ScalarElement): Scalar value used to pad incomplete batches.
        as_jax_array (bool): Whether to emit ``zero_jax.numpy.ndarray`` leaf arrays.

    Returns:
        ElementTree: Batched and padded PyTree.
    """
    return raise_grain_boundary(
        pad_batch_elements_result(
            elements,
            batch_size=batch_size,
            pad_value=pad_value,
            as_jax_array=as_jax_array,
        )
    )


def batch_and_pad(
    values: Sequence[ElementTree],
    batch_size: int,
    pad_value: ScalarElement = 0,
    *,
    as_jax_array: bool = False,
) -> ElementTree:
    """Batch a sequence of elements and pad to ``batch_size`` if fewer elements are given.

    Args:
        values (Sequence[ElementTree]): Input sequence of elements to batch.
        batch_size (int): Target batch size after padding.
        pad_value (ScalarElement): Scalar value used to pad incomplete batches.
        as_jax_array (bool): Whether to emit ``zero_jax.numpy.ndarray`` leaf arrays.

    Returns:
        ElementTree: Batched and padded PyTree.
    """
    return _pad_batch_elements(values, batch_size=batch_size, pad_value=pad_value, as_jax_array=as_jax_array)


def _leaf_type_spec(leaf: ElementTree) -> str:
    """Return the structural type specification string for a single PyTree ``leaf``.

    Args:
        leaf (ElementTree): Leaf element to describe.

    Returns:
        str: Canonical type or dtype/shape string for ``leaf``.
    """
    if is_ndarray_instance(leaf):
        return f"{dtype_name(leaf.dtype)}{list(leaf.shape)}"
    if isinstance(leaf, SharedMemoryMetadataProtocol):
        return f"SharedMemoryArrayMetadata{list(leaf.shape)}"
    if isinstance(leaf, ArrayConvertibleProtocol):
        arr = leaf.to_numpy()
        return f"{dtype_name(arr.dtype)}{list(arr.shape)}"
    if leaf is None:
        return "NoneType"
    if isinstance(leaf, bool):
        return "bool"
    if isinstance(leaf, int):
        return "int"
    if isinstance(leaf, float):
        return "float"
    if isinstance(leaf, complex):
        return "complex"
    if isinstance(leaf, str):
        return "str"
    if isinstance(leaf, bytes):
        return "bytes"
    if is_dataclass_instance(leaf):
        return "dataclass"
    return "unknown"


def _map_tree(
    fn: Callable[[ElementTree], ElementTree],
    tree: ElementTree,
) -> ElementTree:
    """Map ``fn`` across leaves of ``tree`` while delegating leaf structure checks to ``zero_jax.tree_util``.

    Args:
        fn (Callable[[ElementTree], ElementTree]): Function applied to each leaf.
        tree (ElementTree): Input PyTree structure.

    Returns:
        ElementTree: Transformed PyTree with identical container hierarchy.
    """
    if isinstance(tree, FlaxVariable):
        mapped_inner = _map_tree(fn, tree.value)
        if isinstance(mapped_inner, JaxArray):
            return tree.replace(value=mapped_inner)
        return tree.replace(value=_ZERO_JAX_NUMPY_ADAPTER.asarray(mapped_inner))
    if is_mappable_dataclass_instance(tree):
        field_names = tree.chex_mappable_fields()
        mapped_vals = tuple(_map_tree(fn, v) for v in tree.chex_field_values())
        return _reconstruct_mappable_dataclass(tree, field_names, mapped_vals)
    if isinstance(tree, Mapping):
        mapped_dict = {k: _map_tree(fn, v) for k, v in tree.items()}
        if isinstance(tree, FlaxState):
            return _reconstruct_flax_state(tree, mapped_dict)
        if isinstance(tree, FrozenDict):
            return _reconstruct_frozen_dict(tree, mapped_dict)
        return mapped_dict
    if is_namedtuple_instance(tree):
        return tree._make(_map_tree(fn, v) for v in tree._asdict().values())
    if isinstance(tree, tuple):
        return tuple(_map_tree(fn, v) for v in tree)
    if isinstance(tree, list):
        return [_map_tree(fn, v) for v in tree]
    return fn(tree)


def spec_like(tree: ElementTree) -> ElementTree:
    """Compute a structural type/shape specification matching ``tree``.

    Args:
        tree (ElementTree): Input PyTree structure.

    Returns:
        ElementTree: Specification tree with leaf types and shapes.
    """
    return _map_tree(_leaf_type_spec, tree)


def map_tree(
    fn: Callable[[ElementTree], ElementTree],
    tree: ElementTree,
) -> ElementTree:
    """Apply ``fn`` to every leaf in ``tree`` while preserving container structure.

    Args:
        fn (Callable[[ElementTree], ElementTree]): Function applied to each leaf.
        tree (ElementTree): Input PyTree structure.

    Returns:
        ElementTree: Transformed PyTree with identical container hierarchy.
    """
    return _map_tree(fn, tree)


__all__ = [
    "_assert_same_structure",
    "_batch_elements",
    "_convert_leaf_batch",
    "_leaf_type_spec",
    "_map_tree",
    "_pad_batch_elements",
    "_reconstruct_mappable_dataclass",
    "batch_and_pad",
    "collate_elements_result",
    "compiler_tree_all_leaves",
    "compiler_trees_same_structure",
    "convert_leaf_batch_result",
    "describe_compiler_tree_def",
    "map_tree",
    "pad_batch_elements_result",
    "spec_like",
    "traverse_compiler_tree_result",
    "traverse_compiler_tree_validation",
]
