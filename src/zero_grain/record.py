"""Record and RecordMetadata data structures and PyTreeNodeTypeclass witnesses for zero-grain."""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Sequence
from typing import Generic

import zero_jax
from ml_switcheroo_compiler.core.shape import IRAttrValue, OpValue
from ml_switcheroo_compiler.tree_util import (
    AuxData,
    PyTreeNodeTypeclass,
    register_pytree_node,
)
from ml_switcheroo_ir import is_non_bool_int
from zero_chex._src.tree_util import register_custom_pytree_node

from zero_grain._types import ElementTree, JaxArray, RNGGeneratorProtocol, T

_MEM_ADDR_RE = re.compile(r" at 0x[0-9a-fA-F]+")


@dataclasses.dataclass
class RecordMetadata:
    """Metadata attached to a single dataset ``Record``.

    Attributes:
        index (int | None): Global dataset step index.
        record_key (int | None): Backing data source index key.
        rng (RNGGeneratorProtocol | None): Per-record deterministic random number generator.
    """

    index: int | None = None
    record_key: int | None = None
    rng: RNGGeneratorProtocol | None = None

    def model_dump(self) -> dict[str, IRAttrValue]:
        """Serialize scalar metadata fields into a structured ``IRAttrValue`` mapping.

        Satisfies ``CompilerConfigProtocol`` so ``RecordMetadata`` participates directly
        in ``ml_switcheroo_compiler.tree_util.PyTreeNodeTypeclass`` traversals.

        Returns:
            dict[str, IRAttrValue]: Mapping of ``index`` and ``record_key``.
        """
        return {"index": self.index, "record_key": self.record_key}

    def tree_flatten(self) -> tuple[tuple[int | None, int | None], None]:
        """Flatten ``RecordMetadata`` for ``zero_jax.tree_util``.

        Returns:
            tuple[tuple[int | None, int | None], None]: ``((index, record_key), None)``.
        """
        return (self.index, self.record_key), None

    @classmethod
    def tree_unflatten(
        cls,
        aux_data: None,
        children: Sequence[int | None],
    ) -> RecordMetadata:
        """Reconstruct ``RecordMetadata`` for ``zero_jax.tree_util``.

        Args:
            aux_data (None): Unused auxiliary metadata.
            children (Sequence[int | None]): Flattened ``(index, record_key)`` children.

        Returns:
            RecordMetadata: Reconstructed metadata instance.
        """
        del aux_data
        raw_idx = children[0] if len(children) >= 1 else None
        raw_key = children[1] if len(children) >= 2 else None
        return cls(
            index=int(raw_idx) if is_non_bool_int(raw_idx) else None,
            record_key=int(raw_key) if is_non_bool_int(raw_key) else None,
        )

    def remove_record_key(self) -> RecordMetadata:
        """Return a new ``RecordMetadata`` instance with ``record_key`` set to ``None``.

        Returns:
            RecordMetadata: Copy of this metadata without ``record_key``.
        """
        return RecordMetadata(index=self.index, record_key=None, rng=self.rng)

    def __str__(self) -> str:
        """Return the string representation with memory addresses stripped from ``rng``.

        Returns:
            str: Formatted metadata string.
        """
        rng_str = "None" if self.rng is None else _MEM_ADDR_RE.sub("", repr(self.rng))
        return f"RecordMetadata(index={self.index}, record_key={self.record_key}, rng={rng_str})"

    def __repr__(self) -> str:
        """Return the canonical string representation of this metadata.

        Returns:
            str: Formatted metadata string.
        """
        return str(self)


@dataclasses.dataclass
class Record(Generic[T]):
    """Container pairing ``RecordMetadata`` with a data element ``data``.

    Attributes:
        metadata (RecordMetadata | None): Associated record metadata.
        data (T): Record payload element.
    """

    metadata: RecordMetadata | None
    data: T

    def model_dump(self) -> dict[str, IRAttrValue]:
        """Serialize associated record metadata into an ``IRAttrValue`` mapping.

        Satisfies ``CompilerConfigProtocol`` so ``Record`` participates directly
        in ``ml_switcheroo_compiler.tree_util.PyTreeNodeTypeclass`` traversals.

        Returns:
            dict[str, IRAttrValue]: Metadata index and record key mapping.
        """
        if self.metadata is None:
            return {"index": None, "record_key": None}
        return self.metadata.model_dump()

    def tree_flatten(self) -> tuple[tuple[T], RecordMetadata | None]:
        """Flatten ``Record`` for ``zero_jax.tree_util``.

        Returns:
            tuple[tuple[T], RecordMetadata | None]: Child tuple ``(data,)`` and ``metadata`` aux data.
        """
        return (self.data,), self.metadata

    @classmethod
    def tree_unflatten(
        cls,
        aux_data: RecordMetadata | None,
        children: Sequence[T],
    ) -> Record[T | None]:
        """Reconstruct ``Record`` for ``zero_jax.tree_util``.

        Args:
            aux_data (RecordMetadata | None): Preserved ``RecordMetadata``.
            children (Sequence[T]): Single-element ``data`` sequence.

        Returns:
            Record[T | None]: Reconstructed ``Record`` instance.
        """
        payload: T | None = children[0] if children else None
        return Record(metadata=aux_data, data=payload)


def _compiler_flatten_record_metadata(meta: RecordMetadata) -> tuple[Sequence[OpValue], AuxData]:
    """Flatten ``RecordMetadata`` for ``ml_switcheroo_compiler.tree_util.PyTreeNodeTypeclass``.

    Args:
        meta (RecordMetadata): Metadata instance to flatten.

    Returns:
        tuple[Sequence[OpValue], AuxData]: Child tuple ``(index, record_key)`` and field names aux tuple.
    """
    return (meta.index, meta.record_key), ("index", "record_key")


def _compiler_unflatten_record_metadata(aux: AuxData, children: Sequence[OpValue]) -> RecordMetadata:
    """Reconstruct ``RecordMetadata`` from ``aux`` and flattened ``children``.

    Args:
        aux (AuxData): Auxiliary field-name tuple.
        children (Sequence[OpValue]): Flattened child values ``(index, record_key)``.

    Returns:
        RecordMetadata: Reconstructed ``RecordMetadata`` instance.
    """
    del aux
    raw_idx = children[0] if len(children) >= 1 else None
    raw_key = children[1] if len(children) >= 2 else None
    return RecordMetadata(
        index=int(raw_idx) if is_non_bool_int(raw_idx) else None,
        record_key=int(raw_key) if is_non_bool_int(raw_key) else None,
    )


def _encode_meta_aux(meta: RecordMetadata | None) -> AuxData:
    """Encode optional ``RecordMetadata`` indices into hashable ``AuxData``.

    Args:
        meta (RecordMetadata | None): Record metadata to encode.

    Returns:
        AuxData: Encoded tuple ``(has_meta, has_idx, idx_val, has_key, key_val)`` or ``None``.
    """
    if meta is None:
        return None
    has_idx = 1 if meta.index is not None else 0
    idx_val = meta.index if meta.index is not None else 0
    has_key = 1 if meta.record_key is not None else 0
    key_val = meta.record_key if meta.record_key is not None else 0
    return ("record_meta", has_idx, idx_val, has_key, key_val)


def _decode_meta_aux(aux: AuxData) -> RecordMetadata | None:
    """Decode ``RecordMetadata`` from ``AuxData`` produced by ``_encode_meta_aux``.

    Args:
        aux (AuxData): Encoded auxiliary tuple or ``None``.

    Returns:
        RecordMetadata | None: Decoded ``RecordMetadata`` or ``None``.
    """
    if isinstance(aux, tuple) and len(aux) == 5 and aux[0] == "record_meta":
        has_idx = aux[1]
        idx_val = aux[2]
        has_key = aux[3]
        key_val = aux[4]
        return RecordMetadata(
            index=int(idx_val) if has_idx == 1 and is_non_bool_int(idx_val) else None,
            record_key=int(key_val) if has_key == 1 and is_non_bool_int(key_val) else None,
        )
    return None


def _to_op_value_child(val: ElementTree) -> OpValue:
    """Project an ``ElementTree`` payload into a ``ml_switcheroo_compiler`` ``OpValue`` child.

    Args:
        val (ElementTree): Candidate ``Record.data`` payload.

    Returns:
        OpValue: Compiler-compatible ``OpValue`` leaf or container.
    """
    if isinstance(val, (int, float, bool, str, bytes, complex, type(None))):
        return val
    if isinstance(val, JaxArray):
        from ml_switcheroo_ir import Ok

        from zero_grain._types import JAX_COMPILER_TENSOR_ISO

        iso_res = JAX_COMPILER_TENSOR_ISO.to_target(val)
        return iso_res.value if isinstance(iso_res, Ok) else None
    return None


def _from_op_value_child(val: OpValue) -> ElementTree:
    """Project a reconstructed ``OpValue`` child back into an ``ElementTree`` payload.

    Args:
        val (OpValue): Reconstructed child value from ``tree_util``.

    Returns:
        ElementTree: ``ElementTree`` leaf or tensor.
    """
    from zero_grain._types import CompilerTensor

    if isinstance(val, (int, float, bool, str, bytes, complex, type(None), CompilerTensor)):
        return val
    return None


def _compiler_flatten_record(rec: Record[ElementTree]) -> tuple[Sequence[OpValue], AuxData]:
    """Flatten ``Record`` for ``ml_switcheroo_compiler.tree_util.PyTreeNodeTypeclass``.

    Args:
        rec (Record[ElementTree]): ``Record`` instance to flatten.

    Returns:
        tuple[Sequence[OpValue], AuxData]: Single-element child sequence and encoded metadata ``AuxData``.
    """
    return (_to_op_value_child(rec.data),), _encode_meta_aux(rec.metadata)


def _compiler_unflatten_record(aux: AuxData, children: Sequence[OpValue]) -> Record[ElementTree]:
    """Reconstruct ``Record`` from encoded metadata ``aux`` and child sequence ``children``.

    Args:
        aux (AuxData): Encoded ``RecordMetadata`` auxiliary tuple or ``None``.
        children (Sequence[OpValue]): Single-element payload sequence.

    Returns:
        Record[ElementTree]: Reconstructed ``Record`` instance.
    """
    payload: ElementTree = _from_op_value_child(children[0]) if children else None
    return Record(metadata=_decode_meta_aux(aux), data=payload)


def _chex_flatten_record_metadata(
    meta: RecordMetadata | None,
) -> tuple[tuple[int | None, ...], tuple[str, ...]]:
    """Flatten ``RecordMetadata`` for ``zero_chex.register_custom_pytree_node``.

    Args:
        meta (RecordMetadata | None): ``RecordMetadata`` instance to flatten.

    Returns:
        tuple[tuple[int | None, ...], tuple[str, ...]]: Field values and field names.
    """
    if isinstance(meta, RecordMetadata):
        return (meta.index, meta.record_key), ("index", "record_key")
    return (), ()


def _chex_unflatten_record_metadata(
    field_names: Sequence[str],
    field_values: Sequence[int | None],
) -> RecordMetadata:
    """Reconstruct ``RecordMetadata`` for ``zero_chex.register_custom_pytree_node``.

    Args:
        field_names (Sequence[str]): Ordered field names.
        field_values (Sequence[int | None]): Ordered child values.

    Returns:
        RecordMetadata: Reconstructed ``RecordMetadata`` instance.
    """
    mapped = dict(zip(field_names, field_values, strict=False))
    raw_idx = mapped.get("index")
    raw_key = mapped.get("record_key")
    return RecordMetadata(
        index=int(raw_idx) if isinstance(raw_idx, int) else None,
        record_key=int(raw_key) if isinstance(raw_key, int) else None,
    )


def _chex_flatten_record(
    rec: Record[T] | None,
) -> tuple[tuple[JaxArray | int | float | bool | str | None, ...], tuple[str, ...]]:
    """Flatten ``Record`` for ``zero_chex.register_custom_pytree_node``.

    Args:
        rec (Record[T] | None): ``Record`` instance to flatten.

    Returns:
        tuple[tuple[JaxArray | int | float | bool | str | None, ...], tuple[str, ...]]:
            Tuple containing ``(rec.data,)`` and ``("data",)``.
    """
    if isinstance(rec, Record) and isinstance(rec.data, (JaxArray, int, float, bool, str, type(None))):
        return (rec.data,), ("data",)
    return (), ()


def _chex_unflatten_record(
    field_names: Sequence[str],
    field_values: Sequence[JaxArray | int | float | bool | str | None],
) -> Record[JaxArray | int | float | bool | str | None]:
    """Reconstruct ``Record`` for ``zero_chex.register_custom_pytree_node``.

    Args:
        field_names (Sequence[str]): Ordered field names.
        field_values (Sequence[JaxArray | int | float | bool | str | None]): Reconstructed data payload.

    Returns:
        Record[JaxArray | int | float | bool | str | None]: Reconstructed ``Record`` instance.
    """
    del field_names
    first_val: JaxArray | int | float | bool | str | None = field_values[0] if field_values else None
    return Record(metadata=None, data=first_val)


RECORD_METADATA_PYTREE_TYPECLASS: PyTreeNodeTypeclass[RecordMetadata] = register_pytree_node(
    RecordMetadata,
    _compiler_flatten_record_metadata,
    _compiler_unflatten_record_metadata,
)

RECORD_PYTREE_TYPECLASS: PyTreeNodeTypeclass[Record[ElementTree]] = register_pytree_node(
    Record,
    _compiler_flatten_record,
    _compiler_unflatten_record,
)


def register_record_pytrees() -> tuple[PyTreeNodeTypeclass[RecordMetadata], PyTreeNodeTypeclass[Record[ElementTree]]]:
    """Register ``RecordMetadata`` and ``Record`` across ``ml_switcheroo_compiler``, ``zero_chex``, and ``zero_jax``.

    Returns:
        tuple[PyTreeNodeTypeclass[RecordMetadata], PyTreeNodeTypeclass[Record[ElementTree]]]:
            Registered ``PyTreeNodeTypeclass`` witnesses for ``RecordMetadata`` and ``Record``.
    """
    meta_witness = register_pytree_node(
        RecordMetadata,
        _compiler_flatten_record_metadata,
        _compiler_unflatten_record_metadata,
    )
    rec_witness: PyTreeNodeTypeclass[Record[ElementTree]] = register_pytree_node(
        Record,
        _compiler_flatten_record,
        _compiler_unflatten_record,
    )
    register_custom_pytree_node(
        RecordMetadata,
        lambda node: _chex_flatten_record_metadata(node if isinstance(node, RecordMetadata) else None),
        lambda names, vals: _chex_unflatten_record_metadata(
            names,
            [int(v) if isinstance(v, int) else None for v in vals],
        ),
    )
    register_custom_pytree_node(
        Record,
        lambda node: _chex_flatten_record(node if isinstance(node, Record) else None),
        lambda names, vals: _chex_unflatten_record(
            names,
            [v if isinstance(v, (int, float, bool, str, JaxArray)) else None for v in vals],
        ),
    )
    zero_jax.tree_util.register_pytree_node_class(RecordMetadata)
    zero_jax.tree_util.register_pytree_node_class(Record)
    return meta_witness, rec_witness


register_record_pytrees()


__all__ = [
    "RECORD_METADATA_PYTREE_TYPECLASS",
    "RECORD_PYTREE_TYPECLASS",
    "Record",
    "RecordMetadata",
    "_chex_flatten_record",
    "_chex_flatten_record_metadata",
    "_chex_unflatten_record",
    "_chex_unflatten_record_metadata",
    "register_record_pytrees",
]
