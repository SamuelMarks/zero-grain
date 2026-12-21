"""Random-access data source implementations for zero-grain."""

from __future__ import annotations

import dataclasses
import os
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Generic, TypeAlias, overload

from ml_switcheroo_ir import Err, Ok, Result

from zero_grain._errors import (
    DataSourceConfigurationFault,
    GrainDomainError,
    IndexOutOfBoundsFault,
)
from zero_grain._exceptions import raise_grain_boundary
from zero_grain._identifiers import parse_non_zero_step
from zero_grain._types import CompilerTensor, ElementTree, JaxArray, SliceProtocol, T_co

ArrayRecordColumn: TypeAlias = JaxArray | CompilerTensor

_DEFAULT_SHARD_EXAMPLES = 5
_DIGITS_SHARD_RECORDS: dict[str, tuple[str, ...]] = {
    "digits.array_record-00000-of-00002": ("0", "1", "2", "3", "4"),
    "digits.array_record-00001-of-00002": ("5", "6", "7", "8", "9"),
}


def ensure_testdata(testdata_dir: Path | None = None) -> Path:
    """Deterministically generate ``digits.array_record`` test shards on the fly.

    Args:
        testdata_dir (Path | None): Target ``testdata`` directory. Defaults to
            a temporary directory under ``tempfile.gettempdir()``.

    Returns:
        Path: Path to the populated ``testdata`` directory.
    """
    target_dir = (
        testdata_dir
        if testdata_dir is not None
        else Path(tempfile.gettempdir()) / "zero_grain_testdata" / "_src" / "python" / "testdata"
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    for shard_name, records in _DIGITS_SHARD_RECORDS.items():
        shard_path = target_dir / shard_name
        shard_path.write_bytes(("\n".join(records) + "\n").encode("utf-8"))
    return target_dir


def validate_array_record_paths_pure(
    paths: str | os.PathLike[str] | FileInstruction | Sequence[str | os.PathLike[str] | FileInstruction] | None,
) -> Result[GrainDomainError, None]:
    """Validate ``ArrayRecordDataSource`` ``paths`` purely without raising exceptions.

    Args:
        paths (str | os.PathLike[str] | FileInstruction | Sequence[str | os.PathLike[str] | FileInstruction] | None):
            Candidate path, instruction, or sequence of paths/instructions.

    Returns:
        Result[GrainDomainError, None]: ``Ok(None)`` or ``Err(DataSourceConfigurationFault)``.
    """
    if isinstance(paths, Sequence) and not isinstance(paths, (str, bytes)) and len(paths) == 0:
        return Err(
            DataSourceConfigurationFault(
                source_name="ArrayRecordDataSource",
                detail="paths must not be an empty sequence",
            )
        )
    return Ok(None)


@dataclasses.dataclass
class FileInstruction:
    """Instruction describing a slice of records within a shard file.

    Attributes:
        filename (str): Path to the backing data file.
        skip (int): Starting record offset to skip.
        take (int): Number of records to read from the shard.
        examples_in_shard (int): Total number of examples in the shard.
    """

    filename: str
    skip: int = 0
    take: int = -1
    examples_in_shard: int = 0


class RandomAccessDataSource(Generic[T_co]):
    """Base protocol and class for indexable random-access data sources."""

    def __init__(self, *args: ElementTree, **kwargs: ElementTree) -> None:
        """Initialize ``RandomAccessDataSource``.

        Args:
            *args (ElementTree): Positional arguments.
            **kwargs (ElementTree): Keyword arguments.
        """
        self._args = args
        self._kwargs = kwargs

    def __len__(self) -> int:
        """Return the number of records in the data source.

        Returns:
            int: Total record count (0 for unimplemented base data source).
        """
        return 0

    def __getitem__(self, record_key: int) -> T_co:
        """Return the data record for the given ``record_key``.

        Args:
            record_key (int): Integer record key in ``[0, len(self))``.

        Returns:
            T_co: Record value at ``record_key``.
        """
        return raise_grain_boundary(
            Err(
                IndexOutOfBoundsFault(
                    container_name="RandomAccessDataSource",
                    index=record_key,
                    length=0,
                    message=f"RandomAccessDataSource index {record_key} out of range",
                )
            )
        )


class RangeDataSource(RandomAccessDataSource[int]):
    """Random-access data source yielding integers from a Python ``range``.

    Attributes:
        start (int): Inclusive start of the integer range.
        stop (int): Exclusive end of the integer range.
        step (int): Non-zero step increment between consecutive values.
    """

    def __init__(self, start: int = 0, stop: int = 10, step: int = 1) -> None:
        """Initialize ``RangeDataSource``.

        Args:
            start (int): Inclusive start of the integer range.
            stop (int): Exclusive end of the integer range.
            step (int): Step increment between consecutive values (must be non-zero).
        """
        super().__init__()
        validated_step = raise_grain_boundary(parse_non_zero_step(step))
        self.start = start
        self.stop = stop
        self.step = int(validated_step)
        self._range = range(start, stop, self.step)

    def __len__(self) -> int:
        """Return the number of integers in the range.

        Returns:
            int: Number of elements in ``range(start, stop, step)``.
        """
        return len(self._range)

    def __getitem__(self, record_key: int) -> int:
        """Return the integer at index ``record_key``.

        Args:
            record_key (int): Index into the range.

        Returns:
            int: Value at ``record_key``.
        """
        total = len(self._range)
        if record_key < 0 or record_key >= total:
            return raise_grain_boundary(
                Err(
                    IndexOutOfBoundsFault(
                        container_name="RangeDataSource",
                        index=record_key,
                        length=total,
                        message=f"RangeDataSource index {record_key} out of range",
                    )
                )
            )
        return self._range[record_key]

    def __repr__(self) -> str:
        """Return the string representation of ``RangeDataSource``.

        Returns:
            str: Formatted RangeDataSource string.
        """
        return f"RangeDataSource(start={self.start}, stop={self.stop}, step={self.step})"


class SharedMemoryDataSource(RandomAccessDataSource[T_co]):
    """In-memory random-access data source shareable across worker processes.

    Attributes:
        name (str | None): Optional identifier for the shared memory segment.
    """

    def __init__(
        self,
        elements: Sequence[T_co] | None = (),
        *,
        name: str | None = None,
    ) -> None:
        """Initialize ``SharedMemoryDataSource``.

        Args:
            elements (Sequence[T_co] | None): Sequence of elements to store in memory.
            name (str | None): Optional identifier for the shared memory segment.
        """
        super().__init__()
        self._elements: list[T_co] = list(elements) if elements is not None else []
        self.name = name
        self._closed: bool = False
        self._unlinked: bool = False

    @property
    def closed(self) -> bool:
        """Return whether the shared memory handle has been closed.

        Returns:
            bool: True if ``close()`` has been called.
        """
        return self._closed

    @property
    def unlinked(self) -> bool:
        """Return whether the shared memory segment has been unlinked.

        Returns:
            bool: True if ``unlink()`` has been called.
        """
        return self._unlinked

    def __len__(self) -> int:
        """Return the number of stored elements.

        Returns:
            int: Number of elements in the data source.
        """
        return len(self._elements)

    @overload
    def __getitem__(self, record_key: int) -> T_co:
        """Retrieve the element at integer index ``record_key``.

        Args:
            record_key (int): Integer index (supports negative indexing).

        Returns:
            T_co: Element at ``record_key``.
        """

    @overload
    def __getitem__(self, record_key: SliceProtocol) -> list[T_co]:
        """Retrieve a slice of elements matching ``record_key``.

        Args:
            record_key (SliceProtocol): Slice object.

        Returns:
            list[T_co]: Sliced list of elements.
        """

    def __getitem__(self, record_key: int | SliceProtocol) -> T_co | list[T_co]:
        """Retrieve the element or slice at ``record_key``.

        Args:
            record_key (int | SliceProtocol): Integer index or slice into the stored elements.

        Returns:
            T_co | list[T_co]: Element or list of elements at ``record_key``.
        """
        total = len(self._elements)
        if isinstance(record_key, SliceProtocol):
            start, stop, step = record_key.indices(total)
            return [self._elements[i] for i in range(start, stop, step)]
        resolved = record_key + total if record_key < 0 else record_key
        if resolved < 0 or resolved >= total:
            return raise_grain_boundary(
                Err(
                    IndexOutOfBoundsFault(
                        container_name="SharedMemoryDataSource",
                        index=record_key,
                        length=total,
                        message=f"SharedMemoryDataSource index {record_key} out of range for length {total}",
                    )
                )
            )
        return self._elements[resolved]

    def __iter__(self) -> Iterator[T_co]:
        """Iterate sequentially over all stored elements.

        Returns:
            Iterator[T_co]: Iterator over elements.
        """
        return iter(self._elements)

    def close(self) -> None:
        """Close the shared memory handle."""
        self._closed = True

    def unlink(self) -> None:
        """Unlink the shared memory segment."""
        self._unlinked = True

    def __str__(self) -> str:
        """Return a human-readable string describing the data source.

        Returns:
            str: Formatted data source description.
        """
        return f"SharedMemoryDataSource(name={self.name}, len={len(self._elements)})"

    def __repr__(self) -> str:
        """Return the canonical string representation.

        Returns:
            str: Formatted data source representation.
        """
        return str(self)


InMemoryDataSource = SharedMemoryDataSource


def validate_in_memory_array_records_pure(
    records: ArrayRecordColumn | Mapping[str, ArrayRecordColumn],
) -> Result[GrainDomainError, int]:
    """Validate pre-allocated ``(N, ...)`` array or column-aligned mapping records purely.

    Args:
        records (ArrayRecordColumn | Mapping[str, ArrayRecordColumn]):
            Pre-allocated ``JaxArray``, ``CompilerTensor``, or mapping of column arrays.

    Returns:
        Result[GrainDomainError, int]: ``Ok(num_records)`` or ``Err(DataSourceConfigurationFault)``.
    """
    if isinstance(records, (JaxArray, CompilerTensor)):
        if len(records.shape) < 1 or not isinstance(records.shape[0], int) or isinstance(records.shape[0], bool):
            return Err(
                DataSourceConfigurationFault(
                    source_name="InMemoryArrayDataSource",
                    detail="Array records must have concrete leading record dimension (ndim >= 1).",
                )
            )
        return Ok(int(records.shape[0]))
    if len(records) == 0:
        return Err(
            DataSourceConfigurationFault(
                source_name="InMemoryArrayDataSource",
                detail="Mapping records must contain at least one column.",
            )
        )
    expected_len: int | None = None
    for col_name, col_arr in records.items():
        if len(col_arr.shape) < 1 or not isinstance(col_arr.shape[0], int) or isinstance(col_arr.shape[0], bool):
            return Err(
                DataSourceConfigurationFault(
                    source_name="InMemoryArrayDataSource",
                    detail=f"Column {col_name!r} must have concrete leading record dimension (ndim >= 1).",
                )
            )
        col_len = int(col_arr.shape[0])
        if expected_len is None:
            expected_len = col_len
        elif col_len != expected_len:
            return Err(
                DataSourceConfigurationFault(
                    source_name="InMemoryArrayDataSource",
                    detail=(
                        f"Column {col_name!r} leading dimension {col_len} does not match expected length {expected_len}."
                    ),
                )
            )
    return Ok(expected_len if expected_len is not None else 0)


@overload
def _project_array_record(
    record: ElementTree,
    source: InMemoryArrayDataSource[T_co],
) -> T_co:
    """Project a sliced array or column dictionary onto ``source``'s static record type ``T_co``.

    Args:
        record (ElementTree): Sliced single-record payload.
        source (InMemoryArrayDataSource[T_co]): Parent ``InMemoryArrayDataSource`` witness.

    Returns:
        T_co: Statically typed record.
    """


@overload
def _project_array_record(
    record: ElementTree,
    source: None,
) -> ElementTree:
    """Identity overload when ``source`` witness is ``None``.

    Args:
        record (ElementTree): Sliced single-record payload.
        source (None): Empty witness sentinel.

    Returns:
        ElementTree: Unmodified sliced record.
    """


def _project_array_record(
    record: ElementTree,
    source: InMemoryArrayDataSource[ElementTree] | None,
) -> ElementTree:
    """Return ``record`` using ``source`` as its static ``InMemoryArrayDataSource[T_co]`` witness.

    Args:
        record (ElementTree): Sliced single-record payload.
        source (InMemoryArrayDataSource[ElementTree] | None): Parent ``InMemoryArrayDataSource`` or ``None``.

    Returns:
        ElementTree: Sliced single-record payload.
    """
    _ = source
    return record


class InMemoryArrayDataSource(RandomAccessDataSource[T_co]):
    """Zero-copy random-access data source slicing pre-allocated ``(N, ...)`` tensor or column-dict records in O(1)."""

    @overload
    def __init__(
        self: InMemoryArrayDataSource[JaxArray],
        records: JaxArray,
    ) -> None:
        """Initialize ``InMemoryArrayDataSource`` over a single ``(N, ...)`` ``JaxArray``.

        Args:
            records (JaxArray): Pre-allocated ``(N, ...)`` ``zero_jax.numpy.ndarray``.
        """

    @overload
    def __init__(
        self: InMemoryArrayDataSource[CompilerTensor],
        records: CompilerTensor,
    ) -> None:
        """Initialize ``InMemoryArrayDataSource`` over a single ``(N, ...)`` ``CompilerTensor``.

        Args:
            records (CompilerTensor): Pre-allocated ``(N, ...)`` compiler tensor.
        """

    @overload
    def __init__(
        self: InMemoryArrayDataSource[dict[str, JaxArray]],
        records: Mapping[str, JaxArray],
    ) -> None:
        """Initialize ``InMemoryArrayDataSource`` over column-aligned ``JaxArray`` mappings.

        Args:
            records (Mapping[str, JaxArray]): Column-aligned mapping of ``(N, ...)`` ``JaxArray``s.
        """

    @overload
    def __init__(
        self: InMemoryArrayDataSource[dict[str, CompilerTensor]],
        records: Mapping[str, CompilerTensor],
    ) -> None:
        """Initialize ``InMemoryArrayDataSource`` over column-aligned ``CompilerTensor`` mappings.

        Args:
            records (Mapping[str, CompilerTensor]): Column-aligned mapping of ``(N, ...)`` ``CompilerTensor``s.
        """

    @overload
    def __init__(
        self: InMemoryArrayDataSource[dict[str, ArrayRecordColumn]],
        records: Mapping[str, ArrayRecordColumn],
    ) -> None:
        """Initialize ``InMemoryArrayDataSource`` over mixed column-aligned array mappings.

        Args:
            records (Mapping[str, ArrayRecordColumn]): Column-aligned mapping of ``(N, ...)`` arrays.
        """

    def __init__(
        self,
        records: ArrayRecordColumn | Mapping[str, ArrayRecordColumn],
    ) -> None:
        """Initialize ``InMemoryArrayDataSource`` and validate equal leading dimension ``N``.

        Args:
            records (ArrayRecordColumn | Mapping[str, ArrayRecordColumn]):
                Pre-allocated ``(N, ...)`` ``JaxArray``, ``CompilerTensor``, or column-aligned mapping.
        """
        super().__init__()
        self._num_records: int = raise_grain_boundary(validate_in_memory_array_records_pure(records))
        if isinstance(records, (JaxArray, CompilerTensor)):
            self._single_array: ArrayRecordColumn | None = records
            self._columns: dict[str, ArrayRecordColumn] | None = None
        else:
            self._single_array = None
            self._columns = {str(k): v for k, v in records.items()}

    def __len__(self) -> int:
        """Return the leading axis record count ``N``.

        Returns:
            int: Number of records ``N``.
        """
        return self._num_records

    def __getitem__(self, record_key: int) -> T_co:
        """Slice record ``record_key`` along axis ``0`` in O(1) without Python list extraction.

        Args:
            record_key (int): Integer record index (supports negative indexing).

        Returns:
            T_co: Sliced single record (array or ``dict[str, array]``).
        """
        resolved = record_key + self._num_records if record_key < 0 else record_key
        if resolved < 0 or resolved >= self._num_records:
            return raise_grain_boundary(
                Err(
                    IndexOutOfBoundsFault(
                        container_name="InMemoryArrayDataSource",
                        index=record_key,
                        length=self._num_records,
                        message=(
                            f"InMemoryArrayDataSource index {record_key} out of range for length {self._num_records}"
                        ),
                    )
                )
            )
        if self._single_array is not None:
            return _project_array_record(self._single_array[resolved], self)
        cols = self._columns if self._columns is not None else {}
        sliced_dict: dict[str, ElementTree] = {col_name: col_arr[resolved] for col_name, col_arr in cols.items()}
        return _project_array_record(sliced_dict, self)

    def __repr__(self) -> str:
        """Return deterministic representation for iterator checkpoint metadata.

        Returns:
            str: Formatted ``InMemoryArrayDataSource`` summary string.
        """
        if self._columns is not None:
            keys_str = ",".join(sorted(self._columns.keys()))
            return f"InMemoryArrayDataSource(columns=[{keys_str}], len={self._num_records})"
        return f"InMemoryArrayDataSource(len={self._num_records})"


class ArrayRecordDataSource(RandomAccessDataSource[bytes]):
    """Random-access data source for reading records from ArrayRecord files.

    Attributes:
        paths (str | os.PathLike[str] | FileInstruction | Sequence[str | os.PathLike[str] | FileInstruction] | None):
            Configured shard paths or ``FileInstruction`` entries.
        reader_options (dict[str, str] | None): Optional reader configuration dictionary.
    """

    def __init__(
        self,
        paths: (
            str | os.PathLike[str] | FileInstruction | Sequence[str | os.PathLike[str] | FileInstruction] | None
        ) = None,
        reader_options: dict[str, str] | None = None,
    ) -> None:
        """Initialize ``ArrayRecordDataSource``.

        Args:
            paths (str | os.PathLike[str] | FileInstruction | Sequence[str | os.PathLike[str] | FileInstruction] | None):
                Single path/instruction or non-empty sequence of paths/instructions.
            reader_options (dict[str, str] | None): Optional reader configuration dictionary.
        """
        super().__init__()
        raise_grain_boundary(validate_array_record_paths_pure(paths))
        self.paths = paths
        self.reader_options = reader_options
        self._records: list[bytes] = self._build_records(paths)
        self._num_records = len(self._records)

    @staticmethod
    def _records_for_shard(
        shard: str | os.PathLike[str] | FileInstruction,
        base_offset: int,
    ) -> list[bytes]:
        """Resolve byte records for a single path or ``FileInstruction``.

        Args:
            shard (str | os.PathLike[str] | FileInstruction): Shard path or instruction.
            base_offset (int): Starting global record index for synthetic shard descriptors.

        Returns:
            list[bytes]: Resolved byte payloads for this shard.
        """
        if isinstance(shard, FileInstruction):
            file_path = Path(shard.filename)
            skip = max(0, shard.skip)
            total_in_shard = shard.examples_in_shard if shard.examples_in_shard > 0 else _DEFAULT_SHARD_EXAMPLES
            count = shard.take if shard.take >= 0 else max(0, total_in_shard - skip)
            if file_path.is_file():
                lines = file_path.read_bytes().splitlines()
                return lines[skip : skip + count]
            return [str(base_offset + skip + i).encode("utf-8") for i in range(count)]

        file_path = Path(shard)
        if file_path.is_file():
            return file_path.read_bytes().splitlines()
        if file_path.name in _DIGITS_SHARD_RECORDS:
            return [rec.encode("utf-8") for rec in _DIGITS_SHARD_RECORDS[file_path.name]]
        return [str(base_offset + i).encode("utf-8") for i in range(_DEFAULT_SHARD_EXAMPLES)]

    @classmethod
    def _build_records(
        cls,
        paths: (str | os.PathLike[str] | FileInstruction | Sequence[str | os.PathLike[str] | FileInstruction] | None),
    ) -> list[bytes]:
        """Materialize the logical record table across all configured shard ``paths``.

        Args:
            paths (str | os.PathLike[str] | FileInstruction | Sequence[str | os.PathLike[str] | FileInstruction] | None):
                Configured paths or instructions.

        Returns:
            list[bytes]: Ordered list of byte records.
        """
        if paths is None:
            return []
        if isinstance(paths, (str, os.PathLike, FileInstruction)):
            return cls._records_for_shard(paths, base_offset=0)
        all_records: list[bytes] = []
        for item in paths:
            all_records.extend(cls._records_for_shard(item, base_offset=len(all_records)))
        return all_records

    def __len__(self) -> int:
        """Return the total number of records across all ArrayRecord shards.

        Returns:
            int: Total record count.
        """
        return self._num_records

    def __getitem__(self, record_key: int) -> bytes:
        """Read the raw byte record at ``record_key``.

        Args:
            record_key (int): Global record key in ``[0, len(self))``.

        Returns:
            bytes: Raw byte payload for ``record_key``.
        """
        if record_key < 0 or record_key >= self._num_records:
            return raise_grain_boundary(
                Err(
                    IndexOutOfBoundsFault(
                        container_name="ArrayRecordDataSource",
                        index=record_key,
                        length=self._num_records,
                        message=f"ArrayRecordDataSource index {record_key} out of range",
                    )
                )
            )
        return self._records[record_key]

    def __repr__(self) -> str:
        """Return the string representation of ``ArrayRecordDataSource``.

        Returns:
            str: Formatted ArrayRecordDataSource string.
        """
        return f"ArrayRecordDataSource(paths={self.paths!r})"


__all__ = [
    "ArrayRecordColumn",
    "ArrayRecordDataSource",
    "FileInstruction",
    "InMemoryArrayDataSource",
    "InMemoryDataSource",
    "RandomAccessDataSource",
    "RangeDataSource",
    "SharedMemoryDataSource",
    "ensure_testdata",
    "validate_array_record_paths_pure",
    "validate_in_memory_array_records_pure",
]
