"""Deterministic random number generation, Simon Feistel cipher, and RNGDisciplineWitness for zero-grain."""

from __future__ import annotations

import dataclasses
import functools
import math
import random
from collections.abc import Sequence

import zero_jax
from ml_switcheroo_compiler.contracts import RNGDisciplineWitness
from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    InvariantViolationFault,
)
from ml_switcheroo_compiler.ops.random_stateless import stateless_fold_in
from ml_switcheroo_ir import (
    Eq,
    Err,
    NonNegativeInt,
    Ok,
    Result,
    is_non_bool_int,
)
from zero_jax._types import ToListProtocol as ZeroJaxToListProtocol

from zero_grain._errors import GrainDomainError, RefinedScalarFault
from zero_grain._exceptions import raise_compiler_boundary, raise_grain_boundary
from zero_grain._identifiers import (
    FeistelRounds,
    SeedU32,
    as_non_negative_int,
    parse_feistel_rounds,
    parse_non_negative_field,
)
from zero_grain._types import (
    _ZERO_JAX_NUMPY_ADAPTER,
    JAX_COMPILER_TENSOR_ISO,
    ArrayProtocol,
    CompilerDevice,
    CompilerDType,
    CompilerTensor,
    CompilerTensorConfig,
    FlaxRngs,
    FlaxRngStream,
    JaxArray,
    JaxArrayLikeSpec,
    NestedNumericList,
    RNGGeneratorProtocol,
    ScalarElement,
    SeedSpec,
    array_to_list,
    get_numpy_module,
)

_MIN_BLOCK_SIZE = 16


def _as_jax_key(raw_key: JaxArrayLikeSpec) -> JaxArray:
    """Coerce a ``zero_jax.random`` key output into a ``JaxArray``.

    Args:
        raw_key (JaxArrayLikeSpec): Output of ``PRNGKey``.

    Returns:
        JaxArray: ``zero_jax.numpy.ndarray`` PRNG key.
    """
    if isinstance(raw_key, CompilerTensor):
        return JaxArray(raw_key)
    if isinstance(raw_key, ZeroJaxToListProtocol):
        raw_list = raw_key.tolist()
        if isinstance(raw_list, Sequence) and not isinstance(raw_list, (str, bytes)):
            ints = [int(v) if isinstance(v, (int, float)) else 0 for v in raw_list]
            return _ZERO_JAX_NUMPY_ADAPTER.array(ints, dtype="uint32")
    return _ZERO_JAX_NUMPY_ADAPTER.array([0, 0], dtype="uint32")


def _key_to_compiler_tensor(key: JaxArray) -> CompilerTensor:
    """Project a ``JaxArray`` PRNG key into a ``CompilerTensor`` via ``JAX_COMPILER_TENSOR_ISO``.

    Args:
        key (JaxArray): Input 2-element ``uint32`` PRNG key.

    Returns:
        CompilerTensor: Backing compiler tensor.
    """
    return raise_compiler_boundary(JAX_COMPILER_TENSOR_ISO.to_target(key))


def _split_jax_key(key: JaxArray, num: int = 2) -> list[JaxArray]:
    """Split a ``JaxArray`` PRNG key into ``num`` independent Philox subkeys.

    Args:
        key (JaxArray): Input 2-element ``uint32`` PRNG key.
        num (int): Number of subkeys to produce.

    Returns:
        list[JaxArray]: List of ``num`` ``JaxArray`` subkeys.
    """
    key_t = _key_to_compiler_tensor(key)
    subkeys: list[JaxArray] = []
    for idx in range(num):
        folded = stateless_fold_in(key_t, idx + 1)
        subkeys.append(JaxArray(folded) if isinstance(folded, CompilerTensor) else key)
    return subkeys


def _split_key_via_jax(key: JaxArray, num: int = 2) -> list[JaxArray]:
    """Split ``key`` into ``num`` subkeys via ``zero_jax.random.split``.

    Args:
        key (JaxArray): Input 2-element PRNG key array.
        num (int): Number of subkeys to derive.

    Returns:
        list[JaxArray]: List of ``num`` 2-element ``JaxArray`` subkeys.
    """
    split_raw = zero_jax.random.split(_key_to_compiler_tensor(key), num)
    rows = split_raw.tolist() if isinstance(split_raw, ZeroJaxToListProtocol) else None
    return (
        [
            _ZERO_JAX_NUMPY_ADAPTER.array(
                [int(v) if isinstance(v, (int, float)) else 0 for v in row],
                dtype="uint32",
            )
            for row in rows
            if isinstance(row, Sequence) and not isinstance(row, (str, bytes))
        ]
        if isinstance(rows, Sequence) and not isinstance(rows, (str, bytes)) and len(rows) == num
        else _split_jax_key(key, num)
    )


class _GrainRngStream:
    """Lightweight stateful PRNG stream backed by ``zero_jax.random.split``."""

    def __init__(self, key: JaxArray) -> None:
        """Initialize the PRNG stream from an initial ``JaxArray`` key.

        Args:
            key (JaxArray): Initial 2-element PRNG key array.
        """
        self._key: JaxArray = key

    @property
    def key(self) -> JaxArray:
        """Return the current ``JaxArray`` PRNG key of the stream.

        Returns:
            JaxArray: Current 2-element PRNG key array.
        """
        return self._key

    def __call__(self) -> JaxArray:
        """Split internal stream state via ``zero_jax.random.split`` and return a subkey.

        Returns:
            JaxArray: Newly derived 2-element PRNG subkey.
        """
        pair = _split_key_via_jax(self._key, 2)
        self._key = pair[0]
        return pair[1]


class _GrainRngs:
    """Lightweight 3-stream ``(default, params, dropout)`` PRNG container satisfying ``FlaxRngs``."""

    def __init__(
        self,
        default: JaxArray,
        *,
        params: JaxArray,
        dropout: JaxArray,
    ) -> None:
        """Initialize ``default``, ``params``, and ``dropout`` PRNG streams.

        Args:
            default (JaxArray): Initial PRNG key for the ``default`` stream.
            params (JaxArray): Initial PRNG key for the ``params`` stream.
            dropout (JaxArray): Initial PRNG key for the ``dropout`` stream.
        """
        self._default = _GrainRngStream(default)
        self._params = _GrainRngStream(params)
        self._dropout = _GrainRngStream(dropout)

    @property
    def default(self) -> FlaxRngStream:
        """Return the ``default`` PRNG stream.

        Returns:
            FlaxRngStream: Default PRNG stream.
        """
        return self._default

    @property
    def params(self) -> FlaxRngStream:
        """Return the ``params`` PRNG stream.

        Returns:
            FlaxRngStream: Parameter initialization PRNG stream.
        """
        return self._params

    @property
    def dropout(self) -> FlaxRngStream:
        """Return the ``dropout`` PRNG stream.

        Returns:
            FlaxRngStream: Dropout PRNG stream.
        """
        return self._dropout

    def __call__(self) -> JaxArray:
        """Draw a fresh PRNG subkey from the ``default`` stream.

        Returns:
            JaxArray: Newly derived 2-element PRNG subkey.
        """
        return self._default()


@functools.lru_cache(maxsize=256)
def _seed_seq_generate(seed: int, rounds: int) -> tuple[int, ...]:
    """Generate ``rounds`` 32-bit unsigned round keys matching C++ ``std::seed_seq{seed}.generate``.

    Args:
        seed (int): 32-bit unsigned integer seed.
        rounds (int): Number of 32-bit keys to generate (must be positive).

    Returns:
        tuple[int, ...]: Generated 32-bit round keys.
    """
    mask = 0xFFFFFFFF
    v: list[int] = [0x8B8B8B8B] * rounds
    s = 1
    p = (rounds - 1) // 2
    q = p + 1
    m = max(s + 1, rounds)
    for k in range(m):
        x1 = v[k % rounds] ^ v[(k + p) % rounds] ^ v[(k - 1) % rounds]
        t1 = (x1 ^ (x1 >> 27)) & mask
        r1 = (1664525 * t1) & mask
        v[(k + p) % rounds] = (v[(k + p) % rounds] + r1) & mask
        if k == 0:
            r1 = (r1 + s) & mask
        elif k <= s:
            r1 = (r1 + (k % rounds) + (seed & mask)) & mask
        else:
            r1 = (r1 + (k % rounds)) & mask
        v[(k + q) % rounds] = (v[(k + q) % rounds] + r1) & mask
        v[k % rounds] = r1
    for k in range(m, m + rounds):
        x2 = (v[k % rounds] + v[(k + p) % rounds] + v[(k - 1) % rounds]) & mask
        t2 = (x2 ^ (x2 >> 27)) & mask
        r2 = (1566083941 * t2) & mask
        v[(k + p) % rounds] = (v[(k + p) % rounds] ^ r2) & mask
        r2 = (r2 - (k % rounds)) & mask
        v[(k + q) % rounds] = (v[(k + q) % rounds] ^ r2) & mask
        v[k % rounds] = r2
    return tuple(v)


def _simon_encrypt(value: int, round_keys: Sequence[int], word_size: int) -> int:
    """Encrypt ``value`` with a ``2 * word_size``-bit Simon block cipher.

    Args:
        value (int): Block value to encrypt.
        round_keys (Sequence[int]): Sequence of 32-bit round keys (even length).
        word_size (int): Half-block word size in bits (``>= 8``).

    Returns:
        int: Encrypted block value.
    """
    mask = (1 << word_size) - 1
    left = (value >> word_size) & mask
    right = value & mask
    s1 = 1 % word_size
    s2 = 2 % word_size
    s8 = 8 % word_size
    r1 = word_size - s1
    r2 = word_size - s2
    r8 = word_size - s8
    for i in range(0, len(round_keys), 2):
        f_right = (
            (((right << s1) | (right >> r1)) & ((right << s8) | (right >> r8))) ^ ((right << s2) | (right >> r2))
        ) & mask
        left = (left ^ f_right ^ (round_keys[i] & mask)) & mask
        f_left = (
            (((left << s1) | (left >> r1)) & ((left << s8) | (left >> r8))) ^ ((left << s2) | (left >> r2))
        ) & mask
        right = (right ^ f_left ^ (round_keys[i + 1] & mask)) & mask
    return (left << word_size) | right


@functools.lru_cache(maxsize=4096)
def _simon_cycle_walk(index: int, max_index: int, seed_u32: int, rounds: int) -> int:
    """Execute cycle-walking Simon Feistel encryption over validated bounds.

    Args:
        index (int): Non-negative index in ``[0, max_index]``.
        max_index (int): Non-negative inclusive upper bound.
        seed_u32 (int): Unsigned 32-bit integer seed.
        rounds (int): Even Feistel round count in ``[4, 1024]``.

    Returns:
        int: Bijectively permuted index in ``[0, max_index]``.
    """
    if max_index == 0:
        return 0
    block_size = int(math.ceil(math.log2(max_index))) if max_index > 1 else 0
    block_size = max(block_size + (block_size % 2), _MIN_BLOCK_SIZE)
    word_size = block_size // 2
    round_keys = _seed_seq_generate(seed_u32, rounds)
    new_index = index
    while True:
        new_index = _simon_encrypt(new_index, round_keys, word_size)
        if new_index <= max_index:
            return new_index


def index_shuffle_result(
    index: NonNegativeInt,
    max_index: NonNegativeInt,
    seed: SeedU32,
    rounds: FeistelRounds,
) -> Result[GrainDomainError, NonNegativeInt]:
    """Pure total Simon Feistel bijection over refined ``NewType`` parameters.

    Args:
        index (NonNegativeInt): Refined non-negative input index.
        max_index (NonNegativeInt): Refined non-negative inclusive upper bound.
        seed (SeedU32): Refined 32-bit unsigned seed.
        rounds (FeistelRounds): Refined even Feistel round count in ``[4, 1024]``.

    Returns:
        Result[GrainDomainError, NonNegativeInt]: ``Ok(permuted_index)`` or ``Err(RefinedScalarFault)``.
    """
    idx_int = int(index)
    max_int = int(max_index)
    if idx_int > max_int:
        return Err(
            RefinedScalarFault(
                field_name="index",
                raw_value=idx_int,
                reason=f"index must be in [0, {max_int}], got {idx_int}",
            )
        )
    permuted = _simon_cycle_walk(idx_int, max_int, int(seed), int(rounds))
    return Ok(as_non_negative_int(permuted))


def index_shuffle(index: int, max_index: int, seed: int, rounds: int = 4) -> int:
    """Compute the shuffled position of ``index`` in ``[0, max_index]`` in $O(1)$ time.

    Implements Grain's cycle-walking Simon Feistel cipher over ``std::seed_seq``.

    Args:
        index (int): Input index in ``[0, max_index]``.
        max_index (int): Maximum inclusive index.
        seed (int): 32-bit integer seed.
        rounds (int): Even number of Feistel rounds in ``[4, 1024]``.

    Returns:
        int: Deterministically permuted index in ``[0, max_index]``.
    """
    parsed_rounds = raise_grain_boundary(parse_feistel_rounds(rounds))
    if not is_non_bool_int(index) or not is_non_bool_int(max_index) or index < 0 or max_index < 0 or index > max_index:
        return raise_grain_boundary(
            Err(
                RefinedScalarFault(
                    field_name="index",
                    raw_value=int(index),
                    reason=f"index must be in [0, {max_index}], got {index}",
                    is_type_error=not (is_non_bool_int(index) and is_non_bool_int(max_index)),
                )
            )
        )
    if not is_non_bool_int(seed):
        return raise_grain_boundary(
            Err(
                RefinedScalarFault(
                    field_name="seed",
                    raw_value=str(seed),
                    reason="seed must be an integer",
                    is_type_error=True,
                )
            )
        )
    refined_idx = raise_grain_boundary(parse_non_negative_field("index", index))
    refined_max = raise_grain_boundary(parse_non_negative_field("max_index", max_index))
    refined_seed = SeedU32(as_non_negative_int(seed & 0xFFFFFFFF))
    permuted = raise_grain_boundary(
        index_shuffle_result(
            index=refined_idx,
            max_index=refined_max,
            seed=refined_seed,
            rounds=parsed_rounds,
        )
    )
    return int(permuted)


@dataclasses.dataclass
class DeterministicGenerator(RNGGeneratorProtocol):
    """Pure-Python deterministic random number generator compatible with Grain, JAX, and Flax RNGs."""

    _seed: int | None = None
    _algorithm_name: str = "PCG64"
    _jax_key: JaxArray | None = None

    def __init__(
        self,
        seed: int | None = None,
        algorithm_name: str = "PCG64",
        jax_key: JaxArray | None = None,
    ) -> None:
        """Initialize the deterministic generator.

        Args:
            seed (int | None): Optional integer seed for reproducibility.
            algorithm_name (str): Bit-generator display name for string formatting.
            jax_key (JaxArray | None): Optional pre-derived ``zero_jax.random.PRNGKey`` array.
        """
        self._seed = seed
        self._algorithm_name = algorithm_name
        self._rng = random.Random(seed)
        self._jax_key = jax_key

    @property
    def seed_value(self) -> int | None:
        """Return the configured integer seed if explicitly set.

        Returns:
            int | None: Configured seed value or ``None``.
        """
        return self._seed

    @property
    def algorithm_name(self) -> str:
        """Return the display name of the active bit generator.

        Returns:
            str: Bit-generator algorithm name.
        """
        return self._algorithm_name

    def random(self) -> float:
        """Return a random floating-point value in ``[0.0, 1.0)``.

        Returns:
            float: Uniformly distributed float in ``[0.0, 1.0)``.
        """
        return self._rng.random()

    def uniform(self, low: float = 0.0, high: float = 1.0) -> float:
        """Return a random floating-point value in ``[low, high)``.

        Args:
            low (float): Lower bound of the interval.
            high (float): Upper bound of the interval.

        Returns:
            float: Uniformly sampled float in ``[low, high)``.
        """
        return self._rng.uniform(low, high)

    def integers(self, low: int, high: int | None = None) -> int:
        """Return a random integer from ``[0, low)`` or ``[low, high)``.

        Args:
            low (int): Inclusive lower bound (or exclusive upper bound if ``high`` is None).
            high (int | None): Exclusive upper bound when provided.

        Returns:
            int: Sampled integer.
        """
        if high is None:
            return self._rng.randrange(0, low)
        return self._rng.randrange(low, high)

    def permutation(self, x: int | Sequence[int]) -> list[int] | ArrayProtocol:
        """Return a randomly permuted list of integers.

        Args:
            x (int | Sequence[int]): Integer count ``n`` or sequence of integers.

        Returns:
            list[int] | ArrayProtocol: Shuffled list of integers.
        """
        items = list(range(x)) if isinstance(x, int) else list(x)
        self._rng.shuffle(items)
        return items

    def jax_key(self) -> JaxArray:
        """Return a deterministic ``zero_jax.random.PRNGKey`` array and split internal state.

        Returns:
            JaxArray: 2-element ``uint32`` ``zero_jax.numpy.ndarray`` PRNGKey.
        """
        if self._jax_key is None:
            base_int = 0 if self._seed is None else (self._seed & 0xFFFFFFFF)
            self._jax_key = _as_jax_key(zero_jax.random.PRNGKey(base_int))
        split_pair = _split_jax_key(self._jax_key, 2)
        subkey: JaxArray = split_pair[0]
        self._jax_key = split_pair[1]
        return subkey

    def flax_rngs(self) -> FlaxRngs:
        """Return a 3-stream ``FlaxRngs`` container initialized from ``self.jax_key()``.

        Populates ``default``, ``params``, and ``dropout`` streams backed by
        ``zero_jax.random.split`` for stochastic data transforms.

        Returns:
            FlaxRngs: Initialized 3-stream ``FlaxRngs`` container.
        """
        split_keys = _split_key_via_jax(self.jax_key(), 3)
        return _GrainRngs(split_keys[0], params=split_keys[1], dropout=split_keys[2])

    def __repr__(self) -> str:
        """Return the string representation matching NumPy Generator format.

        Returns:
            str: Formatted generator representation.
        """
        return f"Generator({self._algorithm_name})"


def _deterministic_generator_eq(lhs: DeterministicGenerator, rhs: DeterministicGenerator) -> bool:
    """Compare two ``DeterministicGenerator`` instances by seed configuration.

    Args:
        lhs (DeterministicGenerator): First deterministic generator.
        rhs (DeterministicGenerator): Second deterministic generator.

    Returns:
        bool: True when both generators share identical seed values.
    """
    return lhs.seed_value == rhs.seed_value


def _split_deterministic_generator(
    gen: DeterministicGenerator,
    num: int,
) -> Result[CompilerDomainError, tuple[DeterministicGenerator, ...]]:
    """Deterministically split ``gen`` into ``num`` independent sub-generators.

    Args:
        gen (DeterministicGenerator): Parent deterministic generator.
        num (int): Positive number of child generators to derive.

    Returns:
        Result[CompilerDomainError, tuple[DeterministicGenerator, ...]]:
            ``Ok`` tuple of ``num`` child generators or ``Err(InvariantViolationFault)``.
    """
    if not is_non_bool_int(num) or num <= 0:
        return Err(
            InvariantViolationFault(
                subsystem="zero_grain.rng_discipline",
                invariant="positive_split_count",
                context=f"Expected num >= 1, got {num!r}",
            )
        )
    base = 0 if gen.seed_value is None else (gen.seed_value & 0xFFFFFFFF)
    children = tuple(
        DeterministicGenerator(
            seed=((base * 1_000_003 + idx * 9_999_991 + 1) & 0xFFFFFFFF),
            algorithm_name=gen.algorithm_name,
        )
        for idx in range(num)
    )
    return Ok(children)


def _generator_to_canonical_seed(
    gen: DeterministicGenerator,
) -> Result[CompilerDomainError, CompilerTensor]:
    """Encode ``gen`` into a canonical 2-element ``int64`` ``CompilerTensor`` ``[seed, has_seed]``.

    Args:
        gen (DeterministicGenerator): Source deterministic generator.

    Returns:
        Result[CompilerDomainError, CompilerTensor]: ``Ok(CompilerTensor)`` of shape ``(2,)``.
    """
    has_seed = 1 if gen.seed_value is not None else 0
    seed_int = int(gen.seed_value) if gen.seed_value is not None else 0
    return Ok(
        CompilerTensor(
            [seed_int, has_seed],
            CompilerTensorConfig((2,), CompilerDType.int64, CompilerDevice("cpu")),
        )
    )


def _generator_from_canonical_seed(
    seed_tensor: CompilerTensor,
) -> Result[CompilerDomainError, DeterministicGenerator]:
    """Decode a canonical 2-element ``CompilerTensor`` back into a ``DeterministicGenerator``.

    Args:
        seed_tensor (CompilerTensor): Canonical seed tensor of shape ``(2,)``.

    Returns:
        Result[CompilerDomainError, DeterministicGenerator]:
            ``Ok(DeterministicGenerator)`` or ``Err(InvariantViolationFault)``.
    """
    if seed_tensor.shape != (2,):
        return Err(
            InvariantViolationFault(
                subsystem="zero_grain.rng_discipline",
                invariant="canonical_seed_shape_2",
                context=f"Expected canonical seed tensor shape (2,), got {seed_tensor.shape}",
            )
        )
    raw_vals = array_to_list(JaxArray(seed_tensor))
    if not isinstance(raw_vals, list) or len(raw_vals) != 2:
        return Err(
            InvariantViolationFault(
                subsystem="zero_grain.rng_discipline",
                invariant="canonical_seed_list_len_2",
                context="Canonical seed tensor did not decode to a 2-element list",
            )
        )
    v0 = raw_vals[0]
    v1 = raw_vals[1]
    seed_int = int(v0) if isinstance(v0, (int, float)) else 0
    has_seed = int(v1) if isinstance(v1, (int, float)) else 0
    return Ok(DeterministicGenerator(seed=seed_int if has_seed != 0 else None))


DETERMINISTIC_GENERATOR_EQ: Eq[DeterministicGenerator] = Eq(eq=_deterministic_generator_eq)

GRAIN_RNG_DISCIPLINE: RNGDisciplineWitness[DeterministicGenerator] = RNGDisciplineWitness(
    split_key=_split_deterministic_generator,
    to_canonical_seed=_generator_to_canonical_seed,
    from_canonical_seed=_generator_from_canonical_seed,
)


def _extract_array_seed(key_arr: ArrayProtocol) -> int:
    """Extract a deterministic 32-bit integer seed from an ``ArrayProtocol`` PRNG key.

    Args:
        key_arr (ArrayProtocol): PRNG key array (such as ``zero_jax.random.PRNGKey``).

    Returns:
        int: Extracted integer seed.
    """
    raw = array_to_list(key_arr)
    raw_items: list[ScalarElement | NestedNumericList] = list(raw) if isinstance(raw, list) else [raw]
    if len(raw_items) == 2 and raw_items[0] == 0 and isinstance(raw_items[1], int):
        return int(raw_items[1])
    acc = 0
    for item in raw_items:
        acc = ((acc * 1_000_003) ^ (int(item) if isinstance(item, int) else 0)) & 0xFFFFFFFF
    return acc


def _resolve_seed_int(
    seed: SeedSpec | None,
) -> int | None:
    """Resolve an ``int``, ``PRNGKey`` array, ``Rngs``, or ``RngStream`` into an integer seed.

    Args:
        seed (SeedSpec | None): Seed value or PRNG key source.

    Returns:
        int | None: Resolved integer seed, or None if ``seed`` is None.
    """
    if seed is None:
        return None
    if isinstance(seed, int):
        return seed
    if isinstance(seed, (FlaxRngs, FlaxRngStream)):
        return _extract_array_seed(seed())
    return _extract_array_seed(seed)


def create_rng(
    seed: SeedSpec | None = None,
) -> RNGGeneratorProtocol:
    """Create a deterministic RNG using NumPy when loaded or pure Python otherwise.

    Args:
        seed (SeedSpec | None): Optional integer seed, ``PRNGKey``, ``Rngs``, or ``RngStream``.

    Returns:
        RNGGeneratorProtocol: Deterministic random number generator instance.
    """
    resolved_seed = _resolve_seed_int(seed)
    np_mod = get_numpy_module()
    if np_mod is not None:
        return np_mod.random.default_rng(resolved_seed)
    return DeterministicGenerator(seed=resolved_seed)


def derive_rng(
    base_seed: SeedSpec | None,
    index: int,
    op_seed: int = 0,
) -> DeterministicGenerator:
    """Derive a per-record deterministic RNG from ``base_seed``, ``index``, and ``op_seed``.

    Uses ``zero_jax.random.fold_in`` and ``zero_jax.random.split`` to derive an
    independent per-record ``PRNGKey`` alongside the deterministic integer seed.

    Args:
        base_seed (SeedSpec | None): Base integer seed, ``PRNGKey``, ``Rngs``, or ``RngStream``.
        index (int): Global record index.
        op_seed (int): Operation-level seed offset.

    Returns:
        DeterministicGenerator: Independent deterministic RNG for the given record.
    """
    resolved_base = _resolve_seed_int(base_seed)
    effective_base = 0 if resolved_base is None else resolved_base
    if isinstance(base_seed, JaxArray) and base_seed.shape == (2,):
        base_key: JaxArray = base_seed
    else:
        base_key = _as_jax_key(zero_jax.random.PRNGKey(effective_base & 0xFFFFFFFF))
    folded_t = stateless_fold_in(_key_to_compiler_tensor(base_key), index)
    folded_key: JaxArray = JaxArray(folded_t) if isinstance(folded_t, CompilerTensor) else base_key
    if op_seed != 0:
        folded_op_t = stateless_fold_in(_key_to_compiler_tensor(folded_key), op_seed)
        folded_key = JaxArray(folded_op_t) if isinstance(folded_op_t, CompilerTensor) else folded_key
    split_keys = _split_jax_key(folded_key, 2)
    derived_key: JaxArray = split_keys[0]
    combined_seed = (effective_base * 1_000_003 + index * 9_999_991 + op_seed) & 0xFFFFFFFF
    return DeterministicGenerator(
        seed=combined_seed,
        algorithm_name="Philox",
        jax_key=derived_key,
    )


__all__ = [
    "DETERMINISTIC_GENERATOR_EQ",
    "DeterministicGenerator",
    "GRAIN_RNG_DISCIPLINE",
    "_GrainRngStream",
    "_GrainRngs",
    "_extract_array_seed",
    "_resolve_seed_int",
    "create_rng",
    "derive_rng",
    "index_shuffle",
    "index_shuffle_result",
]
