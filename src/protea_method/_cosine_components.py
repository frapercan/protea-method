"""Each component's cosines for one block of references against one block of queries.

Every cosine is ``dot / sqrt(squared norm of the reference * squared norm of the
query)``, in float64, where ``dot`` and the squared norms are sums of the same
products in the same order. So a row's cosine with an identical row is exactly 1, and
a pair's cosine is the same number whatever block either row was read in. A row with
no non-zero value (or, for the standardised cosine, whose standardised squared norm
is not positive) is a zero vector: its cosine with every row is 0.

Sparse components (:class:`SparseComponent`) are exact as they are computed: their
sums run in a fixed order (:mod:`protea_method._sparse_rows`).

A dense component's block of products comes from BLAS, whose summation order changes
with the shape of the product and the thread count (measured on this OpenBLAS: the
same element differs by about 1e-13 between reference blocks of 4,096 and 5,000 rows).
So a dense cosine taken from that block is a first pass with a proven bound,
:attr:`DenseComponent.margin`, and the cosines that can decide a neighbour are summed
again in a fixed order by :meth:`DenseComponent.exact_pairs`. The bound is Higham's
for a dot product of ``d`` terms, ``gamma_d = d u / (1 - d u)`` with ``u = 2**-53``,
for each of the two sums, plus the roundings of the division (*Accuracy and
Stability of Numerical Algorithms*, 2nd ed., section 3.1). It holds for any order of
summation, with or without fused multiply-adds. Both passes divide by the same
denominator, built from the same squared norms, so only the dot products differ. A
product that underflows shifts a dot by at most ``d * 2**-1074``, which against a
squared norm of at least ``2**-500`` is far inside the margin's slack.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np

from protea_method._sparse_rows import (
    CanonicalRows,
    ColumnPlaces,
    Postings,
    canonical_rows,
    postings,
    products,
)

__all__ = [
    "LARGEST_SQUARED_NORM",
    "SMALLEST_SQUARED_NORM",
    "UNIT_ROUNDOFF",
    "DenseComponent",
    "SparseComponent",
    "gamma",
]

#: The float64 unit roundoff.
UNIT_ROUNDOFF = 2.0**-53

#: Pairs whose dense products are summed again at once, one dimension after another.
_PAIRS_AT_ONCE = 1 << 16

#: The range a positive squared norm must lie in: the product of two such norms, whose
#: square root is the denominator of a cosine, then neither overflows nor underflows.
SMALLEST_SQUARED_NORM = 2.0**-500
LARGEST_SQUARED_NORM = 2.0**500


def gamma(terms: int) -> float:
    """``gamma_n`` in float64: the relative error bound of a sum of ``n`` products."""
    nu = terms * UNIT_ROUNDOFF
    if nu >= 0.5:
        raise ValueError(f"no useful float64 error bound for {terms}-term dot products")
    return nu / (1.0 - nu)


class Norms(NamedTuple):
    """One side's squared norms, and its zero vectors (whose squared norm is replaced by 1)."""

    squares: np.ndarray
    zero: np.ndarray


def _norms(squares: np.ndarray, zero: np.ndarray) -> Norms:
    """The norms of one side; a squared norm that is not positive makes its row a zero vector.

    A positive squared norm outside :data:`SMALLEST_SQUARED_NORM` to
    :data:`LARGEST_SQUARED_NORM` is refused rather than let the product of two
    leave float64's range, which would turn a cosine into 0 or into nan.
    """
    positive = squares > 0.0
    out_of_range = (squares < SMALLEST_SQUARED_NORM) | (squares > LARGEST_SQUARED_NORM)
    outside = ~np.isfinite(squares) | (positive & out_of_range)
    if bool(np.any(outside)):
        raise ValueError(
            "a squared norm lies outside 2**-500 to 2**500 (or overflows): the vectors are too "
            "large or too small to compare exactly in double precision; scale them first"
        )
    zero = zero | ~positive
    return Norms(np.where(zero, 1.0, squares), zero)


def cosines_from_products(dots: np.ndarray, refs: Norms, queries: Norms) -> np.ndarray:
    """``(refs, queries)`` cosines from their dot products, in place; zero vectors give 0."""
    denominator = np.multiply.outer(refs.squares, queries.squares)
    np.sqrt(denominator, out=denominator)
    np.divide(dots, denominator, out=dots)
    dots[refs.zero, :] = 0.0
    dots[:, queries.zero] = 0.0
    return dots


def pair_cosines(
    dots: np.ndarray, refs: Norms, queries: Norms, pairs: tuple[np.ndarray, np.ndarray]
) -> np.ndarray:
    """The same arithmetic as :func:`cosines_from_products`, for some (reference, query) pairs."""
    ref_rows, query_rows = pairs
    cosines = dots / np.sqrt(refs.squares[ref_rows] * queries.squares[query_rows])
    cosines[refs.zero[ref_rows] | queries.zero[query_rows]] = 0.0
    return np.asarray(cosines)


def _sequential_squares(transposed: np.ndarray) -> np.ndarray:
    """Each column's sum of squares over the rows of ``transposed``, first row first."""
    total = transposed[0] * transposed[0]
    for term in range(1, transposed.shape[0]):
        total += transposed[term] * transposed[term]
    return np.asarray(total)


class DenseSide(NamedTuple):
    """Dense rows in float64, transposed (dimension-major, contiguous), and their norms."""

    rows: np.ndarray
    transposed: np.ndarray
    norms: Norms


def dense_side(matrix: np.ndarray) -> DenseSide:
    rows = np.asarray(matrix, dtype=np.float64)
    transposed = np.ascontiguousarray(rows.T)
    squares = _sequential_squares(transposed)
    return DenseSide(rows, transposed, _norms(squares, np.zeros(squares.shape, dtype=bool)))


@dataclass
class DenseComponent:
    """A dense cosine, prepared for the blocks of a search."""

    weight: float
    references: np.ndarray
    queries: list[DenseSide]

    @property
    def margin(self) -> float:
        """A bound on how far a first-pass cosine, times the weight, lies from the exact one."""
        dimension = int(self.references.shape[1])
        return self.weight * (3.0 * gamma(dimension) + 8.0 * UNIT_ROUNDOFF)

    def reference_block(self, start: int, stop: int) -> DenseSide:
        return dense_side(self.references[start:stop])

    def cosines(self, block: DenseSide, query_block: int) -> np.ndarray:
        """First-pass cosines of the block against one query block, through BLAS."""
        queries = self.queries[query_block]
        dots = np.asarray(block.rows @ queries.transposed, dtype=np.float64)
        return cosines_from_products(dots, block.norms, queries.norms)

    def exact_pairs(
        self, block: DenseSide, query_block: int, pairs: tuple[np.ndarray, np.ndarray]
    ) -> np.ndarray:
        """The cosines of some pairs, their products summed over the dimensions in order."""
        queries = self.queries[query_block]
        ref_rows, query_rows = pairs
        dots = np.empty(ref_rows.shape[0], dtype=np.float64)
        for start in range(0, ref_rows.shape[0], _PAIRS_AT_ONCE):
            stop = start + _PAIRS_AT_ONCE
            dots[start:stop] = _sequential_dots(
                block.transposed, queries.transposed, ref_rows[start:stop], query_rows[start:stop]
            )
        return pair_cosines(dots, block.norms, queries.norms, pairs)


def _sequential_dots(
    references: np.ndarray, queries: np.ndarray, ref_rows: np.ndarray, query_rows: np.ndarray
) -> np.ndarray:
    """Each pair's dot product, first dimension first, as :func:`_sequential_squares` sums.

    ``references`` and ``queries`` are dimension-major; one dimension is gathered,
    multiplied and added at a time, into buffers as long as the pairs.
    """
    total = references[0, ref_rows] * queries[0, query_rows]
    ref_values = np.empty_like(total)
    query_values = np.empty_like(total)
    for term in range(1, references.shape[0]):
        np.take(references[term], ref_rows, out=ref_values)
        np.take(queries[term], query_rows, out=query_values)
        np.multiply(ref_values, query_values, out=ref_values)
        np.add(total, ref_values, out=total)
    return np.asarray(total)


class SparseSide(NamedTuple):
    """Canonical rows, their norms and, for the standardised cosine, their mean terms ``A``."""

    rows: CanonicalRows
    norms: Norms
    mean_terms: np.ndarray | None


@dataclass(frozen=True)
class Standardisation:
    """A column standardisation: ``w = 1 / sd^2``, ``m = mean * w`` and ``C = sum(mean * m)``."""

    column_weight: np.ndarray
    mean_weight: np.ndarray
    constant: float

    @classmethod
    def of(cls, mean: np.ndarray, standard_deviation: np.ndarray) -> Standardisation:
        column_weight = 1.0 / standard_deviation**2
        mean_weight = mean * column_weight
        return cls(column_weight, mean_weight, float(np.sum(mean * mean_weight)))


def sparse_side(rows: CanonicalRows, standardisation: Standardisation | None) -> SparseSide:
    """One side's squared norms: plain, or of the standardised vector by the expansion."""
    if standardisation is None:
        return SparseSide(rows, _norms(rows.row_sums(rows.data * rows.data), rows.empty()), None)
    weighted = rows.data * standardisation.column_weight[rows.indices]
    squares = rows.row_sums(rows.data * weighted)
    mean_terms = rows.row_sums(rows.data * standardisation.mean_weight[rows.indices])
    norm = ((squares - mean_terms) - mean_terms) + standardisation.constant
    return SparseSide(rows, _norms(norm, rows.empty()), mean_terms)


class SparseBlock(NamedTuple):
    """A block of reference rows, and the searching thread's column map."""

    side: SparseSide
    places: ColumnPlaces


@dataclass
class SparseComponent:
    """A plain or standardised sparse cosine, prepared for the blocks of a search.

    Each thread that searches it makes its own :class:`ColumnPlaces` the first time
    and keeps it for every reference block it searches after. A map lasts no longer
    than its thread and the component, so no longer than the search.
    """

    weight: float
    references: Any
    standardisation: Standardisation | None
    queries: list[tuple[SparseSide, Postings]]
    _threads: threading.local = field(
        default_factory=threading.local, init=False, repr=False, compare=False
    )

    margin = 0.0

    @classmethod
    def prepare(
        cls,
        weight: float,
        matrices: tuple[Any, Any],
        standardisation: Standardisation | None,
        query_blocks: list[tuple[int, int]],
    ) -> SparseComponent:
        queries, references = matrices
        scale = None if standardisation is None else standardisation.column_weight
        sides = []
        for start, stop in query_blocks:
            rows = canonical_rows(queries, start, stop)
            sides.append(
                (sparse_side(rows, standardisation), postings(rows, int(queries.shape[1]), scale))
            )
        return cls(weight, references, standardisation, sides)

    def reference_block(self, start: int, stop: int) -> SparseBlock:
        rows = canonical_rows(self.references, start, stop)
        return SparseBlock(sparse_side(rows, self.standardisation), self._column_places())

    def _column_places(self) -> ColumnPlaces:
        """The calling thread's column map, made the first time the thread asks."""
        places: ColumnPlaces | None = getattr(self._threads, "places", None)
        if places is None:
            places = ColumnPlaces(int(self.references.shape[1]))
            self._threads.places = places
        return places

    def cosines(self, block: SparseBlock, query_block: int) -> np.ndarray:
        """Exact cosines of the block against one query block."""
        side, query_postings = self.queries[query_block]
        reference = block.side
        dots = products(reference.rows, query_postings, side.rows.n_rows, block.places)
        if (
            self.standardisation is not None
            and reference.mean_terms is not None
            and side.mean_terms is not None
        ):
            dots -= reference.mean_terms[:, None]
            dots -= side.mean_terms[None, :]
            dots += self.standardisation.constant
        return cosines_from_products(dots, reference.norms, side.norms)
