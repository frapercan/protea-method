"""CSR rows in canonical form, and the sparse products the exact cosines are built from.

Every sum here runs in one order: over a row's columns in ascending order, one term
at a time, starting from zero. ``np.bincount`` accumulates its weights in the order
it is given them, and the terms are always handed to it in that order. The order
depends on the two rows of a pair alone. It does not depend on the block a row was
cut into, the block of queries, the thread, or the machine's BLAS, so the searches in
:mod:`protea_method.fused_cosine` return the same neighbours and the same distances
for every block size and worker count.

The products are separate numpy multiplications, then additions: no fused
multiply-add, which a compiled sparse product may or may not use depending on how it
was built. That is also why a row's squared norm, summed from the same products in
the same order as its product with another row, makes the cosine of a row with
itself exactly 1.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from protea_method.knn_search import _concat_ranges

__all__ = [
    "PAIR_BUDGET",
    "CanonicalRows",
    "ColumnPlaces",
    "Postings",
    "canonical_rows",
    "postings",
    "products",
]

#: Pairs of (reference entry, query posting) gathered at once. Each pair costs about
#: forty bytes of temporaries, so this bounds that part of a block near 170 MB. The
#: rows of a block are grouped whole, so no product is split between two groups; a
#: single row with more pairs than this forms its own group.
PAIR_BUDGET = 1 << 22


@dataclass(frozen=True)
class CanonicalRows:
    """Some rows of a CSR matrix with sorted, distinct columns, no stored zero, float64 values.

    ``indptr`` starts at zero and has one entry more than there are rows.
    """

    indptr: np.ndarray
    indices: np.ndarray
    data: np.ndarray

    @property
    def n_rows(self) -> int:
        return int(self.indptr.shape[0] - 1)

    def row_of_entry(self) -> np.ndarray:
        """The row each stored entry belongs to."""
        return np.repeat(np.arange(self.n_rows, dtype=np.int64), np.diff(self.indptr))

    def empty(self) -> np.ndarray:
        """The rows that store no non-zero value: zero vectors."""
        return np.asarray(np.diff(self.indptr) == 0)

    def row_sums(self, per_entry: np.ndarray) -> np.ndarray:
        """Each row's sum of ``per_entry``, in ascending column order, from zero."""
        return np.bincount(self.row_of_entry(), weights=per_entry, minlength=self.n_rows)


def canonical_rows(matrix: Any, start: int, stop: int) -> CanonicalRows:
    """Rows ``start`` to ``stop`` of a CSR matrix, canonical.

    Rows already canonical (columns ascending and distinct within each row, no
    stored zero) are returned as they are, values as float64. Otherwise duplicate
    columns are summed in their stored order, the columns sorted, and stored zeros
    dropped. A row's canonical form depends on its own entries alone, so it is the
    same whatever block the row is read in.
    """
    indptr = np.asarray(matrix.indptr)
    low, high = int(indptr[start]), int(indptr[stop])
    rows = CanonicalRows(
        np.asarray(indptr[start : stop + 1], dtype=np.int64) - low,
        np.asarray(matrix.indices[low:high], dtype=np.int64),
        np.asarray(matrix.data[low:high], dtype=np.float64),
    )
    if _is_canonical(rows):
        return rows
    return _canonicalised(rows)


def _is_canonical(rows: CanonicalRows) -> bool:
    if rows.data.size == 0:
        return True
    if not bool(np.all(rows.data != 0.0)):
        return False
    row = rows.row_of_entry()
    ascending = np.diff(rows.indices) > 0
    new_row = row[1:] != row[:-1]
    return bool(np.all(ascending | new_row))


def _canonicalised(rows: CanonicalRows) -> CanonicalRows:
    """Duplicates summed in stored order, columns sorted, zeros dropped."""
    row = rows.row_of_entry()
    # lexsort is stable: duplicates keep their stored order, so their sum does too.
    order = np.lexsort((rows.indices, row))
    row, column, value = row[order], rows.indices[order], rows.data[order]
    first = np.ones(row.size, dtype=bool)
    first[1:] = (row[1:] != row[:-1]) | (column[1:] != column[:-1])
    summed = np.bincount(np.cumsum(first) - 1, weights=value)
    row, column = row[first], column[first]
    kept = summed != 0.0
    row, column, summed = row[kept], column[kept], summed[kept]
    indptr = np.zeros(rows.n_rows + 1, dtype=np.int64)
    np.cumsum(np.bincount(row, minlength=rows.n_rows), out=indptr[1:])
    return CanonicalRows(indptr, column, summed)


@dataclass(frozen=True)
class Postings:
    """Some query rows transposed, over the columns they hold and no other.

    ``columns`` are the distinct columns the rows hold, ascending. The postings of
    ``columns[j]`` are the ``counts[j]`` entries of ``rows`` and ``values`` from
    ``starts[j]`` on: the queries holding it, in ascending order, and their values.
    ``counts`` ends with a 0, which a column the rows do not hold (place -1) reads.
    Every array grows with the values the rows store, not with ``n_columns``.
    """

    n_columns: int
    columns: np.ndarray
    starts: np.ndarray
    counts: np.ndarray
    rows: np.ndarray
    values: np.ndarray


def postings(rows: CanonicalRows, n_columns: int, column_scale: np.ndarray | None) -> Postings:
    """The postings of some canonical query rows over ``n_columns`` columns.

    With ``column_scale``, each value is multiplied by its column's scale first; the
    standardised cosine scales the query side by ``1 / sd^2`` here, as the
    laboratory's expansion does.
    """
    order = np.argsort(rows.indices, kind="stable")
    columns = rows.indices[order]
    values = rows.data[order]
    if column_scale is not None:
        values = values * column_scale[columns]
    new_column = np.ones(columns.size, dtype=bool)
    new_column[1:] = columns[1:] != columns[:-1]
    starts = np.flatnonzero(new_column)
    counts = np.append(np.diff(starts, append=columns.size), 0).astype(np.int32)
    return Postings(n_columns, columns[starts], starts, counts, rows.row_of_entry()[order], values)


class ColumnPlaces:
    """Every column's place among one query block's columns, or -1 where the block holds none.

    4 bytes per column. Each thread that searches a sparse component holds one, so a
    search holds one per worker and sparse component, whatever the number of query
    blocks. The query blocks are encoded in it in turn, each by clearing the previous
    block's columns and setting its own, so that work follows the values the blocks
    store, not the number of columns; a block encoded last is not encoded again.
    """

    def __init__(self, n_columns: int) -> None:
        self.places = np.full(n_columns, -1, dtype=np.int32 if n_columns < 2**31 else np.int64)
        self.encoded: Postings | None = None

    def of(self, queries: Postings) -> np.ndarray:
        """The map, encoding ``queries``' columns."""
        if self.encoded is not queries:
            if self.encoded is not None:
                self.places[self.encoded.columns] = -1
            self.places[queries.columns] = np.arange(queries.columns.size, dtype=self.places.dtype)
            self.encoded = queries
        return self.places


def products(
    refs: CanonicalRows, queries: Postings, n_queries: int, places: ColumnPlaces
) -> np.ndarray:
    """Every (reference, query) product over shared columns: ``(refs.n_rows, n_queries)``, float64.

    A pair's product is the sum, over the columns both hold in ascending order, of
    the reference value times the query's posting value; a pair sharing no column is
    zero. The rows are taken in groups of whole rows of at most :data:`PAIR_BUDGET`
    pairs, each written to its own slice of the output. ``places`` is the calling
    thread's own map (:class:`ColumnPlaces`), which this call may encode ``queries`` in.
    """
    out = np.zeros((refs.n_rows, n_queries), dtype=np.float64)
    if refs.data.size == 0 or queries.columns.size == 0:
        return out
    place = places.of(queries)[refs.indices]
    held = queries.counts[place]
    pairs_before = np.zeros(refs.data.size + 1, dtype=np.int64)
    np.cumsum(held, out=pairs_before[1:])
    flat = out.reshape(-1)
    row_of_entry = refs.row_of_entry()
    for first, last in _row_groups(pairs_before[refs.indptr], PAIR_BUDGET):
        low, high = int(refs.indptr[first]), int(refs.indptr[last])
        entries = np.flatnonzero(held[low:high]) + low
        if entries.size == 0:
            continue
        counts = held[entries]
        starts = queries.starts[place[entries]]
        seg = _concat_ranges(starts, starts + counts, int(counts.sum()))
        target = (np.repeat(row_of_entry[entries], counts) - first) * n_queries + queries.rows[seg]
        terms = np.repeat(refs.data[entries], counts) * queries.values[seg]
        flat[first * n_queries : last * n_queries] = np.bincount(
            target, weights=terms, minlength=(last - first) * n_queries
        )
    return out


def _row_groups(pairs_at_row_start: np.ndarray, budget: int) -> Iterator[tuple[int, int]]:
    """Consecutive groups of whole rows, each with at most ``budget`` pairs (or a single row)."""
    n_rows = pairs_at_row_start.shape[0] - 1
    first = 0
    while first < n_rows:
        limit = pairs_at_row_start[first] + budget
        last = int(np.searchsorted(pairs_at_row_start, limit, side="right")) - 1
        last = min(max(last, first + 1), n_rows)
        yield first, last
        first = last
