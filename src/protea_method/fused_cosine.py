"""Exact cosine searches over dense and sparse rows, alone or fused by weight.

A search compares every query with every reference through one or more
*components*. Each component is an exact cosine between a query row and a
reference row of its own representation:

:class:`DenseCosine`
    Dense vectors: ``q . r / (norm(q) norm(r))``, the cosine the ``numpy`` backend of
    :func:`protea_method.knn_search.search_knn` ranks by.
:class:`SparseCosine`
    CSR rows, the plain cosine, no centring (the lexicon theme mass: 32,768 themes,
    one to about ten non-zero values per row).
:class:`StandardisedSparseCosine`
    CSR rows of frequencies, each column standardised by a population mean ``mu``
    and standard deviation ``sd``: the cosine of ``z = (f - mu) / sd`` over every
    column (the five-residue word fingerprint: 3,200,000 possible words).

The fused similarity of a (query, reference) pair is ``sum_i w_i * cosine_i``, the
components summed in the order given, and the distance is ``1 - fused similarity``.
The weights must be non-negative and sum to 1 within 1e-9; they are used as given,
never rescaled. A component with weight 0 is checked and then skipped: it would add
an exact zero. Because the weights are not rescaled, a fused distance can fall
outside ``[0, 2]`` by about as much as their sum deviates from 1, which the
tolerance keeps within 1e-9: rows identical in every component lie at
``1 - sum_i w_i``, below zero when the weights sum to slightly more than 1.

THE STANDARDISED COSINE, EXACTLY. ``z`` is dense even when ``f`` is sparse, so its
cosine is expanded into sparse products and two numbers per row (the laboratory's
expansion, ``five-letter-words/width_pick.py``, class ``Exact``)::

    z_q . z_r = F_q diag(w) F_r' - A_q - A_r + C      w = 1 / sd^2
    norm(z)^2 = F diag(w) F' - 2 A + C                A = F diag(w) mu
                                                      C = mu' diag(w) mu

It is an identity, not an approximation: expanding ``(f_q - mu)' diag(w) (f_r - mu)``
gives exactly these four terms. ``sd`` is taken as given and nothing is added to it:
PROTEA's word statistics (``protea.core.residue_word_statistics``) already store
``sqrt(max(E[f^2] - mu^2, 0)) + 1e-6``, the laboratory's offset, and so must any
caller's. Every ``sd`` must be positive.

ZERO VECTORS. A row with no stored non-zero value (a protein without any population
word, a protein without a theme, a dense row of zeros) is a zero vector: its cosine
with every row is 0 and its distance in a single-component search exactly 1. For the
standardised cosine this is the bank's rule, not the expansion's: the expansion would
give such a row the negated mean vector. A row whose squared norm is not positive
(for the standardised cosine, ``f`` equal to ``mu`` on every column; for a dense row,
values so small that their squares underflow to 0) is a zero vector too. A positive
squared norm below ``2**-500`` or above ``2**500`` is refused: the product of two,
under the square root of a cosine's denominator, would leave float64's range.

EXACT AND DETERMINISTIC. Every product that decides a neighbour is float64, and
every sum that decides one runs in a fixed order, so the neighbours and their
distances are the same for every block size and every worker count:

- the sparse products and squared norms are summed over a row's columns in ascending
  order (:mod:`protea_method._sparse_rows`); the cosine of a row with an identical row
  is exactly 1;
- a dense component's products go through BLAS for a first pass, whose summation order
  changes with the block's shape and the thread count, so a pair that can decide a
  neighbour is summed again over the dimensions in order before it is selected; the
  first pass is within a proven margin (:mod:`protea_method._cosine_components`), and
  the shortlist that margin defines holds every reference the exact distances keep
  (:mod:`protea_method._blockwise_search`).

Selection is the exact path's: by distance, then by reference position, with no
rounding. The result is ``list[list[tuple[str, float]]]``, one list per query sorted
ascending, at most ``k`` long (``k`` above the number of references returns them
all), and ``distance_threshold`` drops what lies above it after the k nearest are
chosen, as :func:`~protea_method.knn_search.search_knn` applies it. The dense
component differs from the ``numpy`` backend in one respect: it divides by the norm
itself where that backend divides by the norm plus 1e-9, a relative difference of
about ``1e-9 / norm``.

BLOCKS AND MEMORY. References are read ``Blocking.reference_rows`` at a time, queries
``Blocking.query_rows`` at a time, and ``Blocking.workers`` reference blocks run at
once in threads. Each worker holds a few float64 matrices of ``reference_rows x
query_rows`` (about ``(number of components + 4) * 8`` bytes per pair), up to
:data:`protea_method._sparse_rows.PAIR_BUDGET` gathered pairs and, per sparse
component, a map of 4 bytes per column (12.8 MB over the 3,200,000 five-residue
words). The references are read in place, a block at a time, and never copied whole.
The queries are prepared once per query block: in float64 for the dense components,
and for the sparse ones as postings over the columns the block holds, which grow
with the values it stores and not with the number of columns. Smaller query blocks
therefore shrink the workers' matrices and leave the prepared queries' size as it is.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import sparse

from protea_method._blockwise_search import SearchPlan, search_blocks
from protea_method._cosine_components import (
    UNIT_ROUNDOFF,
    DenseComponent,
    SparseComponent,
    Standardisation,
    dense_side,
)
from protea_method.knn_search import _check_alignment

if TYPE_CHECKING:
    from protea_method.pipeline import PredictConfig

__all__ = [
    "WEIGHT_TOLERANCE",
    "Blocking",
    "CosineComponent",
    "DenseCosine",
    "SparseCosine",
    "StandardisedSparseCosine",
    "fused_unified_knn",
    "search_fused_cosine",
    "search_sparse_cosine",
    "search_standardised_sparse_cosine",
]

#: How far the weights' sum may lie from 1.
WEIGHT_TOLERANCE = 1e-9

#: Values checked at once when the inputs are checked for values that are not finite.
_CHECK_CHUNK = 1 << 24


@dataclass(frozen=True)
class DenseCosine:
    """Dense vectors compared by their cosine: ``queries`` and ``references`` are 2-D arrays."""

    queries: np.ndarray
    references: np.ndarray


@dataclass(frozen=True)
class SparseCosine:
    """CSR rows compared by their plain cosine (``scipy.sparse`` CSR arrays or matrices)."""

    queries: Any
    references: Any


@dataclass(frozen=True)
class StandardisedSparseCosine:
    """CSR rows compared by the cosine of ``(f - mean) / standard_deviation``.

    ``mean`` and ``standard_deviation`` hold one value per column, the standard
    deviation as the statistics carry it (any offset already added).
    """

    queries: Any
    references: Any
    mean: np.ndarray
    standard_deviation: np.ndarray


CosineComponent = DenseCosine | SparseCosine | StandardisedSparseCosine


@dataclass(frozen=True)
class Blocking:
    """How a search is cut into blocks, and how many reference blocks run at once.

    The answer is the same for every value; only time and memory change.
    """

    reference_rows: int = 2048
    query_rows: int = 4096
    workers: int = 1

    def __post_init__(self) -> None:
        for name in ("reference_rows", "query_rows", "workers"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | np.integer) or value < 1:
                raise ValueError(f"Blocking.{name} must be a positive integer, got {value!r}")


def search_fused_cosine(
    components: Sequence[tuple[float, CosineComponent]],
    reference_accessions: Sequence[str],
    k: int,
    *,
    distance_threshold: float | None = None,
    blocking: Blocking | None = None,
) -> list[list[tuple[str, float]]]:
    """The k nearest references of every query by fused exact cosine distance.

    Parameters
    ----------
    components:
        ``(weight, component)`` pairs, summed in this order. Every component holds the
        same queries and the same references, in the same order.
    reference_accessions:
        One accession per reference row.
    k:
        Neighbours per query; 0 returns empty lists.
    distance_threshold:
        If set, neighbours whose distance is above it are dropped after the k
        nearest are chosen.
    blocking:
        Block sizes and workers (:class:`Blocking`); the default when omitted.

    Returns
    -------
    list[list[tuple[str, float]]]
        One list per query of ``(accession, distance)``, by distance and then by
        reference position.

    Raises
    ------
    ValueError
        If a weight is negative or not finite, the weights do not sum to 1 within
        :data:`WEIGHT_TOLERANCE`, a component's shapes or values are inconsistent,
        the components do not hold the same queries and references, or the
        accessions do not match the references.
    TypeError
        If a component is not one of the three kinds, or a sparse input is not CSR.
    """
    weights = _checked_weights(components)
    n_queries, n_references = _checked_sizes([c for _, c in components], reference_accessions)
    k_nearest = _checked_k(k, n_references)
    if distance_threshold is not None and math.isnan(distance_threshold):
        raise ValueError("distance_threshold is not a number")
    if k_nearest == 0 or n_queries == 0:
        return [[] for _ in range(n_queries)]
    weighted = [
        (weight, component) for weight, (_, component) in zip(weights, components, strict=True)
    ]
    plan = _plan(
        weighted, (n_queries, n_references), k_nearest, distance_threshold, blocking or Blocking()
    )
    hits = search_blocks(plan, list(reference_accessions), n_queries)
    _check_alignment(hits, n_queries, "fused cosine")
    return hits


def search_sparse_cosine(
    component: SparseCosine,
    reference_accessions: Sequence[str],
    k: int,
    *,
    distance_threshold: float | None = None,
    blocking: Blocking | None = None,
) -> list[list[tuple[str, float]]]:
    """The k nearest references by the exact plain cosine (see :func:`search_fused_cosine`)."""
    if not isinstance(component, SparseCosine):
        raise TypeError(f"expected a SparseCosine, got {type(component).__name__}")
    return search_fused_cosine(
        [(1.0, component)],
        reference_accessions,
        k,
        distance_threshold=distance_threshold,
        blocking=blocking,
    )


def search_standardised_sparse_cosine(
    component: StandardisedSparseCosine,
    reference_accessions: Sequence[str],
    k: int,
    *,
    distance_threshold: float | None = None,
    blocking: Blocking | None = None,
) -> list[list[tuple[str, float]]]:
    """The k nearest references by the standardised cosine (see :func:`search_fused_cosine`)."""
    if not isinstance(component, StandardisedSparseCosine):
        raise TypeError(f"expected a StandardisedSparseCosine, got {type(component).__name__}")
    return search_fused_cosine(
        [(1.0, component)],
        reference_accessions,
        k,
        distance_threshold=distance_threshold,
        blocking=blocking,
    )


def fused_unified_knn(
    *,
    query_accessions: list[str],
    components: Sequence[tuple[float, CosineComponent]],
    reference_accessions: list[str],
    annotations: dict[str, list[dict[str, Any]]],
    cfg: PredictConfig,
    blocking: Blocking | None = None,
) -> tuple[
    dict[str, list[list[tuple[str, float]]]],
    dict[str, dict[str, list[dict[str, Any]]]],
]:
    """The fused exact search as a retrieval, its lists ready for ``predict_from_neighbours``.

    One :func:`search_fused_cosine` over the whole bank, run as
    :func:`~protea_method.pipeline.predict` runs its unified dense search and returned
    in that search's shape, so the result goes to
    :func:`~protea_method.pipeline.predict_from_neighbours` as it is. The contract:

    - the components hold one query row per accession of ``query_accessions``, in its
      order, and one reference row per accession of ``reference_accessions``; the
      lists are paired with the queries by position, so a search that returns another
      number of lists is refused;
    - ``cfg.metric`` must be ``"cosine"``; ``cfg.backend`` and ``cfg.pre_normalized``
      are not read, since the components say how each cosine is computed;
    - the self exclusion is ``cfg``'s, as in the dense search: its margin, measured
      from the references (and ``cfg.sequence_keys`` for the by-sequence rule), is
      added to ``cfg.k`` before the search, and its drop cuts every list back to
      ``cfg.k`` after it, so it costs no depth except under
      ``"accession_after_retrieval"``, whose margin is zero by design. Under
      ``"sequence"`` with ``cfg.sequence_keys`` None nothing is excluded: the margin
      is 0 and the drop leaves the lists as they are;
    - ``cfg.distance_threshold`` drops what lies above it after the nearest are chosen;
    - the neighbours and distances are :func:`search_fused_cosine`'s: exact, and the
      same for every ``blocking``.

    Returns ``(neighbors_by_aspect, go_map_by_aspect)``, both keyed by the empty
    aspect ``""``: one list of ``(reference accession, distance)`` per query, nearest
    first, and the ``annotations`` of every neighbour seen.

    Raises ``ValueError`` when ``cfg.metric`` is not ``"cosine"`` or for any input
    :func:`search_fused_cosine` refuses (``TypeError`` for a component of another
    kind or a sparse input that is not CSR), ``RuntimeError`` when the lists do not
    match the query accessions, and ``SequenceIdentityMissingError`` (a
    ``RuntimeError``) under ``"sequence"`` when ``cfg.sequence_keys`` lacks a query.
    """
    # Imported here: the neighbour step imports this module for its components.
    from protea_method._knn_step import fused_unified_knn as neighbour_step

    return neighbour_step(
        query_accessions=query_accessions,
        components=components,
        reference_accessions=reference_accessions,
        annotations=annotations,
        cfg=cfg,
        blocking=blocking,
    )


def _plan(
    weighted: list[tuple[float, CosineComponent]],
    sizes: tuple[int, int],
    k: int,
    distance_threshold: float | None,
    blocking: Blocking,
) -> SearchPlan:
    """The components with a positive weight prepared, in their order, with the blocks."""
    n_queries, n_references = sizes
    step = int(blocking.query_rows)
    query_blocks = [(start, min(start + step, n_queries)) for start in range(0, n_queries, step)]
    prepared = [
        _prepared(weight, component, query_blocks) for weight, component in weighted if weight > 0.0
    ]
    return SearchPlan(
        components=prepared,
        n_references=n_references,
        k=k,
        distance_threshold=distance_threshold,
        query_blocks=query_blocks,
        reference_rows=int(blocking.reference_rows),
        workers=int(blocking.workers),
        margin=_margin(prepared),
    )


def _prepared(
    weight: float, component: CosineComponent, query_blocks: list[tuple[int, int]]
) -> Any:
    if isinstance(component, DenseCosine):
        sides = [dense_side(component.queries[start:stop]) for start, stop in query_blocks]
        return DenseComponent(weight, component.references, sides)
    standardisation = None
    if isinstance(component, StandardisedSparseCosine):
        standardisation = Standardisation.of(
            np.asarray(component.mean, dtype=np.float64),
            np.asarray(component.standard_deviation, dtype=np.float64),
        )
    matrices = (component.queries, component.references)
    return SparseComponent.prepare(weight, matrices, standardisation, query_blocks)


def _margin(prepared: list[Any]) -> float:
    """How far a first-pass fused distance can lie from the exact one; 0 when all are exact."""
    dense = [component.margin for component in prepared if component.margin > 0.0]
    if not dense:
        return 0.0
    return float(math.fsum(dense) + (4 * len(prepared) + 8) * UNIT_ROUNDOFF)


def _checked_weights(components: Sequence[tuple[float, CosineComponent]]) -> list[float]:
    if len(components) == 0:
        raise ValueError("a fused search needs at least one (weight, component) pair")
    weights: list[float] = []
    for index, pair in enumerate(components):
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise TypeError(f"component {index}: expected a (weight, component) pair, got {pair!r}")
        weight, component = pair
        if not isinstance(component, DenseCosine | SparseCosine | StandardisedSparseCosine):
            raise TypeError(
                f"component {index}: expected a DenseCosine, SparseCosine or "
                f"StandardisedSparseCosine, got {type(component).__name__}"
            )
        if isinstance(weight, bool) or not isinstance(
            weight, int | float | np.integer | np.floating
        ):
            raise TypeError(f"component {index}: the weight must be a number, got {weight!r}")
        value = float(weight)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(
                f"component {index}: the weight must be finite and non-negative, got {weight!r}"
            )
        weights.append(value)
    total = math.fsum(weights)
    if abs(total - 1.0) > WEIGHT_TOLERANCE:
        raise ValueError(
            f"the weights {weights} sum to {total!r}, not to 1 within {WEIGHT_TOLERANCE:g}; "
            "they are used as given and never rescaled"
        )
    return weights


def _checked_k(k: int, n_references: int) -> int:
    if isinstance(k, bool) or not isinstance(k, int | np.integer):
        raise TypeError(f"k must be an integer, got {k!r}")
    if k < 0:
        raise ValueError(f"k must not be negative, got {k}")
    return min(int(k), n_references)


def _checked_sizes(
    components: list[CosineComponent], reference_accessions: Sequence[str]
) -> tuple[int, int]:
    """The numbers of queries and references, the same in every component, each one checked."""
    sizes = [_component_sizes(index, component) for index, component in enumerate(components)]
    if len({n_queries for n_queries, _ in sizes}) != 1:
        raise ValueError(
            "the components hold different numbers of queries "
            f"({[n_queries for n_queries, _ in sizes]}); every component must hold the same queries"
        )
    if len({n_references for _, n_references in sizes}) != 1:
        raise ValueError(
            "the components hold different numbers of references "
            f"({[n_references for _, n_references in sizes]}); "
            "every component must hold the same references"
        )
    n_queries, n_references = sizes[0]
    if len(reference_accessions) != n_references:
        raise ValueError(
            f"{len(reference_accessions):,} reference accessions "
            f"for {n_references:,} reference rows"
        )
    return n_queries, n_references


def _component_sizes(index: int, component: CosineComponent) -> tuple[int, int]:
    """Check one component's shapes and values; return its numbers of queries and references."""
    where = f"component {index} ({type(component).__name__})"
    if isinstance(component, DenseCosine):
        queries = _checked_dense(component.queries, f"{where} queries")
        references = _checked_dense(component.references, f"{where} references")
        if queries.shape[1] != references.shape[1]:
            raise ValueError(
                f"{where}: queries have {queries.shape[1]} dimensions "
                f"and references {references.shape[1]}"
            )
        if queries.shape[1] == 0:
            raise ValueError(f"{where}: the vectors have no dimension")
        return int(queries.shape[0]), int(references.shape[0])
    n_queries, columns = _checked_csr(component.queries, f"{where} queries")
    n_references, reference_columns = _checked_csr(component.references, f"{where} references")
    if columns != reference_columns:
        raise ValueError(
            f"{where}: queries have {columns} columns and references {reference_columns}"
        )
    if isinstance(component, StandardisedSparseCosine):
        _checked_statistics(component, columns, where)
    return n_queries, n_references


def _checked_dense(matrix: Any, where: str) -> np.ndarray:
    if not isinstance(matrix, np.ndarray) or matrix.ndim != 2:
        shape = getattr(matrix, "shape", None)
        raise ValueError(
            f"{where}: expected a 2-D numpy array, got {type(matrix).__name__} of shape {shape}"
        )
    _check_real(matrix.dtype, where)
    step = max(1, _CHECK_CHUNK // max(1, matrix.shape[1]))
    for start in range(0, matrix.shape[0], step):
        if not bool(np.all(np.isfinite(matrix[start : start + step]))):
            raise ValueError(f"{where}: a value is not finite (row {start} onwards)")
    return matrix


def _checked_csr(matrix: Any, where: str) -> tuple[int, int]:
    if not sparse.issparse(matrix) or matrix.format != "csr":
        raise TypeError(
            f"{where}: expected a scipy.sparse CSR array or matrix, got {type(matrix).__name__}"
            " (convert with .tocsr())"
        )
    n_rows, n_columns = (int(size) for size in matrix.shape)
    indptr = np.asarray(matrix.indptr)
    if indptr.shape != (n_rows + 1,) or int(indptr[0]) != 0 or bool(np.any(np.diff(indptr) < 0)):
        raise ValueError(f"{where}: the CSR row pointer is malformed")
    _check_real(matrix.data.dtype, where)
    stored = int(indptr[-1])
    for start in range(0, stored, _CHECK_CHUNK):
        stop = min(start + _CHECK_CHUNK, stored)
        if not bool(np.all(np.isfinite(matrix.data[start:stop]))):
            raise ValueError(f"{where}: a stored value is not finite")
        columns = np.asarray(matrix.indices[start:stop])
        if columns.size and (int(columns.min()) < 0 or int(columns.max()) >= n_columns):
            raise ValueError(f"{where}: a column index lies outside the {n_columns} columns")
    return n_rows, n_columns


def _checked_statistics(component: StandardisedSparseCosine, columns: int, where: str) -> None:
    for name in ("mean", "standard_deviation"):
        values = np.asarray(getattr(component, name))
        if values.shape != (columns,):
            raise ValueError(
                f"{where}: {name} has shape {values.shape}, expected ({columns},), one per column"
            )
        _check_real(values.dtype, f"{where} {name}")
        if not bool(np.all(np.isfinite(values))):
            raise ValueError(f"{where}: {name} holds a value that is not finite")
    if not bool(np.all(np.asarray(component.standard_deviation) > 0)):
        raise ValueError(
            f"{where}: every standard deviation must be positive; a word no population row holds "
            "has no statistics and must not be a column"
        )


def _check_real(dtype: np.dtype, where: str) -> None:
    if dtype.kind not in "fiu":
        raise ValueError(f"{where}: values of dtype {dtype} are not real numbers")
