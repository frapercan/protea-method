"""The k nearest references by fused cosine distance, a block of references at a time.

For each block of references and each block of queries, every component's cosines
are summed with their weights in the order the components were given, and the
distance is ``1 - fused similarity``. Only the references that can still enter a
query's k nearest are kept from a block (its shortlist), selected by distance and
then by reference position, and merged into the running k nearest.

THE SHORTLIST. ``limit`` is the k-th distance of the query's running k nearest
(infinite until it has k), lowered to ``distance_threshold`` when one is set. A
reference whose distance is above the limit cannot be among the k nearest, or not
within the threshold. When the block holds more than k references within the limit,
the limit is also lowered to the block's own k-th distance. With dense components,
the block's distances are a first pass within :attr:`SearchPlan.margin` of the
exact ones (:mod:`protea_method._cosine_components`), so every limit is widened by
the margin (by twice the margin for the block's own k-th, which is itself a first-
pass value) and rounded up, and the shortlisted distances are computed again in a
fixed order before anything is selected. Every reference the exact distances would
keep is in the shortlist, so the neighbours, their order and their distances are the
exact ones whatever the blocks, the workers, or the order the blocks finish in.

THE WORKERS. ``workers`` blocks of references are searched at once in threads (numpy
and BLAS release the interpreter lock in their loops). At most that many blocks are
in flight, and their results are merged in block order. A block reads the running
limits as they stand when it starts; any of them is a valid limit, so the answer
does not depend on the timing.
"""

from __future__ import annotations

import collections
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np

__all__ = ["BlockTop", "SearchPlan", "search_blocks"]


@dataclass(frozen=True)
class SearchPlan:
    """One search: its prepared components, sizes, blocks, workers and margin.

    Each component (:mod:`protea_method._cosine_components`) has a ``weight``, a
    ``margin`` (zero when its cosines are exact as computed), ``reference_block``,
    ``cosines`` and, when its margin is positive, ``exact_pairs``. ``margin`` is the
    bound on how far a first-pass fused distance lies from the exact one.
    """

    components: list[Any]
    n_references: int
    k: int
    distance_threshold: float | None
    query_blocks: list[tuple[int, int]]
    reference_rows: int
    workers: int
    margin: float = field(default=0.0)


class BlockTop(NamedTuple):
    """A block's k nearest, per query: its queries, the ranks, distances and reference positions."""

    queries: np.ndarray
    ranks: np.ndarray
    distances: np.ndarray
    positions: np.ndarray


class _Running:
    """Every query's k nearest so far, sorted by distance then position; padded with infinity."""

    def __init__(self, n_queries: int, k: int, n_references: int) -> None:
        self.k = k
        self.sentinel = n_references
        self.distances = np.full((n_queries, k), np.inf)
        self.positions = np.full((n_queries, k), n_references, dtype=np.int64)
        self.limits = np.full(n_queries, np.inf)

    def merge(self, top: BlockTop) -> None:
        if top.queries.size == 0:
            return
        rows, slot = np.unique(top.queries, return_inverse=True)
        block_distances = np.full((rows.size, self.k), np.inf)
        block_positions = np.full((rows.size, self.k), self.sentinel, dtype=np.int64)
        block_distances[slot, top.ranks] = top.distances
        block_positions[slot, top.ranks] = top.positions
        distances = np.concatenate([self.distances[rows], block_distances], axis=1)
        positions = np.concatenate([self.positions[rows], block_positions], axis=1)
        order = np.lexsort((positions, distances), axis=1)[:, : self.k]
        self.distances[rows] = np.take_along_axis(distances, order, axis=1)
        self.positions[rows] = np.take_along_axis(positions, order, axis=1)
        # Published as a new array, so a block that read the old one keeps a whole one.
        self.limits = self.distances[:, -1].copy()

    def hits(
        self, accessions: list[str], distance_threshold: float | None
    ) -> list[list[tuple[str, float]]]:
        out: list[list[tuple[str, float]]] = []
        for distances, positions in zip(self.distances, self.positions, strict=True):
            keep = positions < self.sentinel
            if distance_threshold is not None:
                keep &= distances <= distance_threshold
            out.append(
                [
                    (accessions[int(p)], float(d))
                    for p, d in zip(positions[keep], distances[keep], strict=True)
                ]
            )
        return out


def _rounded_up(values: np.ndarray) -> np.ndarray:
    return np.asarray(np.nextafter(values, np.inf))


def _bounds(plan: SearchPlan, limits: np.ndarray) -> np.ndarray:
    """Each query's shortlist bound: its running limit or the threshold, widened by the margin."""
    bound = (
        limits if plan.distance_threshold is None else np.minimum(limits, plan.distance_threshold)
    )
    if plan.margin > 0.0:
        bound = _rounded_up(bound + plan.margin)
    return np.asarray(bound, dtype=np.float64)


def _shortlist(
    distances: np.ndarray, bound: np.ndarray, plan: SearchPlan
) -> tuple[np.ndarray, np.ndarray]:
    """The (reference, query) pairs of a block within each query's bound.

    ``distances`` is references x queries. A query with more than k references
    within its bound has its bound lowered to the block's own k-th distance, widened
    by twice the margin when the distances are a first pass.
    """
    within = distances <= bound[None, :]
    crowded = np.flatnonzero(np.count_nonzero(within, axis=0) > plan.k)
    if crowded.size:
        sub = distances[:, crowded]
        kth = np.partition(sub, plan.k - 1, axis=0)[plan.k - 1]
        if plan.margin > 0.0:
            kth = _rounded_up(kth + 2.0 * plan.margin)
        within[:, crowded] = sub <= np.minimum(bound[crowded], kth)[None, :]
    ref_rows, query_rows = np.nonzero(within)
    return ref_rows, query_rows


def _fused_distances(plan: SearchPlan, cosines: list[np.ndarray]) -> np.ndarray:
    """``1 - sum_i weight_i * cosine_i``, the components summed in their given order."""
    fused = cosines[0] * plan.components[0].weight
    for component, cosine in zip(plan.components[1:], cosines[1:], strict=True):
        fused += cosine * component.weight
    return np.asarray(np.subtract(1.0, fused, out=fused))


def _exact_distances(
    plan: SearchPlan,
    blocks: list[Any],
    cosines: list[np.ndarray],
    query_block: int,
    pairs: tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    """The shortlisted distances as :func:`_fused_distances` sums them, dense cosines exact."""
    fused: np.ndarray | None = None
    for component, block, cosine in zip(plan.components, blocks, cosines, strict=True):
        if component.margin > 0.0:
            values = component.exact_pairs(block, query_block, pairs)
        else:
            values = cosine[pairs]
        term = values * component.weight
        fused = term if fused is None else fused + term
    assert fused is not None  # a plan has at least one component
    return np.asarray(1.0 - fused)


def _select(distances: np.ndarray, positions: np.ndarray, queries: np.ndarray, k: int) -> BlockTop:
    """Each query's k nearest among some pairs, by distance and then by reference position."""
    order = np.lexsort((positions, distances, queries))
    grouped = queries[order]
    ranks = np.arange(grouped.size) - np.searchsorted(grouped, grouped, side="left")
    kept = order[ranks < k]
    return BlockTop(queries[kept], ranks[ranks < k], distances[kept], positions[kept])


def _query_block_top(
    plan: SearchPlan, blocks: list[Any], query_block: int, start: int, limits: np.ndarray
) -> BlockTop:
    first, last = plan.query_blocks[query_block]
    cosines = [c.cosines(b, query_block) for c, b in zip(plan.components, blocks, strict=True)]
    distances = _fused_distances(plan, cosines)
    pairs = _shortlist(distances, _bounds(plan, limits[first:last]), plan)
    if plan.margin > 0.0:
        exact = _exact_distances(plan, blocks, cosines, query_block, pairs)
    else:
        exact = distances[pairs]
    ref_rows, query_rows = pairs
    return _select(
        exact, ref_rows.astype(np.int64) + start, query_rows.astype(np.int64) + first, plan.k
    )


def _block(plan: SearchPlan, start: int, running: _Running) -> BlockTop:
    """One block of references against every query block."""
    limits = running.limits
    stop = min(start + plan.reference_rows, plan.n_references)
    blocks = [component.reference_block(start, stop) for component in plan.components]
    tops = [_query_block_top(plan, blocks, q, start, limits) for q in range(len(plan.query_blocks))]
    return BlockTop(*(np.concatenate(parts) for parts in zip(*tops, strict=True)))


def search_blocks(
    plan: SearchPlan, accessions: list[str], n_queries: int
) -> list[list[tuple[str, float]]]:
    """Every query's k nearest references, as ``(accession, distance)`` lists."""
    running = _Running(n_queries, plan.k, plan.n_references)
    starts = range(0, plan.n_references, plan.reference_rows)
    if plan.workers == 1:
        for start in starts:
            running.merge(_block(plan, start, running))
        return running.hits(accessions, plan.distance_threshold)
    pending: collections.deque[Future[BlockTop]] = collections.deque()
    with ThreadPoolExecutor(max_workers=plan.workers) as pool:
        try:
            for start in starts:
                pending.append(pool.submit(_block, plan, start, running))
                if len(pending) >= plan.workers:
                    running.merge(pending.popleft().result())
            while pending:
                running.merge(pending.popleft().result())
        except BaseException:
            for future in pending:
                future.cancel()
            raise
    return running.hits(accessions, plan.distance_threshold)
