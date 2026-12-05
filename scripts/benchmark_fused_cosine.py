#!/usr/bin/env python3
"""Time and memory of the exact cosine searches, on synthetic rows at the words' sparsity.

The data, all drawn from one seed:

- words: each reference row draws 100 to 2,000 five-residue words (uniform) from
  the 3,200,000 possible ones, with a skewed frequency (Zipf, exponent 0.3, over a
  random order of the words: the commonest word is held by about 2 % of the rows);
  a row's values are its counts over its draws;
- theme mass: 1 to 10 draws from 32,768 themes (Zipf, exponent 0.8), as shares;
- dense: 768 dimensions, float16, as the platform's embedding pool holds them;
- queries: half are homologues of a random reference (about 80 % of its words, a
  fifth as many new ones, its theme mass, its vector plus noise), half are drawn
  like the references;
- the standardisation: the references are the population. Each word's mean, and
  its standard deviation plus 1e-6, as PROTEA's word statistics store them; a query
  word no reference holds is dropped before the frequencies are taken, as PROTEA's
  population frequencies do.

For each search and worker count it prints the wall time, the peak resident memory
above what the process held when the search started (the kernel's own peak, reset
just before, after the allocator has returned its free pages; the inputs are not
counted), and whether the answer equals the first worker count's. For comparison it
times the ``numpy`` backend of ``search_knn`` on the dense rows alone (the float16
rows converted to float32 inside the timing) and, where its neighbours differ from
the exact search's, decides by distances from correctly rounded sums. For a few
queries it compares the standardised distances with a direct dense float64
computation over all 3,200,000 columns.

    python scripts/benchmark_fused_cosine.py [--queries 2000] [--references 200000]
                                             [--k 30] [--workers 1 4] [--seed 0]
"""

from __future__ import annotations

import argparse
import ctypes
import functools
import gc
import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from protea_method.fused_cosine import (
    Blocking,
    CosineComponent,
    DenseCosine,
    SparseCosine,
    StandardisedSparseCosine,
    search_fused_cosine,
    search_standardised_sparse_cosine,
)
from protea_method.knn_search import search_knn

WORDS = 20**5
THEMES = 32_768
DIMENSION = 768
STANDARD_DEVIATION_OFFSET = 1e-6
ROWS_PER_CHUNK = 5_000

Hits = list[list[tuple[str, float]]]


def _zipf_draws(
    rng: np.random.Generator, size: int, exponent: float, order: np.ndarray
) -> np.ndarray:
    weights = np.arange(1, order.size + 1, dtype=np.float64) ** -exponent
    cumulative = np.cumsum(weights)
    cumulative /= cumulative[-1]
    return np.asarray(order[np.searchsorted(cumulative, rng.random(size))])


def _frequency_rows(
    lengths: np.ndarray, columns: int, draw: Callable[[int], np.ndarray]
) -> sparse.csr_array:
    """Rows of ``lengths[i]`` draws each, as counts over draws; canonical CSR."""
    indices: list[np.ndarray] = []
    data: list[np.ndarray] = []
    per_row = np.zeros(lengths.size, dtype=np.int64)
    for start in range(0, lengths.size, ROWS_PER_CHUNK):
        part = lengths[start : start + ROWS_PER_CHUNK]
        row = np.repeat(np.arange(part.size, dtype=np.int64), part)
        keys, counts = np.unique(row * columns + draw(row.size), return_counts=True)
        row, column = keys // columns, keys % columns
        per_row[start : start + part.size] = np.bincount(row, minlength=part.size)
        indices.append(column.astype(np.int32))
        data.append(counts / part[row])
    indptr = np.zeros(lengths.size + 1, dtype=np.int64)
    np.cumsum(per_row, out=indptr[1:])
    matrix = (np.concatenate(data), np.concatenate(indices), indptr)
    return sparse.csr_array(matrix, shape=(lengths.size, columns))


def _rows_where(
    take_first: np.ndarray, first: sparse.csr_array, second: sparse.csr_array
) -> sparse.csr_array:
    """Row i of ``first`` where ``take_first[i]``, else row i of ``second``."""
    n_rows = take_first.size
    stacked = sparse.csr_array(sparse.vstack([first, second], format="csr"))
    return sparse.csr_array(stacked[np.where(take_first, 0, n_rows) + np.arange(n_rows)])


def _statistics(references: sparse.csr_array) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each word's mean, its standard deviation plus the offset, and its holders."""
    sums, squares = np.zeros(WORDS), np.zeros(WORDS)
    holders = np.zeros(WORDS, dtype=np.int64)
    step = 1 << 24
    for start in range(0, references.nnz, step):
        columns = references.indices[start : start + step]
        values = references.data[start : start + step]
        sums += np.bincount(columns, weights=values, minlength=WORDS)
        squares += np.bincount(columns, weights=values * values, minlength=WORDS)
        holders += np.bincount(columns, minlength=WORDS)
    mean = sums / references.shape[0]
    spread = np.sqrt(np.maximum(squares / references.shape[0] - mean * mean, 0.0))
    return mean, spread + STANDARD_DEVIATION_OFFSET, holders


def _held_frequencies(queries: sparse.csr_array, holders: np.ndarray) -> sparse.csr_array:
    """Words no reference holds dropped, then each row's values summing to 1 again."""
    rows = queries.tocoo()
    held = holders[rows.col] > 0
    kept = sparse.csr_array(
        (rows.data[held], (rows.row[held], rows.col[held])), shape=queries.shape
    )
    kept.sum_duplicates()
    totals = np.asarray(kept.sum(axis=1)).ravel()
    kept.data /= np.repeat(np.where(totals > 0, totals, 1.0), np.diff(kept.indptr))
    return kept


@dataclass
class Bench:
    dense: DenseCosine
    words: StandardisedSparseCosine
    themes: SparseCosine
    accessions: list[str]
    holders: np.ndarray
    homologue: np.ndarray


def build(n_queries: int, n_references: int, seed: int) -> Bench:
    rng = np.random.default_rng(seed)
    word_order, theme_order = rng.permutation(WORDS), rng.permutation(THEMES)

    def words(size: int) -> np.ndarray:
        return _zipf_draws(rng, size, 0.3, word_order)

    def themes(size: int) -> np.ndarray:
        return _zipf_draws(rng, size, 0.8, theme_order)

    reference_words = _frequency_rows(rng.integers(100, 2001, n_references), WORDS, words)
    reference_themes = _frequency_rows(rng.integers(1, 11, n_references), THEMES, themes)
    reference_dense = rng.standard_normal((n_references, DIMENSION), dtype=np.float32)
    mean, standard_deviation, holders = _statistics(reference_words)

    homologue = rng.random(n_queries) < 0.5
    source = rng.integers(0, n_references, n_queries)
    picked = sparse.csr_array(reference_words[source])
    picked.data[rng.random(picked.nnz) >= 0.8] = 0.0
    picked.eliminate_zeros()
    added = _frequency_rows(np.maximum(1, np.diff(picked.indptr) // 4), WORDS, words)
    fresh = _frequency_rows(rng.integers(100, 2001, n_queries), WORDS, words)
    query_words = _rows_where(homologue, sparse.csr_array(picked + 0.25 * added), fresh)
    query_themes = _rows_where(
        homologue,
        sparse.csr_array(reference_themes[source]),
        _frequency_rows(rng.integers(1, 11, n_queries), THEMES, themes),
    )
    noise = rng.standard_normal((n_queries, DIMENSION), dtype=np.float32)
    query_dense = np.where(homologue[:, None], reference_dense[source] + 0.3 * noise, noise)
    return Bench(
        dense=DenseCosine(query_dense.astype(np.float16), reference_dense.astype(np.float16)),
        words=StandardisedSparseCosine(
            _held_frequencies(query_words, holders), reference_words, mean, standard_deviation
        ),
        themes=SparseCosine(query_themes, reference_themes),
        accessions=[f"R{i:07d}" for i in range(n_references)],
        holders=holders,
        homologue=homologue,
    )


def _status_bytes(field: str) -> int:
    with open("/proc/self/status") as status:
        for line in status:
            if line.startswith(f"{field}:"):
                return int(line.split()[1]) * 1024
    return 0


def _settle() -> None:
    """Free what is unreferenced and hand the allocator's free pages back to the system."""
    gc.collect()
    ctypes.CDLL("libc.so.6").malloc_trim(0)


def measured(search: Callable[[], Hits]) -> tuple[Hits, float, int]:
    """The answer, the wall seconds, and the peak resident bytes above the start.

    The kernel's own peak (``VmHWM``) is reset just before the search, after the
    allocator has returned its free pages, so the peak counts what the search
    touched and nothing the process held free from before.
    """
    _settle()
    with open("/proc/self/clear_refs", "w") as clear_refs:
        clear_refs.write("5")
    start_bytes = _status_bytes("VmRSS")
    started = time.perf_counter()
    answer = search()
    seconds = time.perf_counter() - started
    return answer, seconds, _status_bytes("VmHWM") - start_bytes


def _direct_standardised_distances(
    queries: sparse.csr_array,
    references: sparse.csr_array,
    mean: np.ndarray,
    standard_deviation: np.ndarray,
) -> np.ndarray:
    """``1 - cosine`` of the dense ``z = (f - mean) / sd`` over every column, in float64."""
    dots = np.zeros((queries.shape[0], references.shape[0]))
    query_squares, reference_squares = np.zeros(queries.shape[0]), np.zeros(references.shape[0])
    step = 1 << 17
    for start in range(0, WORDS, step):
        columns = slice(start, min(start + step, WORDS))
        centre, scale = mean[columns], standard_deviation[columns]
        z_queries = (queries[:, columns].toarray() - centre) / scale
        z_references = (references[:, columns].toarray() - centre) / scale
        dots += z_queries @ z_references.T
        query_squares += np.einsum("ij,ij->i", z_queries, z_queries)
        reference_squares += np.einsum("ij,ij->i", z_references, z_references)
    return np.asarray(1.0 - dots / np.sqrt(np.outer(query_squares, reference_squares)))


def _precise_dense_distances(dense: DenseCosine, query: int, positions: list[int]) -> list[float]:
    """``1 - cosine`` from correctly rounded sums: float16 products are exact in float64."""
    q = dense.queries[query].astype(np.float64)
    query_square = math.fsum(q * q)
    out = []
    for position in positions:
        r = dense.references[position].astype(np.float64)
        cosine = math.fsum(q * r) / math.sqrt(math.fsum(r * r) * query_square)
        out.append(1.0 - cosine)
    return out


def disagreements(bench: Bench, exact: Hits, other: Hits) -> dict[str, object]:
    """Where another search's dense neighbours differ, the correctly rounded distances decide.

    For each query whose two lists differ, every reference in either list gets its
    distance from correctly rounded sums. Reports whether the exact search's list is
    the k nearest by those distances, and the largest gap between the two lists'
    distances at the same rank (how far apart the references it swaps lie).
    """
    differing = [
        q
        for q, (mine, theirs) in enumerate(zip(exact, other, strict=True))
        if [a for a, _ in mine] != [a for a, _ in theirs]
    ]
    exact_is_right, largest_gap = True, 0.0
    for q in differing:
        positions = sorted({int(a[1:]) for a, _ in exact[q] + other[q]})
        precise = dict(
            zip(positions, _precise_dense_distances(bench.dense, q, positions), strict=True)
        )
        mine = [precise[int(a[1:])] for a, _ in exact[q]]
        theirs = [precise[int(a[1:])] for a, _ in other[q]]
        best = sorted(precise.values())[: len(mine)]
        exact_is_right &= all(abs(m - b) <= 1e-15 for m, b in zip(mine, best, strict=True))
        largest_gap = max(largest_gap, *(abs(m - t) for m, t in zip(mine, theirs, strict=True)))
    return {
        "queries_that_differ": len(differing),
        "exact_search_is_the_k_nearest_by_correctly_rounded_distances": exact_is_right,
        "largest_distance_gap_at_one_rank": largest_gap,
    }


def full_width_agreement(bench: Bench, word_hits: Hits, seed: int) -> dict[str, object]:
    """For four queries, the search's standardised distances against the direct computation.

    The references are each query's nearest (from the full search) and 50 drawn at
    random. A small search over just those rows must give the full search's
    distances exactly: a pair's distance does not depend on the other rows.
    """
    rng = np.random.default_rng(seed + 1)
    queries = np.concatenate(
        [np.flatnonzero(bench.homologue)[:2], np.flatnonzero(~bench.homologue)[:2]]
    )
    nearest = {int(accession[1:]) for q in queries for accession, _ in word_hits[q]}
    drawn = set(rng.choice(len(bench.accessions), 50, replace=False).tolist())
    positions = np.array(sorted(nearest | drawn))
    words = bench.words
    query_rows = sparse.csr_array(words.queries[queries])
    reference_rows = sparse.csr_array(words.references[positions])
    small = StandardisedSparseCosine(
        query_rows, reference_rows, words.mean, words.standard_deviation
    )
    accessions = [bench.accessions[p] for p in positions]
    got = search_standardised_sparse_cosine(small, accessions, len(accessions))
    direct = _direct_standardised_distances(
        query_rows, reference_rows, words.mean, words.standard_deviation
    )
    column = {accession: i for i, accession in enumerate(accessions)}
    largest = max(
        abs(distance - direct[row, column[accession]])
        for row, hits in enumerate(got)
        for accession, distance in hits
    )
    same = all(
        dict(got[row])[accession] == distance
        for row, q in enumerate(queries)
        for accession, distance in word_hits[q]
    )
    return {
        "queries": len(queries),
        "references": len(positions),
        "largest_distance_difference": largest,
        "same_distances_as_the_full_search": same,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--queries", type=int, default=2_000)
    parser.add_argument("--references", type=int, default=200_000)
    parser.add_argument("--k", type=int, default=30)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    started = time.perf_counter()
    bench = build(args.queries, args.references, args.seed)
    query_words, reference_words = bench.words.queries, bench.words.references
    held_by_queries = np.bincount(query_words.indices, minlength=WORDS)
    shapes = {
        "queries": args.queries,
        "references": args.references,
        "k": args.k,
        "word_columns": WORDS,
        "word_values_per_reference": round(reference_words.nnz / args.references, 1),
        "word_values_per_query": round(query_words.nnz / args.queries, 1),
        "rows_holding_the_commonest_word": int(bench.holders.max()),
        "query_reference_pairs_sharing_a_word": int(held_by_queries @ bench.holders),
        "theme_columns": THEMES,
        "theme_values_per_reference": round(bench.themes.references.nnz / args.references, 2),
        "dense": f"{DIMENSION} dimensions, float16",
        "resident_megabytes_after_building": round(_status_bytes("VmRSS") / 2**20),
        "build_seconds": round(time.perf_counter() - started, 1),
    }
    print(json.dumps({"shapes": shapes}), flush=True)
    runs: list[tuple[str, list[tuple[float, CosineComponent]]]] = [
        ("words", [(1.0, bench.words)]),
        ("themes", [(1.0, bench.themes)]),
        ("dense", [(1.0, bench.dense)]),
        (
            "fused 0.5 dense + 0.3 words + 0.2 themes",
            [(0.5, bench.dense), (0.3, bench.words), (0.2, bench.themes)],
        ),
    ]
    first: dict[str, Hits] = {}
    for name, components in runs:
        for workers in args.workers:
            search = functools.partial(
                search_fused_cosine,
                components,
                bench.accessions,
                args.k,
                blocking=Blocking(workers=workers),
            )
            hits, seconds, peak = measured(search)
            first.setdefault(name, hits)
            print(
                json.dumps(
                    {
                        "search": name,
                        "workers": workers,
                        "seconds": round(seconds, 1),
                        "peak_megabytes_above_the_inputs": round(peak / 2**20),
                        "same_answer_as_the_first_worker_count": hits == first[name],
                    }
                ),
                flush=True,
            )
    dense = bench.dense
    hits, seconds, peak = measured(
        lambda: search_knn(
            dense.queries.astype(np.float32),
            dense.references.astype(np.float32),
            bench.accessions,
            args.k,
            backend="numpy",
        )
    )
    print(
        json.dumps(
            {
                "search": "dense, search_knn numpy backend",
                "seconds": round(seconds, 1),
                "peak_megabytes_above_the_inputs": round(peak / 2**20),
                "where_it_differs_from_the_exact_dense_search": disagreements(
                    bench, first["dense"], hits
                ),
            }
        ),
        flush=True,
    )
    print(json.dumps({"full_width_check": full_width_agreement(bench, first["words"], args.seed)}))


if __name__ == "__main__":
    main()
