"""The exact sparse cosines over CSR rows equal a direct dense float64 computation.

The standardised cosine is the cosine of ``z = (f - mean) / sd`` over every column,
computed by the laboratory's expansion from sparse products; the plain cosine is the
cosine of the rows as they are. Both are checked against the dense vectors built
outright, neighbour for neighbour, every distance within 1e-12, and against the
contract every search here keeps: a row storing nothing is a zero vector, equal
distances go by position, the threshold applies after the k nearest are chosen.
A query block's postings hold its own columns alone, so that small blocks over
3,200,000 columns stay small.
"""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest
from exact_cosine_reference import (
    assert_same_neighbours,
    frequency_rows,
    nearest,
    plain_units,
    population_statistics,
    standardised_units,
)
from scipy.sparse import csr_array, csr_matrix

from protea_method._sparse_rows import ColumnPlaces, canonical_rows, postings
from protea_method.fused_cosine import (
    Blocking,
    SparseCosine,
    StandardisedSparseCosine,
    search_sparse_cosine,
    search_standardised_sparse_cosine,
)

COLUMNS = 300
QUERIES = 9
REFERENCES = 160
#: A query and two references that hold no word.
EMPTY_QUERY = 4
EMPTY_REFERENCES = (17, 90)
ACCESSIONS = [f"R{i:03d}" for i in range(REFERENCES)]


@pytest.fixture(scope="module")
def rows() -> tuple[csr_array, csr_array, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    population = frequency_rows(rng, (400, COLUMNS))
    assert np.all(population.toarray().any(axis=0)), "every column is a population word"
    mean, standard_deviation = population_statistics(population)
    queries = frequency_rows(rng, (QUERIES, COLUMNS), empty={EMPTY_QUERY})
    references = frequency_rows(rng, (REFERENCES, COLUMNS), empty=set(EMPTY_REFERENCES))
    return queries, references, mean, standard_deviation


def _standardised(
    rows: tuple[csr_array, csr_array, np.ndarray, np.ndarray],
) -> StandardisedSparseCosine:
    return StandardisedSparseCosine(*rows)


def _standardised_distances(
    rows: tuple[csr_array, csr_array, np.ndarray, np.ndarray],
) -> np.ndarray:
    queries, references, mean, sd = rows
    return np.asarray(
        1.0 - standardised_units(queries, mean, sd) @ standardised_units(references, mean, sd).T
    )


def _plain_distances(queries: csr_array, references: csr_array) -> np.ndarray:
    return np.asarray(1.0 - plain_units(queries) @ plain_units(references).T)


class TestTheStandardisedCosine:
    def test_equals_the_dense_computation(self, rows: tuple) -> None:
        got = search_standardised_sparse_cosine(_standardised(rows), ACCESSIONS, 12)
        assert_same_neighbours(got, nearest(_standardised_distances(rows), ACCESSIONS, 12))

    def test_every_distance_equals_the_dense_computation(self, rows: tuple) -> None:
        got = search_standardised_sparse_cosine(_standardised(rows), ACCESSIONS, REFERENCES)
        expected = _standardised_distances(rows)
        for query, hits in enumerate(got):
            assert len(hits) == REFERENCES
            for accession, distance in hits:
                assert abs(distance - expected[query, ACCESSIONS.index(accession)]) <= 1e-12

    def test_a_query_without_a_word_is_at_distance_one_from_everything(self, rows: tuple) -> None:
        hits = search_standardised_sparse_cosine(_standardised(rows), ACCESSIONS, 5)[EMPTY_QUERY]
        # Every distance is exactly 1, so the first five by position.
        assert hits == [(ACCESSIONS[i], 1.0) for i in range(5)]

    def test_a_reference_without_a_word_is_at_distance_one_from_everything(
        self, rows: tuple
    ) -> None:
        for hits in search_standardised_sparse_cosine(_standardised(rows), ACCESSIONS, REFERENCES):
            distances = dict(hits)
            assert all(distances[ACCESSIONS[i]] == 1.0 for i in EMPTY_REFERENCES)

    def test_a_query_identical_to_a_reference_is_at_distance_zero(self, rows: tuple) -> None:
        queries, references, mean, sd = rows
        copied = csr_array(np.vstack([references[[33]].toarray(), queries.toarray()[1:]]))
        hits = search_standardised_sparse_cosine(
            StandardisedSparseCosine(copied, references, mean, sd), ACCESSIONS, 3
        )
        assert hits[0][0] == ("R033", 0.0)

    def test_k_above_the_references_returns_them_all(self, rows: tuple) -> None:
        got = search_standardised_sparse_cosine(_standardised(rows), ACCESSIONS, 10 * REFERENCES)
        assert all(len(hits) == REFERENCES for hits in got)
        assert_same_neighbours(got, nearest(_standardised_distances(rows), ACCESSIONS, REFERENCES))

    def test_the_threshold_drops_what_lies_above_it(self, rows: tuple) -> None:
        expected = _standardised_distances(rows)
        threshold = float(np.quantile(expected, 0.02))
        got = search_standardised_sparse_cosine(
            _standardised(rows), ACCESSIONS, 20, distance_threshold=threshold
        )
        assert_same_neighbours(got, nearest(expected, ACCESSIONS, 20, threshold))
        assert any(0 < len(hits) < 20 for hits in got)

    def test_k_zero_returns_an_empty_list_per_query(self, rows: tuple) -> None:
        assert (
            search_standardised_sparse_cosine(_standardised(rows), ACCESSIONS, 0) == [[]] * QUERIES
        )


class TestThePlainCosine:
    def test_equals_the_dense_computation(self, rows: tuple) -> None:
        queries, references, _, _ = rows
        got = search_sparse_cosine(SparseCosine(queries, references), ACCESSIONS, 12)
        assert_same_neighbours(got, nearest(_plain_distances(queries, references), ACCESSIONS, 12))

    def test_rows_without_a_value_are_zero_vectors(self, rows: tuple) -> None:
        queries, references, _, _ = rows
        got = search_sparse_cosine(SparseCosine(queries, references), ACCESSIONS, REFERENCES)
        assert got[EMPTY_QUERY] == [(accession, 1.0) for accession in ACCESSIONS]
        for hits in got:
            distances = dict(hits)
            assert all(distances[ACCESSIONS[i]] == 1.0 for i in EMPTY_REFERENCES)

    def test_a_query_identical_to_a_reference_is_at_distance_zero(self, rows: tuple) -> None:
        queries, references, _, _ = rows
        copied = csr_array(np.vstack([references[[50]].toarray(), queries.toarray()[1:]]))
        hits = search_sparse_cosine(SparseCosine(copied, references), ACCESSIONS, 1)
        assert hits[0] == [("R050", 0.0)]

    def test_theme_mass_rows_of_one_to_ten_themes(self) -> None:
        rng = np.random.default_rng(11)
        queries = frequency_rows(rng, (30, 32_768), words=(1, 10))
        references = frequency_rows(rng, (700, 32_768), words=(1, 10))
        accessions = [f"P{i}" for i in range(700)]
        got = search_sparse_cosine(SparseCosine(queries, references), accessions, 25)
        assert_same_neighbours(got, nearest(_plain_distances(queries, references), accessions, 25))


class TestTiesGoByPosition:
    def test_twins_at_distance_zero(self, rows: tuple) -> None:
        queries, references, mean, sd = rows
        dense = references.toarray()
        for twin in (12, 99, 140):
            dense[twin] = dense[61]
        twins = csr_array(dense)
        query = csr_array(np.vstack([dense[[61]], queries.toarray()[1:]]))
        for component in (
            StandardisedSparseCosine(query, twins, mean, sd),
            SparseCosine(query, twins),
        ):
            hits = (
                search_standardised_sparse_cosine(component, ACCESSIONS, 3)
                if isinstance(component, StandardisedSparseCosine)
                else search_sparse_cosine(component, ACCESSIONS, 3)
            )
            assert hits[0] == [("R012", 0.0), ("R061", 0.0), ("R099", 0.0)]

    def test_equal_distances_above_zero(self, rows: tuple) -> None:
        queries, references, mean, sd = rows
        dense = references.toarray()
        dense[[5, 70, 130]] = dense[2]
        twins = csr_array(dense)
        got = search_standardised_sparse_cosine(
            StandardisedSparseCosine(queries, twins, mean, sd), ACCESSIONS, REFERENCES
        )
        for hits in got[:EMPTY_QUERY]:
            order = [a for a, _ in hits]
            places = [order.index(f"R{i:03d}") for i in (2, 5, 70, 130)]
            assert places == sorted(places)
            assert places[-1] - places[0] == 3, "the four copies are adjacent"
            assert len({hits[p][1] for p in places}) == 1, "and at one distance"


class TestTheInputForm:
    def test_a_non_canonical_matrix_gives_the_canonical_answer(self, rows: tuple) -> None:
        queries, references, mean, sd = rows
        expected = search_standardised_sparse_cosine(_standardised(rows), ACCESSIONS, 10)
        coo = references.tocoo()
        rng = np.random.default_rng(3)
        order = rng.permutation(coo.nnz)
        # Every value split in two halves, in a shuffled order, and two stored zeros:
        # one in a row that holds words, one in a row that holds none.
        data = np.concatenate([coo.data[order] / 2, coo.data[order] / 2, [0.0, 0.0]])
        row = np.concatenate([coo.row[order], coo.row[order], [3, EMPTY_REFERENCES[0]]])
        column = np.concatenate([coo.col[order], coo.col[order], [0, 5]])
        indptr = np.concatenate([[0], np.cumsum(np.bincount(row, minlength=REFERENCES))])
        by_row = np.argsort(row, kind="stable")
        messy = csr_array((data[by_row], column[by_row], indptr), shape=references.shape)
        assert not messy.has_canonical_format
        got = search_standardised_sparse_cosine(
            StandardisedSparseCosine(queries, messy, mean, sd), ACCESSIONS, 10
        )
        assert_same_neighbours(got, expected, tolerance=1e-15)

    def test_csr_matrix_and_csr_array_agree(self, rows: tuple) -> None:
        queries, references, mean, sd = rows
        as_matrices = StandardisedSparseCosine(
            csr_matrix(queries), csr_matrix(references), mean, sd
        )
        assert search_standardised_sparse_cosine(as_matrices, ACCESSIONS, 8) == (
            search_standardised_sparse_cosine(_standardised(rows), ACCESSIONS, 8)
        )

    def test_single_precision_values_are_read_exactly(self, rows: tuple) -> None:
        queries, references, mean, sd = rows
        single = StandardisedSparseCosine(
            queries.astype(np.float32), references.astype(np.float32), mean, sd
        )
        widened = StandardisedSparseCosine(
            queries.astype(np.float32).astype(np.float64),
            references.astype(np.float32).astype(np.float64),
            mean,
            sd,
        )
        blocking = Blocking(reference_rows=37)
        assert search_standardised_sparse_cosine(single, ACCESSIONS, 8, blocking=blocking) == (
            search_standardised_sparse_cosine(widened, ACCESSIONS, 8, blocking=blocking)
        )


#: The five-residue words: 20 ** 5 columns.
WORDS = 3_200_000


def _rows_over_the_words(n_rows: int, words: int, seed: int) -> csr_array:
    """``n_rows`` rows of ``words`` distinct words each, out of all :data:`WORDS`."""
    rng = np.random.default_rng(seed)
    columns = np.concatenate(
        [np.sort(rng.choice(WORDS, words, replace=False)) for _ in range(n_rows)]
    )
    values = rng.uniform(0.5, 4.0, n_rows * words)
    return csr_array(
        (values, columns, np.arange(0, n_rows * words + 1, words)), shape=(n_rows, WORDS)
    )


class TestTheQueryBlocksMemory:
    def test_a_blocks_postings_hold_its_own_columns_alone(self) -> None:
        queries = _rows_over_the_words(2, 3, seed=0)
        held = postings(canonical_rows(queries, 0, 2), WORDS, None)
        assert held.columns.tolist() == sorted(set(queries.indices.tolist()))
        arrays = (held.columns, held.starts, held.counts, held.rows, held.values)
        # Six values: a few bytes each. An array per column would be 12.8 MB or more.
        assert sum(array.nbytes for array in arrays) < 1024

    def test_one_row_query_blocks_do_not_each_hold_every_column(self) -> None:
        queries, references = _rows_over_the_words(12, 400, 1), _rows_over_the_words(50, 400, 2)
        component = SparseCosine(queries, references)
        accessions = [f"R{i}" for i in range(50)]
        expected = search_sparse_cosine(component, accessions, 5)
        tracemalloc.start()
        try:
            hits = search_sparse_cosine(component, accessions, 5, blocking=Blocking(query_rows=1))
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert hits == expected
        # The reference block's column map, 4 bytes per column (12.8 MB), and little
        # else; 16 bytes per column for each of the twelve blocks would be 614 MB.
        assert peak < 32 * 2**20

    def test_the_column_map_holds_the_block_it_was_given_last(self) -> None:
        rows = csr_array((np.ones(4), np.array([2, 9, 9, 30]), np.array([0, 2, 4])), shape=(2, 40))
        first = postings(canonical_rows(rows, 0, 1), 40, None)
        second = postings(canonical_rows(rows, 1, 2), 40, None)
        places = ColumnPlaces(40)
        assert places.of(first)[[2, 9, 30]].tolist() == [0, 1, -1]
        assert places.of(second)[[2, 9, 30]].tolist() == [-1, 0, 1]
        assert places.of(first)[[2, 9, 30]].tolist() == [0, 1, -1]
        assert np.count_nonzero(places.of(first) >= 0) == 2
