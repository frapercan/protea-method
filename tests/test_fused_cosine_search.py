"""The fused search sums weighted exact cosines, the same for every block and worker count.

``sum_i w_i cos_i`` is the dot product of the concatenated ``sqrt(w_i)``-scaled unit
vectors, so the fused search is checked against that dense concatenation. Its answer
must not move with the blocks or the workers: a dense component's first pass goes
through BLAS, whose sums change with the block's shape, and only the fixed-order sums
may decide. It refuses what it cannot sum, and it runs through the knn step's flow:
the self-exclusion margin before the search, the drop after it.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from exact_cosine_reference import (
    assert_same_neighbours,
    dense_units,
    frequency_rows,
    nearest,
    plain_units,
    population_statistics,
    standardised_units,
)
from scipy.sparse import csc_array, csr_array

from protea_method._blockwise_search import SearchPlan, _bounds, _shortlist
from protea_method._cosine_components import DenseComponent, dense_side, gamma
from protea_method._knn_step import fused_unified_knn
from protea_method.fused_cosine import (
    Blocking,
    CosineComponent,
    DenseCosine,
    SparseCosine,
    StandardisedSparseCosine,
    search_fused_cosine,
    search_sparse_cosine,
    search_standardised_sparse_cosine,
)
from protea_method.knn_search import search_knn
from protea_method.pipeline import PredictConfig

Weighted = list[tuple[float, CosineComponent]]


def _case(
    seed: int, queries: int, references: int, dimension: int
) -> tuple[Weighted, list[str], np.ndarray]:
    """Three components over the same proteins, and the distances of the scaled concatenation.

    Query 2 is reference 7 in every component, and references 20 and 31 are its
    twins; reference 3 holds no word and query 1 no theme.
    """
    rng = np.random.default_rng(seed)
    dense = rng.standard_normal((queries + references, dimension))
    words = frequency_rows(rng, (queries + references, 120), empty={queries + 3}).toarray()
    themes = frequency_rows(rng, (queries + references, 64), words=(1, 6), empty={1}).toarray()
    for matrix in (dense, words, themes):
        matrix[[2, queries + 20, queries + 31]] = matrix[queries + 7]
    population = frequency_rows(rng, (300, 120))
    assert np.all(population.toarray().any(axis=0)), "every column is a population word"
    mean, sd = population_statistics(population)
    word_rows, theme_rows = csr_array(words), csr_array(themes)
    components: Weighted = [
        (0.5, DenseCosine(dense[:queries], dense[queries:])),
        (0.3, StandardisedSparseCosine(word_rows[:queries], word_rows[queries:], mean, sd)),
        (0.2, SparseCosine(theme_rows[:queries], theme_rows[queries:])),
    ]
    units = np.hstack(
        [
            np.sqrt(0.5) * dense_units(dense),
            np.sqrt(0.3) * standardised_units(word_rows, mean, sd),
            np.sqrt(0.2) * plain_units(theme_rows),
        ]
    )
    accessions = [f"R{i:04d}" for i in range(references)]
    return components, accessions, np.asarray(1.0 - units[:queries] @ units[queries:].T)


@pytest.fixture(scope="module")
def fused() -> tuple[Weighted, list[str], np.ndarray]:
    return _case(1, queries=14, references=400, dimension=32)


class TestTheFusedSimilarity:
    def test_is_the_cosine_of_the_scaled_concatenation(self, fused: tuple) -> None:
        components, accessions, distances = fused
        got = search_fused_cosine(components, accessions, 15)
        assert_same_neighbours(got, nearest(distances, accessions, 15))

    def test_every_distance_is_the_concatenation_distance(self, fused: tuple) -> None:
        components, accessions, distances = fused
        for query, hits in enumerate(search_fused_cosine(components, accessions, len(accessions))):
            assert len(hits) == len(accessions)
            for accession, distance in hits:
                assert abs(distance - distances[query, accessions.index(accession)]) <= 1e-12

    def test_a_weight_of_zero_is_a_component_left_out(self, fused: tuple) -> None:
        components, accessions, _ = fused
        (_, dense), (_, words), (_, themes) = components
        without = [(0.6, dense), (0.4, words)]
        with_zero = [(0.6, dense), (0.4, words), (0.0, themes)]
        assert search_fused_cosine(with_zero, accessions, 9) == search_fused_cosine(
            without, accessions, 9
        )

    def test_identical_in_every_component_is_one_minus_the_weights_sum(self, fused: tuple) -> None:
        components, accessions, _ = fused
        hits = search_fused_cosine(components, accessions, 4)
        # Each cosine is exactly 1, summed with the weights in their order.
        zero = 1.0 - ((0.5 * 1.0 + 0.3 * 1.0) + 0.2 * 1.0)
        assert hits[2][:3] == [("R0007", zero), ("R0020", zero), ("R0031", zero)]
        assert hits[2][3][1] > zero
        for which in range(3):
            # Alone, each cosine is exactly 1. A few themes can repeat by chance, so
            # another reference may tie with the twins there; ties go by position.
            component = [(1.0, components[which][1])]
            alone = search_fused_cosine(component, accessions, len(accessions))[2]
            order = [a for a, _ in alone]
            assert all(dict(alone)[twin] == 0.0 for twin in ("R0007", "R0020", "R0031"))
            assert order.index("R0007") < order.index("R0020") < order.index("R0031")

    def test_a_single_dense_component_ranks_as_the_numpy_backend(self, fused: tuple) -> None:
        components, accessions, _ = fused
        dense = components[0][1]
        assert isinstance(dense, DenseCosine)
        got = search_fused_cosine([(1.0, dense)], accessions, 10)
        exact_path = search_knn(dense.queries, dense.references, accessions, 10, backend="numpy")
        for got_hits, numpy_hits in zip(got, exact_path, strict=True):
            assert [a for a, _ in got_hits] == [a for a, _ in numpy_hits]
            for (_, got_distance), (_, numpy_distance) in zip(got_hits, numpy_hits, strict=True):
                assert got_distance == pytest.approx(numpy_distance, abs=1e-6)


def _without_queries(component: CosineComponent) -> CosineComponent:
    """The component with no query row left, its references and statistics as they were."""
    if isinstance(component, DenseCosine):
        return DenseCosine(component.queries[:0], component.references)
    if isinstance(component, StandardisedSparseCosine):
        return StandardisedSparseCosine(
            component.queries[:0],
            component.references,
            component.mean,
            component.standard_deviation,
        )
    return SparseCosine(component.queries[:0], component.references)


class TestNoQueries:
    """No query row is no list, as :func:`search_knn` answers, for every entry point."""

    @pytest.mark.parametrize("workers", [1, 2])
    @pytest.mark.parametrize("which", [0, 1, 2], ids=["dense", "standardised", "plain"])
    def test_each_component_alone(self, fused: tuple, which: int, workers: int) -> None:
        components, accessions, _ = fused
        alone = [(1.0, _without_queries(components[which][1]))]
        assert search_fused_cosine(alone, accessions, 5, blocking=Blocking(workers=workers)) == []

    @pytest.mark.parametrize("workers", [1, 2])
    def test_fused(self, fused: tuple, workers: int) -> None:
        components, accessions, _ = fused
        none = [(w, _without_queries(c)) for w, c in components]
        assert search_fused_cosine(none, accessions, 5, blocking=Blocking(workers=workers)) == []

    def test_the_sparse_searches(self, fused: tuple) -> None:
        components, accessions, _ = fused
        words, themes = (_without_queries(c) for _, c in components[1:])
        assert isinstance(words, StandardisedSparseCosine)
        assert isinstance(themes, SparseCosine)
        assert search_standardised_sparse_cosine(words, accessions, 5) == []
        assert search_sparse_cosine(themes, accessions, 5) == []

    def test_as_the_numpy_backend(self, fused: tuple) -> None:
        components, accessions, _ = fused
        dense = components[0][1]
        assert isinstance(dense, DenseCosine)
        assert search_knn(dense.queries[:0], dense.references, accessions, 5) == []

    def test_the_knn_step(self, fused: tuple) -> None:
        components, accessions, _ = fused
        neighbours, go_maps = fused_unified_knn(
            query_accessions=[],
            components=[(w, _without_queries(c)) for w, c in components],
            reference_accessions=accessions,
            annotations={a: [{"go_term_id": i}] for i, a in enumerate(accessions)},
            cfg=PredictConfig(k=3, self_exclusion="accession"),
        )
        assert neighbours == {"": []}
        assert go_maps == {"": {}}


BLOCKINGS = [
    Blocking(reference_rows=1, query_rows=64),
    Blocking(reference_rows=7, query_rows=1),
    Blocking(reference_rows=64, query_rows=5, workers=3),
    Blocking(reference_rows=1000, query_rows=3),
    Blocking(reference_rows=4096, query_rows=4096, workers=2),
]


def _row_copied(component: CosineComponent, source: int, target: int) -> CosineComponent:
    """The component with reference ``target`` replaced by a copy of reference ``source``."""
    if isinstance(component, DenseCosine):
        references = component.references.copy()
        references[target] = references[source]
        return DenseCosine(component.queries, references)
    rows = component.references.toarray()
    rows[target] = rows[source]
    if isinstance(component, StandardisedSparseCosine):
        return StandardisedSparseCosine(
            component.queries, csr_array(rows), component.mean, component.standard_deviation
        )
    return SparseCosine(component.queries, csr_array(rows))


@pytest.fixture(scope="module")
def wide() -> tuple[Weighted, list[str], list[list[tuple[str, float]]]]:
    """768 dimensions, which this machine's BLAS sums by block shape; a tie at the k-th place.

    Query 0's eighth neighbour is copied to a later row, the farthest from query 0,
    in every component: the two tie at rank 8, and the earlier row must win it
    whatever the blocks. BLAS can sum the two identical rows differently, so only
    the fixed-order sums can make them tie.
    """
    components, accessions, _ = _case(2, queries=12, references=600, dimension=768)
    everything = search_fused_cosine(components, accessions, len(accessions))[0]
    ranking = [accessions.index(accession) for accession, _ in everything]
    eighth = ranking[7]
    copy = next(row for row in reversed(ranking) if row > eighth)
    components = [(w, _row_copied(c, eighth, copy)) for w, c in components]
    nine = search_fused_cosine(components, accessions, 9)[0]
    assert nine[7] == (accessions[eighth], nine[8][1])
    assert nine[8][0] == accessions[copy]
    return components, accessions, search_fused_cosine(components, accessions, 8)


class TestTheAnswerDoesNotDependOnTheBlocks:
    @pytest.mark.parametrize("blocking", BLOCKINGS, ids=repr)
    def test_fused(self, wide: tuple, blocking: Blocking) -> None:
        components, accessions, expected = wide
        assert search_fused_cosine(components, accessions, 8, blocking=blocking) == expected

    @pytest.mark.parametrize("blocking", BLOCKINGS, ids=repr)
    @pytest.mark.parametrize("which", [0, 1, 2], ids=["dense", "standardised", "plain"])
    def test_each_component_alone(self, wide: tuple, blocking: Blocking, which: int) -> None:
        components, accessions, _ = wide
        alone = [(1.0, components[which][1])]
        assert search_fused_cosine(alone, accessions, 8, blocking=blocking) == (
            search_fused_cosine(alone, accessions, 8)
        )

    @pytest.mark.parametrize("blocking", BLOCKINGS[:3], ids=repr)
    def test_with_a_threshold(self, wide: tuple, blocking: Blocking) -> None:
        components, accessions, expected = wide
        threshold = float(np.median([d for hits in expected for _, d in hits]))
        cut = [[(a, d) for a, d in hits if d <= threshold] for hits in expected]
        got = search_fused_cosine(
            components, accessions, 8, distance_threshold=threshold, blocking=blocking
        )
        assert got == cut

    def test_with_groups_of_a_few_pairs(self, wide: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
        components, accessions, expected = wide
        monkeypatch.setattr("protea_method._sparse_rows.PAIR_BUDGET", 3)
        assert (
            search_fused_cosine(components, accessions, 8, blocking=Blocking(reference_rows=50))
            == expected
        )

    def test_with_dense_pairs_summed_a_few_at_a_time(
        self, wide: tuple, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        components, accessions, expected = wide
        monkeypatch.setattr("protea_method._cosine_components._PAIRS_AT_ONCE", 7)
        assert search_fused_cosine(components, accessions, 8) == expected


class TestTheFirstPassMargin:
    def test_no_first_pass_cosine_lies_outside_it(self) -> None:
        rng = np.random.default_rng(5)
        queries = rng.standard_normal((20, 1280)) * rng.uniform(0.01, 100.0, (20, 1))
        references = rng.standard_normal((900, 1280)) * rng.uniform(0.01, 100.0, (900, 1))
        component = DenseComponent(1.0, references, [dense_side(queries)])
        block = component.reference_block(0, 900)
        first_pass = component.cosines(block, 0)
        pairs = tuple(np.indices(first_pass.shape).reshape(2, -1))
        exact = component.exact_pairs(block, 0, (pairs[0], pairs[1]))
        assert np.max(np.abs(first_pass.ravel() - exact)) <= component.margin
        assert component.margin < 1e-12


def _plan(k: int, margin: float, distance_threshold: float | None = None) -> SearchPlan:
    """A plan for one query and the shortlist alone: no component is read."""
    return SearchPlan(
        components=[],
        n_references=8,
        k=k,
        distance_threshold=distance_threshold,
        query_blocks=[(0, 1)],
        reference_rows=8,
        workers=1,
        margin=margin,
    )


def _shortlisted(plan: SearchPlan, limit: float, first_pass: list[float]) -> list[int]:
    """The references one query keeps, given its running limit and first-pass distances."""
    bound = _bounds(plan, np.array([limit]))
    ref_rows, query_rows = _shortlist(np.array(first_pass)[:, None], bound, plan)
    assert np.all(query_rows == 0)
    return [int(row) for row in ref_rows]


class TestTheShortlistWidening:
    """A first-pass distance lies within ``margin`` of the exact one, so the shortlist widens.

    Against the running limit by one margin: a pair whose exact distance is at the
    limit can read up to ``limit + margin`` in the first pass. Against a crowded
    block's own k-th first-pass distance by two: the exact k-th distance can lie one
    margin above it, and a pair at that exact distance can read one more margin above.
    """

    MARGIN = 1e-10

    def test_one_margin_past_the_running_limit(self) -> None:
        m = self.MARGIN
        plan = _plan(k=3, margin=m)
        kept = _shortlisted(plan, 0.5, [0.5 + 0.9 * m, 0.5 + 1.1 * m, 0.7, 0.5])
        assert kept == [0, 3]

    def test_one_margin_past_the_threshold(self) -> None:
        m = self.MARGIN
        plan = _plan(k=3, margin=m, distance_threshold=0.4)
        kept = _shortlisted(plan, 0.5, [0.4 + 0.9 * m, 0.4 + 1.1 * m, 0.45])
        assert kept == [0]

    def test_two_margins_past_a_crowded_blocks_kth_distance(self) -> None:
        m = self.MARGIN
        plan = _plan(k=2, margin=m)
        first_pass = [0.1, 0.2, 0.2 + 1.9 * m, 0.2 + 2.1 * m, 0.3, 0.9]
        assert _shortlisted(plan, np.inf, first_pass) == [0, 1, 2]

    def test_without_a_margin_the_limits_are_exact(self) -> None:
        plan = _plan(k=2, margin=0.0)
        assert _shortlisted(plan, 0.5, [0.5, np.nextafter(0.5, 1.0), 0.1]) == [0, 2]
        crowded = [0.1, 0.2, np.nextafter(0.2, 1.0), 0.2, 0.9]
        assert _shortlisted(plan, np.inf, crowded) == [0, 1, 3]


class TestRefusals:
    @pytest.mark.parametrize(
        ("weights", "message"),
        [
            ((0.5, 0.3, 0.1), "sum to"),
            ((0.6, 0.3, 0.1 + 2e-9), "sum to"),
            ((1.2, -0.1, -0.1), "non-negative"),
            ((float("nan"), 0.5, 0.5), "finite"),
            ((float("inf"), 0.0, 0.0), "finite"),
        ],
    )
    def test_weights(self, fused: tuple, weights: tuple[float, ...], message: str) -> None:
        components, accessions, _ = fused
        reweighted = [(w, c) for w, (_, c) in zip(weights, components, strict=True)]
        with pytest.raises(ValueError, match=message):
            search_fused_cosine(reweighted, accessions, 5)

    def test_weights_within_the_tolerance_are_used_as_given(self, fused: tuple) -> None:
        components, accessions, _ = fused
        weights = (0.5 + 3e-10, 0.3, 0.2)
        nudged = [(w, c) for w, (_, c) in zip(weights, components, strict=True)]
        hits = search_fused_cosine(nudged, accessions, 4)
        # Each cosine of the twins is exactly 1, summed with the weights in their
        # order. The weights sum to 1 + 3e-10 and are not rescaled, so the twins lie
        # about 3e-10 below zero; rescaled weights would put them at 0.
        twins = 1.0 - ((weights[0] * 1.0 + weights[1] * 1.0) + weights[2] * 1.0)
        assert twins == pytest.approx(-3e-10, rel=1e-6)
        assert hits[2][:3] == [("R0007", twins), ("R0020", twins), ("R0031", twins)]

    def test_no_component(self) -> None:
        with pytest.raises(ValueError, match="at least one"):
            search_fused_cosine([], ["R0"], 1)

    def test_a_component_of_another_kind(self, fused: tuple) -> None:
        _, accessions, _ = fused
        with pytest.raises(
            TypeError, match="DenseCosine, SparseCosine or StandardisedSparseCosine"
        ):
            search_fused_cosine([(1.0, np.zeros((2, 2)))], accessions, 5)  # type: ignore[list-item]

    def test_dense_dimensions_differ(self) -> None:
        component = DenseCosine(np.ones((2, 3)), np.ones((4, 5)))
        with pytest.raises(ValueError, match="3 dimensions and references 5"):
            search_fused_cosine([(1.0, component)], ["a", "b", "c", "d"], 1)

    def test_sparse_columns_differ(self) -> None:
        component = SparseCosine(csr_array((2, 10)), csr_array((4, 11)))
        with pytest.raises(ValueError, match="10 columns and references 11"):
            search_fused_cosine([(1.0, component)], ["a", "b", "c", "d"], 1)

    def test_statistics_of_another_length(self) -> None:
        component = StandardisedSparseCosine(
            csr_array((2, 10)), csr_array((4, 10)), np.zeros(9), np.ones(10)
        )
        with pytest.raises(ValueError, match=r"mean has shape \(9,\), expected \(10,\)"):
            search_fused_cosine([(1.0, component)], ["a", "b", "c", "d"], 1)

    @pytest.mark.parametrize("bad", [0.0, -1.0, float("nan")])
    def test_a_standard_deviation_that_is_not_positive(self, bad: float) -> None:
        deviations = np.ones(10)
        deviations[4] = bad
        component = StandardisedSparseCosine(
            csr_array((2, 10)), csr_array((4, 10)), np.zeros(10), deviations
        )
        with pytest.raises(
            ValueError, match=r"standard_deviation holds a value that is not finite|positive"
        ):
            search_fused_cosine([(1.0, component)], ["a", "b", "c", "d"], 1)

    def test_components_hold_different_queries(self, fused: tuple) -> None:
        components, accessions, _ = fused
        dense = components[0][1]
        assert isinstance(dense, DenseCosine)
        fewer = DenseCosine(dense.queries[:5], dense.references)
        with pytest.raises(ValueError, match="different numbers of queries"):
            search_fused_cosine([(0.5, fewer), components[1], components[2]], accessions, 5)

    def test_components_hold_different_references(self, fused: tuple) -> None:
        components, accessions, _ = fused
        dense = components[0][1]
        assert isinstance(dense, DenseCosine)
        fewer = DenseCosine(dense.queries, dense.references[:-1])
        with pytest.raises(ValueError, match="different numbers of references"):
            search_fused_cosine([(0.5, fewer), components[1], components[2]], accessions, 5)

    def test_accessions_of_another_length(self, fused: tuple) -> None:
        components, accessions, _ = fused
        with pytest.raises(ValueError, match="399 reference accessions for 400 reference rows"):
            search_fused_cosine(components, accessions[:-1], 5)

    def test_a_sparse_input_that_is_not_csr(self) -> None:
        component = SparseCosine(csr_array((2, 10)), csc_array((4, 10)))
        with pytest.raises(TypeError, match="CSR"):
            search_fused_cosine([(1.0, component)], ["a", "b", "c", "d"], 1)

    def test_a_value_that_is_not_finite(self) -> None:
        references = np.ones((4, 3))
        references[2, 1] = np.inf
        with pytest.raises(ValueError, match="not finite"):
            search_fused_cosine(
                [(1.0, DenseCosine(np.ones((2, 3)), references))], ["a", "b", "c", "d"], 1
            )
        rows = csr_array(np.eye(4, 10))
        rows.data[1] = np.nan
        with pytest.raises(ValueError, match="not finite"):
            search_fused_cosine(
                [(1.0, SparseCosine(csr_array((2, 10)), rows))], ["a", "b", "c", "d"], 1
            )

    def test_a_negative_k(self, fused: tuple) -> None:
        components, accessions, _ = fused
        with pytest.raises(ValueError, match="negative"):
            search_fused_cosine(components, accessions, -1)

    @pytest.mark.parametrize("field", ["reference_rows", "query_rows", "workers"])
    def test_a_blocking_that_is_not_positive(self, field: str) -> None:
        with pytest.raises(ValueError, match=f"Blocking.{field} must be a positive integer"):
            Blocking(**{field: 0})

    def test_arguments_of_the_wrong_type(self, fused: tuple) -> None:
        components, accessions, _ = fused
        dense, words, themes = (c for _, c in components)
        with pytest.raises(TypeError, match=r"a \(weight, component\) pair"):
            search_fused_cosine([dense], accessions, 5)
        with pytest.raises(TypeError, match="the weight must be a number"):
            search_fused_cosine([(True, dense)], accessions, 5)
        with pytest.raises(TypeError, match="k must be an integer"):
            search_fused_cosine(components, accessions, 2.5)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="distance_threshold is not a number"):
            search_fused_cosine(components, accessions, 5, distance_threshold=float("nan"))
        with pytest.raises(TypeError, match="expected a SparseCosine"):
            search_sparse_cosine(words, accessions, 5)
        with pytest.raises(TypeError, match="expected a StandardisedSparseCosine"):
            search_standardised_sparse_cosine(themes, accessions, 5)

    @pytest.mark.parametrize(
        ("queries", "message"),
        [
            (np.ones(3), "expected a 2-D numpy array"),
            ([[1.0, 2.0]], "expected a 2-D numpy array"),
            (np.ones((2, 0)), "no dimension"),
            (np.ones((2, 3), dtype=bool), "not real numbers"),
        ],
    )
    def test_dense_inputs_it_cannot_read(self, queries: Any, message: str) -> None:
        references = np.ones((4, np.shape(queries)[-1]))
        component = DenseCosine(queries, references)
        with pytest.raises(ValueError, match=message):
            search_fused_cosine([(1.0, component)], ["a", "b", "c", "d"], 1)

    def test_csr_inputs_it_cannot_read(self) -> None:
        queries = csr_array((2, 10))
        backwards = csr_array(
            (np.ones(3), np.array([0, 1, 2]), np.array([0, 2, 1, 3])), shape=(3, 10)
        )
        outside = csr_array((np.ones(2), np.array([3, 10]), np.array([0, 1, 2])), shape=(2, 10))
        complex_values = csr_array(np.eye(2, 10) * (1 + 1j))
        for references, message in (
            (backwards, "row pointer is malformed"),
            (outside, "column index lies outside the 10 columns"),
            (complex_values, "not real numbers"),
        ):
            component = SparseCosine(queries, references)
            accessions = [f"R{i}" for i in range(references.shape[0])]
            with pytest.raises(ValueError, match=message):
                search_fused_cosine([(1.0, component)], accessions, 1)

    @pytest.mark.parametrize("workers", [1, 3])
    @pytest.mark.parametrize(
        "scale", [1e200, 1e80, 1e-80], ids=["overflows", "too large", "too small"]
    )
    @pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning")
    def test_a_squared_norm_out_of_range(self, workers: int, scale: float) -> None:
        # Each squared norm of 1e80-sized values is finite, but the product of two
        # is not: the denominator would be infinite and the cosine 0.
        references = np.ones((40, 3))
        references[29] = scale
        component = DenseCosine(np.ones((2, 3)), references)
        accessions = [f"R{i}" for i in range(40)]
        with pytest.raises(ValueError, match="too large or too small to compare exactly"):
            search_fused_cosine(
                [(1.0, component)],
                accessions,
                1,
                blocking=Blocking(reference_rows=4, workers=workers),
            )

    def test_values_whose_squares_underflow_are_a_zero_vector(self) -> None:
        references = np.ones((4, 3))
        references[2] = 1e-170
        component = DenseCosine(np.ones((1, 3)), references)
        hits = search_fused_cosine([(1.0, component)], ["a", "b", "c", "d"], 4)
        assert hits[0][-1] == ("c", 1.0)

    def test_no_useful_bound_for_too_many_dimensions(self) -> None:
        with pytest.raises(ValueError, match="no useful float64 error bound"):
            gamma(1 << 52)


class TestTheKnnStep:
    @pytest.fixture
    def step(self, fused: tuple) -> tuple[Weighted, list[str], list[str], dict]:
        components, accessions, _ = fused
        # Query 2 is reference 7 under its own accession, and 20 and 31 are its twins.
        query_accessions = [f"Q{i}" for i in range(14)]
        query_accessions[2] = "R0007"
        annotations = {a: [{"go_term_id": i}] for i, a in enumerate(accessions)}
        return components, accessions, query_accessions, annotations

    def test_the_query_leaves_and_the_depth_stays(self, step: tuple) -> None:
        components, accessions, query_accessions, annotations = step
        cfg = PredictConfig(k=3, self_exclusion="accession")
        neighbours, go_maps = fused_unified_knn(
            query_accessions=query_accessions,
            components=components,
            reference_accessions=accessions,
            annotations=annotations,
            cfg=cfg,
        )
        alone = search_fused_cosine(components, accessions, 4)
        assert [a for a, _ in alone[2][:3]] == ["R0007", "R0020", "R0031"]
        assert neighbours[""][2] == alone[2][1:]
        assert all(len(hits) == 3 for hits in neighbours[""])
        assert set(go_maps[""]) == {a for hits in neighbours[""] for a, _ in hits}

    def test_by_sequence_the_twins_leave_too(self, step: tuple) -> None:
        components, accessions, query_accessions, annotations = step
        keys = {a: a for a in accessions + query_accessions}
        for twin in ("R0007", "R0020", "R0031"):
            keys[twin] = "same sequence"
        cfg = PredictConfig(k=3, exclude_self_neighbour=True, sequence_keys=keys)
        neighbours, _ = fused_unified_knn(
            query_accessions=query_accessions,
            components=components,
            reference_accessions=accessions,
            annotations=annotations,
            cfg=cfg,
            blocking=Blocking(reference_rows=50, workers=2),
        )
        alone = search_fused_cosine(components, accessions, 6)
        assert (
            neighbours[""][2]
            == [h for h in alone[2] if h[0] not in {"R0007", "R0020", "R0031"}][:3]
        )
        assert all(len(hits) == 3 for hits in neighbours[""])

    def test_without_an_exclusion_it_is_the_search(self, step: tuple) -> None:
        components, accessions, query_accessions, annotations = step
        neighbours, _ = fused_unified_knn(
            query_accessions=query_accessions,
            components=components,
            reference_accessions=accessions,
            annotations=annotations,
            cfg=PredictConfig(k=4),
        )
        assert neighbours[""] == search_fused_cosine(components, accessions, 4)

    @pytest.mark.parametrize("change", [-1, 1], ids=["one fewer", "one more"])
    @pytest.mark.parametrize(
        "cfg",
        [PredictConfig(k=4), PredictConfig(k=4, self_exclusion="accession")],
        ids=["no exclusion", "by accession"],
    )
    def test_accessions_that_do_not_match_the_query_rows_are_refused(
        self, step: tuple, change: int, cfg: PredictConfig
    ) -> None:
        components, accessions, query_accessions, annotations = step
        moved = query_accessions[:change] if change < 0 else [*query_accessions, "Q14"]
        with pytest.raises(RuntimeError, match=f"14 result rows for {14 + change} queries"):
            fused_unified_knn(
                query_accessions=moved,
                components=components,
                reference_accessions=accessions,
                annotations=annotations,
                cfg=cfg,
            )

    def test_another_metric_is_refused(self, step: tuple) -> None:
        components, accessions, query_accessions, annotations = step
        with pytest.raises(ValueError, match="cosine"):
            fused_unified_knn(
                query_accessions=query_accessions,
                components=components,
                reference_accessions=accessions,
                annotations=annotations,
                cfg=PredictConfig(k=4, metric="l2"),
            )
