"""``predict_from_neighbours``: predict's steps after the retrieval, as a public entry.

A caller whose neighbours come from another search (PROTEA's exact cosine paths,
the method runtime image) used to reach those steps through two private names,
``_build_row_context`` and ``_accumulate_votes``. A private name can change its
meaning in any release, so the steps are public now, and ``predict`` runs through
them. Four things are pinned here:

- ``predict`` emits the rows it emitted before the split, to the bit, on every
  configuration of the existing fixtures (the released orchestration is kept
  below, verbatim, as the reference);
- the public entry refuses the v6 features by name, and neighbour lists that do
  not have the retrieval's shape;
- on a fused exact search's lists, the public entry gives the rows the two private
  steps gave, to the bit;
- the fused search is public in ``fused_cosine``, with its margin and its alignment
  check.
"""

from __future__ import annotations

import importlib.metadata
import math
import re
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tomllib
from scipy.sparse import csr_array
from test_pipeline import _make_anc_idx, _toy_corpus, _train_aspect_booster

import protea_method
from protea_method import _knn_step, fused_cosine, pipeline
from protea_method._knn_step import Queries, aspect_separated_knn, unified_knn
from protea_method.feature_enricher import enrich_v6_features
from protea_method.fused_cosine import DenseCosine, SparseCosine, fused_unified_knn
from protea_method.pipeline import (
    PredictConfig,
    PredictDiagnostics,
    _accumulate_votes,
    _build_row_context,
    _score_per_aspect,
    _score_single,
    _validate_aspect_boosters,
    predict,
    predict_from_neighbours,
)

GO_ID_MAP = {1: "GO:0000001", 2: "GO:0000002", 3: "GO:0000003"}
GO_ASPECT_MAP = {1: "F", 2: "P", 3: "C"}
REPOSITORY = Path(__file__).resolve().parents[1]


def _as_released(**kwargs: Any) -> tuple[list[dict[str, Any]], PredictDiagnostics]:
    """``predict``'s body as the previous develop head, 4d47a66e, ran it
    (src/protea_method/pipeline.py), kept verbatim apart from returning the
    diagnostics always.

    The reference the split is measured against: the same retrieval, row context,
    votes, v6 features, boosters and diagnostics, in the order that head ran them.
    """
    query_accessions = kwargs["query_accessions"]
    query_embeddings = kwargs["query_embeddings"]
    reference_accessions = kwargs["reference_accessions"]
    reference_embeddings = kwargs["reference_embeddings"]
    annotations = kwargs["annotations"]
    go_id_map = kwargs["go_id_map"]
    go_aspect_map = kwargs["go_aspect_map"]
    pair_features = kwargs.get("pair_features")
    booster = kwargs.get("booster")
    boosters_by_aspect = kwargs.get("boosters_by_aspect")
    reranker_feature_cols = kwargs.get("reranker_feature_cols")
    cfg = kwargs.get("config") or PredictConfig()

    if boosters_by_aspect:
        _validate_aspect_boosters(boosters_by_aspect)

    empty_diag = PredictDiagnostics(neighbors_by_aspect={}, go_map_by_aspect={})
    if not query_accessions or query_embeddings.size == 0:
        return [], empty_diag
    if reference_embeddings.size == 0:
        return [], empty_diag

    if cfg.aspect_separated:
        neighbors_by_aspect, go_map_by_aspect = aspect_separated_knn(
            queries=Queries(query_accessions, query_embeddings),
            reference_accessions=reference_accessions,
            reference_embeddings=reference_embeddings,
            annotations=annotations,
            go_aspect_map=go_aspect_map,
            cfg=cfg,
        )
    else:
        neighbors_by_aspect, go_map_by_aspect = unified_knn(
            queries=Queries(query_accessions, query_embeddings),
            reference_accessions=reference_accessions,
            reference_embeddings=reference_embeddings,
            annotations=annotations,
            cfg=cfg,
        )

    row_ctx = _build_row_context(
        cfg=cfg,
        annotations=annotations,
        go_id_map=go_id_map,
        go_aspect_map=go_aspect_map,
        pair_features=pair_features,
    )
    predictions = _accumulate_votes(
        query_accessions=query_accessions,
        neighbors_by_aspect=neighbors_by_aspect,
        annotations=annotations,
        ctx=row_ctx,
        aspect_separated=cfg.aspect_separated,
    )

    if cfg.compute_v6_features and predictions:
        enrich_v6_features(
            predictions,
            go_id_map=go_id_map,
            go_aspect_map=go_aspect_map,
            valid_accessions=query_accessions,
            query_embeddings=query_embeddings,
            neighbors_by_aspect=neighbors_by_aspect,
            go_map_by_aspect=go_map_by_aspect,
            pair_features=pair_features or {},
            pca_state=kwargs.get("pca_state"),
            compute_taxonomy=cfg.compute_taxonomy,
            anc_idx=kwargs.get("anc_idx"),
        )

    if predictions:
        if boosters_by_aspect:
            _score_per_aspect(predictions, boosters_by_aspect, reranker_feature_cols)
        elif booster is not None:
            _score_single(predictions, booster, reranker_feature_cols)

    return predictions, PredictDiagnostics(
        neighbors_by_aspect=neighbors_by_aspect,
        go_map_by_aspect=go_map_by_aspect,
        pair_feature_misses=frozenset(row_ctx.pair_feature_misses),
    )


def _bits(value: Any) -> Any:
    """A value as its type and exact bits: floats by their IEEE 754 bytes, containers
    element by element, so two rows compare equal only when they are the same to the bit."""
    if isinstance(value, np.generic):
        return (type(value).__name__, value.tobytes())
    if isinstance(value, float):
        return ("float", struct.pack("<d", value))
    if isinstance(value, dict):
        return ("dict", tuple((k, _bits(v)) for k, v in value.items()))
    if isinstance(value, list | tuple):
        return (type(value).__name__, tuple(_bits(v) for v in value))
    if isinstance(value, np.ndarray):
        return ("ndarray", str(value.dtype), value.shape, value.tobytes())
    return (type(value).__name__, value)


def _assert_identical_rows(got: list[dict[str, Any]], expected: list[dict[str, Any]]) -> None:
    """Same rows, in the same order, with the same keys in the same order, to the bit."""
    assert len(got) == len(expected)
    assert got, "the fixture must emit rows, or the comparison proves nothing"
    for row, reference in zip(got, expected, strict=True):
        assert list(row) == list(reference)
        assert _bits(row) == _bits(reference)


def _pair_features(queries: list[str], references: list[str]) -> dict[tuple[str, str], dict[str, Any]]:
    """Pair features for every pair but the last query's, so the misses are not empty."""
    return {
        (q, r): {"identity_nw": 0.25 + 0.01 * i, "length_query": 100, "taxonomic_distance": i}
        for i, (q, r) in enumerate((q, r) for q in queries[:-1] for r in references)
    }


def _with_meta(annotations: dict[str, list[dict[str, object]]]) -> dict[str, list[dict[str, object]]]:
    return {
        ref: [{**ann, "qualifier": "enables", "evidence_code": "IEA"} for ann in anns]
        for ref, anns in annotations.items()
    }


#: Each case is a configuration of the existing fixtures and what it adds to the call.
#: The v6 cases need the Anc2Vec fixture and the booster cases trained boosters; both
#: are built per test, by name.
CASES: dict[str, dict[str, Any]] = {
    "unified": {"config": PredictConfig(k=3, compute_v6_features=False)},
    "unified, the v6 features": {"config": PredictConfig(k=3), "anc_idx": True},
    "unified, every neighbour": {"config": PredictConfig(k=8, compute_v6_features=False)},
    "aspect separated": {
        "config": PredictConfig(
            k=2, aspect_separated=True, compute_v6_features=False, prediction_set_id="set-a"
        ),
    },
    "aspect separated, the v6 features": {
        "config": PredictConfig(k=2, aspect_separated=True),
        "anc_idx": True,
    },
    "pair features and a miss": {
        "config": PredictConfig(k=3, compute_v6_features=False),
        "pair_features": True,
    },
    "a distance threshold": {
        "config": PredictConfig(k=4, compute_v6_features=False, distance_threshold=1.0),
    },
    "a single booster": {"config": PredictConfig(k=3), "anc_idx": True, "booster": True},
    "boosters by aspect": {
        "config": PredictConfig(k=3),
        "anc_idx": True,
        "boosters_by_aspect": True,
    },
    "boosters by aspect over a single one": {
        "config": PredictConfig(k=3, compute_v6_features=False),
        "booster": True,
        "boosters_by_aspect": True,
    },
    "faiss backend": {"config": PredictConfig(k=3, compute_v6_features=False, backend="faiss")},
}


def _call(case: str, tmp_path: Path) -> dict[str, Any]:
    """The keyword arguments of one case, on the toy corpus of test_pipeline."""
    qa, qe, ra, re_, anns = _toy_corpus()
    spec = CASES[case]
    kwargs: dict[str, Any] = {
        "query_accessions": qa,
        "query_embeddings": qe,
        "reference_accessions": ra,
        "reference_embeddings": re_,
        "annotations": _with_meta(anns),
        "go_id_map": GO_ID_MAP,
        "go_aspect_map": GO_ASPECT_MAP,
        "config": spec["config"],
    }
    if spec.get("anc_idx"):
        kwargs["anc_idx"] = _make_anc_idx(tmp_path)
    if spec.get("pair_features"):
        kwargs["pair_features"] = _pair_features(qa, ra)
    if spec.get("booster"):
        kwargs["booster"] = _train_aspect_booster(3)
    if spec.get("boosters_by_aspect"):
        kwargs["boosters_by_aspect"] = {"F": _train_aspect_booster(1), "C": _train_aspect_booster(2)}
    return kwargs


def _fresh(kwargs: dict[str, Any]) -> dict[str, Any]:
    """The same call with its own copies of the embeddings.

    The faiss backend normalises float32 embeddings in place (``np.ascontiguousarray``
    returns the caller's array, then ``faiss.normalize_L2``), so a second call on the
    same arrays would search different inputs.
    """
    return {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in kwargs.items()}


class TestPredictEmitsThePreviousRows:
    @pytest.mark.parametrize("case", sorted(CASES))
    def test_rows_and_diagnostics_are_identical_to_the_bit(self, case: str, tmp_path: Path) -> None:
        kwargs = _call(case, tmp_path)
        expected_rows, expected_diag = _as_released(**_fresh(kwargs))
        rows, diag = predict(**_fresh(kwargs), return_diagnostics=True)
        _assert_identical_rows(rows, expected_rows)
        assert _bits(diag.neighbors_by_aspect) == _bits(expected_diag.neighbors_by_aspect)
        assert diag.go_map_by_aspect == expected_diag.go_map_by_aspect
        assert diag.pair_feature_misses == expected_diag.pair_feature_misses

    def test_the_plain_call_returns_the_same_rows(self, tmp_path: Path) -> None:
        kwargs = _call("boosters by aspect", tmp_path)
        _assert_identical_rows(predict(**kwargs), _as_released(**kwargs)[0])

    def test_the_self_exclusion_by_sequence_is_unchanged(self) -> None:
        """Queries that are references, with a twin, under the by-sequence rule."""
        _, _, ra, re_, anns = _toy_corpus()
        keys = {a: a for a in ra}
        keys["R05"] = keys["R00"]
        kwargs: dict[str, Any] = {
            "query_accessions": ["R00", "R03"],
            "query_embeddings": re_[[0, 3]],
            "reference_accessions": ra,
            "reference_embeddings": re_,
            "annotations": anns,
            "go_id_map": GO_ID_MAP,
            "go_aspect_map": GO_ASPECT_MAP,
            "config": PredictConfig(
                k=3, compute_v6_features=False, exclude_self_neighbour=True, sequence_keys=keys
            ),
        }
        rows = predict(**kwargs)
        _assert_identical_rows(rows, _as_released(**kwargs)[0])
        own = [r for r in rows if r["protein_accession"] == "R00"]
        assert own
        assert not any({"R00", "R05"} & set(r["donor_accessions"]) for r in own)

    def test_the_v6_features_reach_the_rows(self, tmp_path: Path) -> None:
        """The case list's v6 cases do run the v6 step: their rows carry its columns."""
        rows = predict(**_call("unified, the v6 features", tmp_path))
        assert all("anc2vec_neighbor_cos" in r for r in rows)


def _searched(cfg: PredictConfig) -> tuple[list[str], dict[str, Any], dict[str, Any]]:
    """The fused search's lists on the toy corpus: dense and plain sparse components,
    with two queries that are references (R00 and R04), the rest new."""
    qa, qe, ra, re_, anns = _toy_corpus()
    queries = ["R00", *qa, "R04"]
    dense_queries = np.vstack([re_[[0]], qe, re_[[4]]]).astype(np.float64)
    themes = np.abs(np.vstack([dense_queries, re_])).round(1)
    theme_rows = csr_array(themes)
    components: list[tuple[float, fused_cosine.CosineComponent]] = [
        (0.75, DenseCosine(dense_queries, re_.astype(np.float64))),
        (0.25, SparseCosine(theme_rows[: len(queries)], theme_rows[len(queries) :])),
    ]
    neighbours, go_maps = fused_unified_knn(
        query_accessions=queries,
        components=components,
        reference_accessions=ra,
        annotations=anns,
        cfg=cfg,
    )
    return queries, neighbours, go_maps


def _fused_config(**overrides: Any) -> PredictConfig:
    fields: dict[str, Any] = {"k": 3, "compute_v6_features": False, "self_exclusion": "accession"}
    fields.update(overrides)
    return PredictConfig(**fields)


class TestOnAFusedSearchsLists:
    def test_the_rows_are_the_private_steps_rows_to_the_bit(self) -> None:
        """What PROTEA's exact cosine paths run today, through the public entry."""
        cfg = _fused_config(prediction_set_id="set-f")
        queries, neighbours, go_maps = _searched(cfg)
        anns = _with_meta(_toy_corpus()[4])
        pair_features = _pair_features(queries, _toy_corpus()[2])
        context = _build_row_context(
            cfg=cfg,
            annotations=anns,
            go_id_map=GO_ID_MAP,
            go_aspect_map=GO_ASPECT_MAP,
            pair_features=pair_features,
        )
        expected = _accumulate_votes(
            query_accessions=queries,
            neighbors_by_aspect=neighbours,
            annotations=anns,
            ctx=context,
            aspect_separated=False,
        )
        rows, diag = predict_from_neighbours(
            query_accessions=queries,
            neighbors_by_aspect=neighbours,
            go_map_by_aspect=go_maps,
            annotations=anns,
            go_id_map=GO_ID_MAP,
            go_aspect_map=GO_ASPECT_MAP,
            config=cfg,
            pair_features=pair_features,
            return_diagnostics=True,
        )
        _assert_identical_rows(rows, expected)
        assert diag.neighbors_by_aspect is neighbours
        assert diag.go_map_by_aspect is go_maps
        assert diag.pair_feature_misses == frozenset(context.pair_feature_misses)
        assert diag.pair_feature_misses, "one pair was left out of the features"

    def test_the_search_dropped_the_query_and_kept_the_depth(self) -> None:
        queries, neighbours, go_maps = _searched(_fused_config())
        rows = predict_from_neighbours(
            query_accessions=queries,
            neighbors_by_aspect=neighbours,
            go_map_by_aspect=go_maps,
            annotations=_toy_corpus()[4],
            go_id_map=GO_ID_MAP,
            go_aspect_map=GO_ASPECT_MAP,
            config=_fused_config(),
        )
        assert all(len(hits) == 3 for hits in neighbours[""])
        assert {r["protein_accession"] for r in rows} <= set(queries)
        for row in rows:
            assert row["protein_accession"] not in row["donor_accessions"]
            assert 1 <= row["k_position"] <= 3

    def test_the_boosters_score_the_rows(self) -> None:
        queries, neighbours, go_maps = _searched(_fused_config())
        boosters = {"F": _train_aspect_booster(1), "C": _train_aspect_booster(2)}
        rows = predict_from_neighbours(
            query_accessions=queries,
            neighbors_by_aspect=neighbours,
            go_map_by_aspect=go_maps,
            annotations=_toy_corpus()[4],
            go_id_map=GO_ID_MAP,
            go_aspect_map=GO_ASPECT_MAP,
            config=_fused_config(),
            booster=_train_aspect_booster(3),
            boosters_by_aspect=boosters,
        )
        scored = [r for r in rows if r["aspect"] in boosters]
        assert scored and len(scored) < len(rows)
        assert all(0.0 <= r["reranker_score"] <= 1.0 for r in scored)
        assert all("reranker_score" not in r for r in rows if r["aspect"] not in boosters)

    def test_a_single_booster_scores_every_row(self) -> None:
        queries, neighbours, go_maps = _searched(_fused_config())
        rows = predict_from_neighbours(
            query_accessions=queries,
            neighbors_by_aspect=neighbours,
            go_map_by_aspect=go_maps,
            annotations=_toy_corpus()[4],
            go_id_map=GO_ID_MAP,
            go_aspect_map=GO_ASPECT_MAP,
            config=_fused_config(),
            booster=_train_aspect_booster(3),
        )
        assert rows and all(not math.isnan(r["reranker_score"]) for r in rows)

    def test_the_dense_searchs_lists_give_predicts_rows(self, tmp_path: Path) -> None:
        """On the lists predict's own search returns, the public entry emits its rows."""
        for case in ("unified", "aspect separated", "pair features and a miss", "boosters by aspect over a single one"):
            kwargs = _call(case, tmp_path)
            rows, diag = predict(**kwargs, return_diagnostics=True)
            again = predict_from_neighbours(
                query_accessions=kwargs["query_accessions"],
                neighbors_by_aspect=diag.neighbors_by_aspect,
                go_map_by_aspect=diag.go_map_by_aspect,
                annotations=kwargs["annotations"],
                go_id_map=GO_ID_MAP,
                go_aspect_map=GO_ASPECT_MAP,
                config=kwargs["config"],
                pair_features=kwargs.get("pair_features"),
                booster=kwargs.get("booster"),
                boosters_by_aspect=kwargs.get("boosters_by_aspect"),
            )
            _assert_identical_rows(again, rows)

    def test_no_query_gives_no_row(self) -> None:
        rows, diag = predict_from_neighbours(
            query_accessions=[],
            neighbors_by_aspect={"": []},
            go_map_by_aspect={"": {}},
            annotations={},
            go_id_map={},
            go_aspect_map={},
            config=_fused_config(),
            return_diagnostics=True,
        )
        assert rows == []
        assert diag.neighbors_by_aspect == {"": []}


def _entry(**overrides: Any) -> list[dict[str, Any]]:
    """One call of the public entry on a small valid input, with some arguments replaced."""
    qa, _, _, _, anns = _toy_corpus()
    kwargs: dict[str, Any] = {
        "query_accessions": qa,
        "neighbors_by_aspect": {"": [[("R00", 0.1)], [("R01", 0.2)]]},
        "go_map_by_aspect": {"": {}},
        "annotations": anns,
        "go_id_map": GO_ID_MAP,
        "go_aspect_map": GO_ASPECT_MAP,
        "config": PredictConfig(k=1, compute_v6_features=False),
    }
    kwargs.update(overrides)
    rows: list[dict[str, Any]] = predict_from_neighbours(**kwargs)
    return rows


class TestTheRefusals:
    def test_the_valid_input_runs(self) -> None:
        assert len(_entry()) == 3

    @pytest.mark.parametrize(
        "config",
        [PredictConfig(), PredictConfig(k=1, compute_v6_features=True)],
        ids=["the default configuration", "asked for"],
    )
    def test_the_v6_features_are_refused_by_name(self, config: PredictConfig) -> None:
        with pytest.raises(ValueError, match="compute_v6_features=True") as refused:
            _entry(config=config)
        assert "query embeddings" in str(refused.value)

    def test_the_v6_features_are_refused_before_anything_runs(self) -> None:
        with pytest.raises(ValueError, match="compute_v6_features"):
            _entry(
                query_accessions=[],
                neighbors_by_aspect={},
                go_map_by_aspect={},
                config=PredictConfig(),
            )

    def test_a_long_aspect_name_for_a_booster_is_refused(self) -> None:
        with pytest.raises(ValueError, match="boosters_by_aspect keys"):
            _entry(boosters_by_aspect={"mfo": _train_aspect_booster(1)})

    @pytest.mark.parametrize(
        ("neighbours", "aspect_separated", "message"),
        [
            ({"F": [[], []]}, False, "keyed by the empty aspect"),
            ({"": [[], []], "F": [[], []]}, False, "keyed by the empty aspect"),
            ({"": [[], []]}, True, "keyed by"),
            ({}, True, "keyed by"),
            ({"": [[]]}, False, "1 neighbour lists for 2 query accessions"),
            ({"": [[], [], []]}, False, "3 neighbour lists for 2 query accessions"),
        ],
        ids=["an aspect key, unified", "two keys, unified", "the empty key, by aspect",
             "no key, by aspect", "one list fewer", "one list more"],
    )
    def test_lists_without_the_retrievals_shape_are_refused(
        self, neighbours: dict[str, Any], aspect_separated: bool, message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            _entry(
                neighbors_by_aspect=neighbours,
                go_map_by_aspect={key: {} for key in neighbours},
                config=PredictConfig(k=1, compute_v6_features=False, aspect_separated=aspect_separated),
            )

    def test_maps_with_different_keys_are_refused(self) -> None:
        with pytest.raises(ValueError, match="go_map_by_aspect is keyed by"):
            _entry(go_map_by_aspect={"F": {}})


def _fused_inputs() -> tuple[list[str], list[tuple[float, fused_cosine.CosineComponent]], list[str]]:
    _, qe, ra, re_, _ = _toy_corpus()
    queries = ["R02", "Q1", "Q2"]
    dense_queries = np.vstack([re_[[2]], qe]).astype(np.float64)
    return queries, [(1.0, DenseCosine(dense_queries, re_.astype(np.float64)))], ra


class TestThePublicNames:
    def test_the_fused_search_is_in_fused_cosines_public_names(self) -> None:
        assert "fused_unified_knn" in fused_cosine.__all__
        assert fused_cosine.fused_unified_knn is fused_unified_knn

    @pytest.mark.parametrize(
        "cfg",
        [
            PredictConfig(k=3),
            PredictConfig(k=3, self_exclusion="accession"),
            PredictConfig(k=3, self_exclusion="accession_after_retrieval", exclude_self_neighbour=True),
            PredictConfig(k=3, distance_threshold=0.9),
        ],
        ids=["no exclusion", "by accession", "after retrieval", "a distance threshold"],
    )
    def test_the_public_search_is_the_neighbour_steps(self, cfg: PredictConfig) -> None:
        queries, components, references = _fused_inputs()
        anns = _toy_corpus()[4]
        public = fused_unified_knn(
            query_accessions=queries,
            components=components,
            reference_accessions=references,
            annotations=anns,
            cfg=cfg,
        )
        private = _knn_step.fused_unified_knn(
            query_accessions=queries,
            components=components,
            reference_accessions=references,
            annotations=anns,
            cfg=cfg,
        )
        assert _bits(public[0]) == _bits(private[0])
        assert public[1] == private[1]

    def test_the_margin_keeps_the_depth(self) -> None:
        queries, components, references = _fused_inputs()
        neighbours, _ = fused_unified_knn(
            query_accessions=queries,
            components=components,
            reference_accessions=references,
            annotations={},
            cfg=PredictConfig(k=3, self_exclusion="accession"),
        )
        assert [len(hits) for hits in neighbours[""]] == [3, 3, 3]
        assert "R02" not in {ref for ref, _ in neighbours[""][0]}

    def test_after_retrieval_the_drop_costs_the_depth(self) -> None:
        queries, components, references = _fused_inputs()
        neighbours, _ = fused_unified_knn(
            query_accessions=queries,
            components=components,
            reference_accessions=references,
            annotations={},
            cfg=PredictConfig(k=3, self_exclusion="accession_after_retrieval", exclude_self_neighbour=True),
        )
        assert [len(hits) for hits in neighbours[""]] == [2, 3, 3]

    def test_accessions_that_do_not_match_the_query_rows_are_refused(self) -> None:
        queries, components, references = _fused_inputs()
        with pytest.raises(RuntimeError, match="3 result rows for 2 queries"):
            fused_unified_knn(
                query_accessions=queries[:2],
                components=components,
                reference_accessions=references,
                annotations={},
                cfg=PredictConfig(k=3),
            )

    def test_another_metric_is_refused(self) -> None:
        queries, components, references = _fused_inputs()
        with pytest.raises(ValueError, match="cosine"):
            fused_unified_knn(
                query_accessions=queries,
                components=components,
                reference_accessions=references,
                annotations={},
                cfg=PredictConfig(k=3, metric="l2"),
            )

    def test_the_entry_is_public_in_the_pipeline_and_the_root(self) -> None:
        assert "predict_from_neighbours" in pipeline.__all__
        assert "predict_from_neighbours" in protea_method.__all__
        assert protea_method.predict_from_neighbours is predict_from_neighbours

    def test_the_names_callers_import_from_the_pipeline_stay(self) -> None:
        """The rows moved to ``_neighbour_votes``; what callers import from the pipeline
        today still resolves there, until they move to the public entry."""
        from protea_method import _neighbour_votes

        assert pipeline._build_row_context is _neighbour_votes._build_row_context
        assert pipeline._accumulate_votes is _neighbour_votes._accumulate_votes
        assert pipeline.propagate_pair_features is _neighbour_votes.propagate_pair_features
        assert pipeline._propagate_pair_features is _neighbour_votes.propagate_pair_features
        assert pipeline.PAIR_FEATURE_KEYS is _neighbour_votes.PAIR_FEATURE_KEYS

    def test_one_version_everywhere(self) -> None:
        """pyproject.toml holds the one version; the package, the docs and the changelog follow it."""
        declared = tomllib.loads((REPOSITORY / "pyproject.toml").read_text())["tool"]["poetry"]["version"]
        changelog = re.search(r"^## \[(\d+\.\d+\.\d+)\]", (REPOSITORY / "CHANGELOG.md").read_text(), re.M)
        assert changelog is not None
        assert changelog.group(1) == declared
        assert protea_method.__version__ == importlib.metadata.version("protea-method") == declared
        for path in ("src/protea_method/__init__.py", "docs/source/conf.py"):
            text = (REPOSITORY / path).read_text()
            assert not re.search(r"""(__version__|release) = ["']\d+\.\d+""", text), path

