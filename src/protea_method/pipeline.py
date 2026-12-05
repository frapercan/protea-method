"""End-to-end inference orchestrator.

Wires the F2C.1 reranker, F2C.2 feature enricher, and F2C.3 KNN
backend into the single ``predict`` function that LAFA-style
containers call. Pure: takes already-loaded inputs (query embeddings,
reference embeddings, annotations table, GO maps) and returns
prediction dicts. The platform (protea-core) or container caller is
responsible for materialising the inputs from a DB or bind-mounted
parquet files.

``predict`` is a retrieval followed by the steps that read its neighbour
lists. Those steps are public on their own as ``predict_from_neighbours``,
for neighbours found by another search (the exact fused cosine search of
``protea_method.fused_cosine``, for one): the same code, without the v6
features, which read the query embeddings.

Two modes are supported via ``PredictConfig.aspect_separated``:

* unified KNN (default): a single KNN index across all reference
  embeddings, one search per query.
* aspect-separated KNN: three independent KNN indices (one per GO
  aspect P / F / C), each restricted to references that have at
  least one annotation in that aspect; results from all three are
  merged. This guarantees BPO / MFO / CCO candidates per query even
  when the globally-nearest neighbours happen to carry annotations
  in only one or two aspects (which is the dominant cause of the
  BPO recall ceiling on a unified index).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, overload

import lightgbm as lgb
import numpy as np

from protea_method._knn_step import (
    Queries,
    aspect_separated_knn,
    unified_knn,
)
from protea_method._neighbour_votes import PAIR_FEATURE_KEYS, propagate_pair_features
from protea_method._neighbour_votes import _accumulate_votes as _accumulate_votes
from protea_method._neighbour_votes import _build_row_context as _build_row_context
from protea_method.anc2vec import Anc2VecIndex
from protea_method.feature_enricher import ASPECT_CODES, enrich_v6_features
from protea_method.reranker import apply_reranker

# The rows are built in _neighbour_votes. PAIR_FEATURE_KEYS and
# propagate_pair_features keep their place here, where callers import them. So do
# _build_row_context and _accumulate_votes, re-exported above, which PROTEA's exact
# cosine paths import from here until they call predict_from_neighbours, and the
# private spelling below, so nothing importing it breaks.
_propagate_pair_features = propagate_pair_features

# Long-form aspect names accepted by ``load_boosters_by_aspect``. Maps to
# the short ``F`` / ``P`` / ``C`` codes the rest of the pipeline uses.
_ASPECT_ALIASES: dict[str, str] = {
    "F": "F",
    "P": "P",
    "C": "C",
    "mfo": "F",
    "bpo": "P",
    "cco": "C",
    "MFO": "F",
    "BPO": "P",
    "CCO": "C",
}


@dataclass(frozen=True)
class PredictConfig:
    """Configuration for the ``predict`` orchestrator.

    All fields default to values that match PROTEA's production KNN
    behaviour so the LAFA-side caller can use the same defaults
    without re-specifying each field.

    Attributes
    ----------
    k:
        Maximum number of nearest neighbours to retrieve per query.
    metric:
        ``"cosine"`` or ``"l2"``. Distances are returned in the
        convention used by ``protea_method.knn_search`` (lower is
        more similar).
    backend:
        ``"numpy"`` or ``"faiss"``.
    distance_threshold:
        If set, drop neighbours with distance > threshold before
        accumulating votes.
    aspect_separated:
        Run one KNN per GO aspect (``F``, ``P``, ``C``) over
        aspect-filtered reference pools and union the per-aspect
        candidate sets before scoring. Mirrors the per-aspect search
        the lab champion config (``bench-v1-K5-v226-lineage``,
        selective avg 0.6215 on v226) trained against; pair with
        ``boosters_by_aspect`` to reproduce the selective-rerank
        path. When ``False`` the orchestrator runs a single unified
        KNN across all reference embeddings.
    compute_v6_features:
        Run the v6 feature enrichment pass (Anc2Vec centroids, PCA,
        tax voters). Disable to skip when a downstream consumer does
        not need them.
    compute_taxonomy:
        Forwarded to ``enrich_v6_features`` for the tax-voters
        family. Requires ``pair_features`` to be populated.
    pre_normalized:
        Reference embeddings are already L2-normalised. Skips the
        per-call normalisation in ``search_knn`` (cosine only).
    prediction_set_id:
        Free-form provenance string PROTEA forwards from the
        ``PredictionSet`` row id. When given it is copied onto every
        emitted row so the lab dump and the live pipeline produce
        identical schemas.
    exclude_self_neighbour:
        Drop from each query's neighbourhood every reference carrying the
        query's OWN sequence. By sequence and not by accession: 38,694
        sequences in this bank belong to more than one protein, so an
        accession filter removes the query's identity and leaves its
        similarity, a copy of it at distance zero under another name.
        Needs ``sequence_keys`` to cover the queries as well as the bank,
        and raises rather than passing a query it cannot recognise. The
        search asks for extra neighbours first, measured from the bank,
        so the drop does not cost depth.
    self_exclusion:
        The rule that removes the query from its own neighbourhood: "none",
        "sequence" (the query and every twin) or "accession" (the query
        only, its twins kept, for a consumer that reads the query's own
        state as input; the author, 2026-11-07). Unset, the flag above
        decides, as it always did. The search's extra margin follows the
        same rule, so the drop never costs depth. The exception is
        "accession_after_retrieval", LAFA's own search: no margin, the
        query's accession dropped after the k neighbours are retrieved, so a
        query in the bank keeps k - 1 and any other keeps k. It needs
        ``exclude_self_neighbour`` True.
    sequence_keys:
        Accession to sequence identity for the reference bank. When
        given, every row carries a ``sequence_rank`` numbering its
        query's neighbour list by distinct sequence rather than by
        protein, so a cut at depth d admits d sequences. Forwarded
        here rather than as a kwarg, as ``prediction_set_id`` is, to
        keep ``predict``'s signature from growing further. A neighbour
        absent from the map raises; the whole map absent leaves the
        column empty on every row.
    """

    k: int = 5
    metric: str = "cosine"
    backend: str = "numpy"
    distance_threshold: float | None = None
    aspect_separated: bool = False
    compute_v6_features: bool = True
    compute_taxonomy: bool = False
    pre_normalized: bool = False
    prediction_set_id: str | None = None
    sequence_keys: Mapping[str, str] | None = None
    exclude_self_neighbour: bool = False
    self_exclusion: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PredictDiagnostics:
    """Intermediate KNN state exposed alongside ``predict()`` output.

    Returned only when callers pass ``return_diagnostics=True`` to
    :func:`predict`. Lets callers layer their own per-(query, gtid)
    derived features (rank, neighbor distance distribution, per-ref
    annotation density, …) on top of the base prediction shape
    without re-running the KNN.

    Attributes
    ----------
    neighbors_by_aspect:
        Per-aspect neighbour lists. Single-key ``{"": [...]}`` when
        ``PredictConfig.aspect_separated=False``; per-aspect keys
        ``"P" / "F" / "C"`` otherwise. Each value is a list of
        ``[(ref_acc, distance), ...]`` per query, in rank order.
    go_map_by_aspect:
        Per-aspect ``ref_acc -> annotation list`` map for every
        neighbour seen in ``neighbors_by_aspect``. Same key shape.
    pair_feature_misses:
        Every ``(query, donor)`` pair that a row asked ``pair_features``
        for and did not find. Empty when the caller passed no
        ``pair_features`` at all, because then nothing was asked.

        This is not bookkeeping. A caller that computes ``pair_features``
        from its own neighbour search, and lets ``predict`` run its own,
        is relying on the two agreeing. They agree almost always and not
        exactly: two searches over differently sliced float arrays
        disagree at the 1e-7 level, so wherever the k-th distance is a
        tie they can keep different donors. The rows for those donors
        came out with every pair-feature column NULL and said nothing,
        which is how 76 rows of a 2.4 million row run went unexplained
        for a day.
    """

    neighbors_by_aspect: dict[str, list[list[tuple[str, float]]]]
    go_map_by_aspect: dict[str, dict[str, list[dict[str, Any]]]]
    pair_feature_misses: frozenset[tuple[str, str]] = frozenset()


def load_boosters_by_aspect(directory: str | Path) -> dict[str, lgb.Booster]:
    """Load three per-aspect LightGBM artefacts from a directory.

    Expects one artefact per GO aspect, named either ``F.txt`` /
    ``P.txt`` / ``C.txt`` (short codes) or ``mfo.txt`` / ``bpo.txt`` /
    ``cco.txt`` (LAFA-style long codes). Other extensions (``.lgb``,
    ``.bin``, ``.model``) are also accepted; LightGBM's text format is
    extension-agnostic.

    Returns a mapping ``{short_code: Booster}`` keyed on ``F``, ``P``,
    and ``C``. Raises ``FileNotFoundError`` if the directory is missing
    and ``ValueError`` if no aspect-named artefacts are found or two
    files target the same aspect (e.g. both ``F.txt`` and ``mfo.txt``
    present). Partial coverage (one or two aspects) is allowed; the
    selective-rerank path handles missing aspects by leaving those
    predictions unscored.
    """
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"booster directory not found: {root}")
    out: dict[str, lgb.Booster] = {}
    seen_sources: dict[str, str] = {}
    for path in sorted(root.iterdir()):
        if not path.is_file():
            continue
        alias_key = path.stem
        if alias_key not in _ASPECT_ALIASES:
            continue
        aspect = _ASPECT_ALIASES[alias_key]
        if aspect in out:
            raise ValueError(
                f"multiple artefacts target aspect {aspect!r}: "
                f"{seen_sources[aspect]} and {path.name}",
            )
        out[aspect] = lgb.Booster(model_file=str(path))
        seen_sources[aspect] = path.name
    if not out:
        raise ValueError(
            f"no per-aspect booster artefacts found in {root}; "
            "expected files named F/P/C or mfo/bpo/cco",
        )
    return out


def _validate_aspect_boosters(boosters: dict[str, lgb.Booster]) -> None:
    """Refuse boosters keyed by anything other than ``F`` / ``P`` / ``C``.

    The selective-rerank path keys on the row ``aspect`` field which
    the rest of the pipeline writes as a single-letter short code. A
    long-code key (``mfo`` / ``bpo`` / ``cco``) silently routes zero
    rows; surface that misconfiguration as a ``ValueError`` instead.
    """
    if not boosters:
        return
    allowed = set(ASPECT_CODES)
    bad = sorted(k for k in boosters if k not in allowed)
    if bad:
        raise ValueError(
            f"boosters_by_aspect keys must be a subset of {sorted(allowed)}; "
            f"got disallowed keys {bad}. Use ``load_boosters_by_aspect`` to "
            "normalise long-form names (mfo/bpo/cco) into F/P/C.",
        )


#: Neighbour lists keyed by aspect, one list of ``(reference accession,
#: distance)`` pairs per query, nearest first: ``{"": [...]}`` for one search
#: over the whole bank, ``"F"`` / ``"P"`` / ``"C"`` for the aspect-separated one.
NeighboursByAspect = dict[str, list[list[tuple[str, float]]]]
#: Per aspect, every neighbour's annotations, as the retrieval collects them.
GoMapByAspect = dict[str, dict[str, list[dict[str, Any]]]]

_V6_REFUSAL = (
    "compute_v6_features=True cannot run in predict_from_neighbours: the v6 "
    "features read the query embeddings, and neighbours found by another search "
    "come without them. Pass a PredictConfig with compute_v6_features=False, or "
    "call predict with the embeddings."
)


@dataclass(frozen=True)
class _QueryEmbeddingInputs:
    """What the v6 features read besides the neighbours: only ``predict`` holds it."""

    query_embeddings: np.ndarray
    pca_state: tuple[np.ndarray, np.ndarray] | None
    anc_idx: Anc2VecIndex | None


def _from_neighbours(
    *,
    query_accessions: list[str],
    neighbors_by_aspect: NeighboursByAspect,
    go_map_by_aspect: GoMapByAspect,
    annotations: dict[str, list[dict[str, Any]]],
    go_id_map: dict[int, str],
    go_aspect_map: dict[int, str],
    cfg: PredictConfig,
    pair_features: dict[tuple[str, str], dict[str, Any]] | None,
    booster: lgb.Booster | None,
    boosters_by_aspect: dict[str, lgb.Booster] | None,
    reranker_feature_cols: list[str] | None,
    query_side: _QueryEmbeddingInputs | None,
) -> tuple[list[dict[str, Any]], PredictDiagnostics]:
    """Every step after the retrieval, in ``predict``'s order, for both entries: the
    row context and the votes, the v6 features (only with ``query_side``, which only
    ``predict`` holds; refused, never skipped, without it), the boosters, the diagnostics.
    """
    if cfg.compute_v6_features and query_side is None:
        raise ValueError(_V6_REFUSAL)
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

    if cfg.compute_v6_features and predictions and query_side is not None:
        enrich_v6_features(
            predictions,
            go_id_map=go_id_map,
            go_aspect_map=go_aspect_map,
            valid_accessions=query_accessions,
            query_embeddings=query_side.query_embeddings,
            neighbors_by_aspect=neighbors_by_aspect,
            go_map_by_aspect=go_map_by_aspect,
            pair_features=pair_features or {},
            pca_state=query_side.pca_state,
            compute_taxonomy=cfg.compute_taxonomy,
            anc_idx=query_side.anc_idx,
        )

    if predictions:
        _score(predictions, booster, boosters_by_aspect, reranker_feature_cols)

    diagnostics = PredictDiagnostics(
        neighbors_by_aspect=neighbors_by_aspect,
        go_map_by_aspect=go_map_by_aspect,
        pair_feature_misses=frozenset(row_ctx.pair_feature_misses),
    )
    return predictions, diagnostics


def _check_neighbour_lists(
    query_accessions: list[str],
    neighbors_by_aspect: NeighboursByAspect,
    go_map_by_aspect: GoMapByAspect,
    cfg: PredictConfig,
) -> None:
    """Refuse neighbour lists that do not have the shape the retrieval gives.

    The votes pair the lists with the queries by position and read the aspect
    keys as the search's shape, so a wrong count or key would build rows for
    the wrong query, or count a donor once per aspect, without an error.
    """
    keys = set(neighbors_by_aspect)
    if cfg.aspect_separated:
        if not keys or not keys <= set(ASPECT_CODES):
            raise ValueError(
                "aspect_separated=True takes neighbour lists keyed by "
                f"{sorted(ASPECT_CODES)}; got keys {sorted(keys)}",
            )
    elif keys != {""}:
        raise ValueError(
            "aspect_separated=False takes one neighbour list keyed by the empty "
            f"aspect ''; got keys {sorted(keys)}",
        )
    if set(go_map_by_aspect) != keys:
        raise ValueError(
            f"go_map_by_aspect is keyed by {sorted(go_map_by_aspect)} and "
            f"neighbors_by_aspect by {sorted(keys)}; the retrieval returns both "
            "with the same keys",
        )
    for aspect in sorted(keys):
        lists = len(neighbors_by_aspect[aspect])
        if lists != len(query_accessions):
            raise ValueError(
                f"aspect {aspect!r} holds {lists} neighbour lists for "
                f"{len(query_accessions)} query accessions; they are paired by position",
            )


@overload
def predict_from_neighbours(
    *,
    query_accessions: list[str],
    neighbors_by_aspect: NeighboursByAspect,
    go_map_by_aspect: GoMapByAspect,
    annotations: dict[str, list[dict[str, Any]]],
    go_id_map: dict[int, str],
    go_aspect_map: dict[int, str],
    config: PredictConfig,
    pair_features: dict[tuple[str, str], dict[str, Any]] | None = ...,
    booster: lgb.Booster | None = ...,
    boosters_by_aspect: dict[str, lgb.Booster] | None = ...,
    reranker_feature_cols: list[str] | None = ...,
    return_diagnostics: Literal[False] = False,
) -> list[dict[str, Any]]: ...


@overload
def predict_from_neighbours(
    *,
    query_accessions: list[str],
    neighbors_by_aspect: NeighboursByAspect,
    go_map_by_aspect: GoMapByAspect,
    annotations: dict[str, list[dict[str, Any]]],
    go_id_map: dict[int, str],
    go_aspect_map: dict[int, str],
    config: PredictConfig,
    pair_features: dict[tuple[str, str], dict[str, Any]] | None = ...,
    booster: lgb.Booster | None = ...,
    boosters_by_aspect: dict[str, lgb.Booster] | None = ...,
    reranker_feature_cols: list[str] | None = ...,
    return_diagnostics: Literal[True],
) -> tuple[list[dict[str, Any]], PredictDiagnostics]: ...


def predict_from_neighbours(
    *,
    query_accessions: list[str],
    neighbors_by_aspect: NeighboursByAspect,
    go_map_by_aspect: GoMapByAspect,
    annotations: dict[str, list[dict[str, Any]]],
    go_id_map: dict[int, str],
    go_aspect_map: dict[int, str],
    config: PredictConfig,
    pair_features: dict[tuple[str, str], dict[str, Any]] | None = None,
    booster: lgb.Booster | None = None,
    boosters_by_aspect: dict[str, lgb.Booster] | None = None,
    reranker_feature_cols: list[str] | None = None,
    return_diagnostics: bool = False,
) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], PredictDiagnostics]:
    """``predict``'s steps after the retrieval, on neighbours found by any search.

    For a caller whose neighbours come from another search, such as
    :func:`protea_method.fused_cosine.fused_unified_knn`: the row context and the
    votes, the boosters (``boosters_by_aspect`` per aspect, else ``booster``) and the
    diagnostics, through the code :func:`predict` runs after its own search, so on
    that search's lists the rows are ``predict``'s. The row shape, and every argument
    not described here, are :func:`predict`'s.

    ``neighbors_by_aspect`` and ``go_map_by_aspect`` are the retrieval's output as it
    returns it: per aspect, one list of ``(reference accession, distance)`` pairs per
    query of ``query_accessions``, in its order, nearest first, and every neighbour's
    annotations. Both are keyed by ``""`` for one search over the whole bank, by
    ``"F"`` / ``"P"`` / ``"C"`` for the aspect-separated one. The self exclusion is the
    retrieval's. Here ``go_map_by_aspect`` only reaches the diagnostics (in
    :func:`predict` the v6 features read it too); pass the map the search returned.

    ``config`` is read for five fields, and only these: ``k``, the vote fraction's
    denominator; ``prediction_set_id``, copied onto every row; ``sequence_keys``, the
    sequence depth (``sequence_rank`` and ``donor_sequence_ranks``, empty on every
    row when None); ``aspect_separated``, which the lists' keys must match; and
    ``compute_v6_features``, which must be False, since the v6 features read the
    query embeddings. So it need not be the search's configuration, and where the
    two differ the rows follow this one: a search run without ``sequence_keys`` (any
    rule but "sequence" leaves them unread) gives rows without a sequence depth
    unless the identities are passed here. ``sequence_keys`` must then cover the
    queries and the donors, even when the search did not need them. There is no
    default, because :class:`PredictConfig`'s computes the v6 features.

    Raises ``ValueError`` for ``compute_v6_features``, a booster key other than ``F`` /
    ``P`` / ``C``, keys that do not match ``config.aspect_separated`` or differ between
    the two maps, and an aspect whose list count is not the number of queries;
    ``SequenceIdentityMissingError`` for a donor that ``sequence_keys`` does not cover.
    """
    if config.compute_v6_features:
        raise ValueError(_V6_REFUSAL)
    if boosters_by_aspect:
        _validate_aspect_boosters(boosters_by_aspect)
    _check_neighbour_lists(query_accessions, neighbors_by_aspect, go_map_by_aspect, config)
    predictions, diagnostics = _from_neighbours(
        query_accessions=query_accessions,
        neighbors_by_aspect=neighbors_by_aspect,
        go_map_by_aspect=go_map_by_aspect,
        annotations=annotations,
        go_id_map=go_id_map,
        go_aspect_map=go_aspect_map,
        cfg=config,
        pair_features=pair_features,
        booster=booster,
        boosters_by_aspect=boosters_by_aspect,
        reranker_feature_cols=reranker_feature_cols,
        query_side=None,
    )
    return (predictions, diagnostics) if return_diagnostics else predictions


@overload
def predict(
    *,
    query_accessions: list[str],
    query_embeddings: np.ndarray,
    reference_accessions: list[str],
    reference_embeddings: np.ndarray,
    annotations: dict[str, list[dict[str, Any]]],
    go_id_map: dict[int, str],
    go_aspect_map: dict[int, str],
    config: PredictConfig | None = ...,
    pca_state: tuple[np.ndarray, np.ndarray] | None = ...,
    pair_features: dict[tuple[str, str], dict[str, Any]] | None = ...,
    booster: lgb.Booster | None = ...,
    boosters_by_aspect: dict[str, lgb.Booster] | None = ...,
    reranker_feature_cols: list[str] | None = ...,
    anc_idx: Anc2VecIndex | None = ...,
    return_diagnostics: Literal[False] = False,
) -> list[dict[str, Any]]: ...


@overload
def predict(
    *,
    query_accessions: list[str],
    query_embeddings: np.ndarray,
    reference_accessions: list[str],
    reference_embeddings: np.ndarray,
    annotations: dict[str, list[dict[str, Any]]],
    go_id_map: dict[int, str],
    go_aspect_map: dict[int, str],
    config: PredictConfig | None = ...,
    pca_state: tuple[np.ndarray, np.ndarray] | None = ...,
    pair_features: dict[tuple[str, str], dict[str, Any]] | None = ...,
    booster: lgb.Booster | None = ...,
    boosters_by_aspect: dict[str, lgb.Booster] | None = ...,
    reranker_feature_cols: list[str] | None = ...,
    anc_idx: Anc2VecIndex | None = ...,
    return_diagnostics: Literal[True],
) -> tuple[list[dict[str, Any]], PredictDiagnostics]: ...


def predict(
    *,
    query_accessions: list[str],
    query_embeddings: np.ndarray,
    reference_accessions: list[str],
    reference_embeddings: np.ndarray,
    annotations: dict[str, list[dict[str, Any]]],
    go_id_map: dict[int, str],
    go_aspect_map: dict[int, str],
    config: PredictConfig | None = None,
    pca_state: tuple[np.ndarray, np.ndarray] | None = None,
    pair_features: dict[tuple[str, str], dict[str, Any]] | None = None,
    booster: lgb.Booster | None = None,
    boosters_by_aspect: dict[str, lgb.Booster] | None = None,
    reranker_feature_cols: list[str] | None = None,
    anc_idx: Anc2VecIndex | None = None,
    return_diagnostics: bool = False,
) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], PredictDiagnostics]:
    """End-to-end inference. See module docstring for the row shape.

    The dense retrieval (``unified_knn``, or ``aspect_separated_knn`` when
    ``config.aspect_separated``), then the steps
    :func:`predict_from_neighbours` runs, through the same code, with the v6
    features added between the votes and the boosters when
    ``config.compute_v6_features`` asks for them: only this entry holds the
    query embeddings they read.

    Pass ``return_diagnostics=True`` to receive a
    :class:`PredictDiagnostics` alongside the rows, carrying the KNN
    state the rows were derived from so a caller can layer its own
    features on top without re-running the search.

    Returns PROTEA-compatible prediction dicts. Each row carries
    identity (``protein_accession``, ``go_term_id``, ``go_id``,
    ``aspect``, ``ref_protein_accession``, donor ``qualifier`` /
    ``evidence_code``, optional ``prediction_set_id``) and the
    reranker-feature aggregates ``vote_count``, ``k_position``,
    ``go_term_frequency``, ``ref_annotation_density``,
    ``neighbor_distance_std``, ``neighbor_vote_fraction``,
    ``neighbor_min_distance``, ``neighbor_mean_distance``. Legacy
    aliases ``min_distance`` / ``mean_distance`` / ``distance`` are
    preserved. Alignment / taxonomy fields are merged from
    ``pair_features[(query, donor_ref)]``. v6 features and
    ``reranker_score`` are appended when their respective inputs are
    provided.

    Reranker routing: ``boosters_by_aspect`` (per-aspect models) wins
    over ``booster`` (single model) when both are given; aspects
    without an entry stay unscored.
    """
    cfg = config or PredictConfig()

    if boosters_by_aspect:
        _validate_aspect_boosters(boosters_by_aspect)

    empty_diag = PredictDiagnostics(neighbors_by_aspect={}, go_map_by_aspect={})
    if not query_accessions or query_embeddings.size == 0:
        return ([], empty_diag) if return_diagnostics else []
    if reference_embeddings.size == 0:
        return ([], empty_diag) if return_diagnostics else []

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

    predictions, diagnostics = _from_neighbours(
        query_accessions=query_accessions,
        neighbors_by_aspect=neighbors_by_aspect,
        go_map_by_aspect=go_map_by_aspect,
        annotations=annotations,
        go_id_map=go_id_map,
        go_aspect_map=go_aspect_map,
        cfg=cfg,
        pair_features=pair_features,
        booster=booster,
        boosters_by_aspect=boosters_by_aspect,
        reranker_feature_cols=reranker_feature_cols,
        query_side=_QueryEmbeddingInputs(query_embeddings, pca_state, anc_idx),
    )
    return (predictions, diagnostics) if return_diagnostics else predictions


def _score(
    predictions: list[dict[str, Any]],
    booster: lgb.Booster | None,
    boosters_by_aspect: dict[str, lgb.Booster] | None,
    feature_cols: list[str] | None,
) -> None:
    """Score the rows: per aspect when ``boosters_by_aspect`` is given, else with
    ``booster`` when it is; aspects without a booster stay unscored."""
    if boosters_by_aspect:
        _score_per_aspect(predictions, boosters_by_aspect, feature_cols)
    elif booster is not None:
        _score_single(predictions, booster, feature_cols)


def _score_single(
    predictions: list[dict[str, Any]],
    booster: lgb.Booster,
    feature_cols: list[str] | None,
) -> None:
    """Score every prediction with a single booster (legacy path)."""
    import pandas as pd

    df = pd.DataFrame(predictions)
    scores = apply_reranker(df, booster, feature_cols=feature_cols)
    for pred, score in zip(predictions, scores, strict=True):
        pred["reranker_score"] = float(score)


def _score_per_aspect(
    predictions: list[dict[str, Any]],
    boosters: dict[str, lgb.Booster],
    feature_cols: list[str] | None,
) -> None:
    """Score predictions by aspect-specific boosters.

    Predictions whose ``aspect`` field has no entry in ``boosters``
    are left without a ``reranker_score`` (caller falls back to
    distance-based ordering for those rows).
    """
    import pandas as pd

    by_aspect: dict[str, list[int]] = {}
    for idx, pred in enumerate(predictions):
        aspect = str(pred.get("aspect", ""))
        if aspect in boosters:
            by_aspect.setdefault(aspect, []).append(idx)

    for aspect, indices in by_aspect.items():
        subset = [predictions[i] for i in indices]
        df = pd.DataFrame(subset)
        scores = apply_reranker(df, boosters[aspect], feature_cols=feature_cols)
        for i, score in zip(indices, scores, strict=True):
            predictions[i]["reranker_score"] = float(score)


__all__ = [
    "PAIR_FEATURE_KEYS",
    "GoMapByAspect",
    "NeighboursByAspect",
    "PredictConfig",
    "load_boosters_by_aspect",
    "predict",
    "predict_from_neighbours",
    "propagate_pair_features",
]
