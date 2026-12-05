"""The rows a query's neighbour lists vote for: the steps after any retrieval.

Every neighbour votes for each of its annotations; a query's votes for one GO term
become one row, carrying its shallowest donor's identity, the ledger of every donor
that voted, the distance aggregates the reranker reads and the pair features of
the query and that donor. :func:`protea_method.pipeline.predict` and
:func:`protea_method.pipeline.predict_from_neighbours` build their rows here, from
the lists their retrieval returned. The pipeline exports :data:`PAIR_FEATURE_KEYS`
and :func:`propagate_pair_features` under its own name, where callers import them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from protea_method._donor_ledger import DonorLedger
from protea_method._sequence_depth import dense_sequence_ranks

if TYPE_CHECKING:
    from protea_method.pipeline import PredictConfig

__all__ = ("PAIR_FEATURE_KEYS", "propagate_pair_features")


def _annotation_aggregates(
    annotations: dict[str, list[dict[str, Any]]],
) -> tuple[dict[int, int], dict[str, int]]:
    """Pre-compute ``(go_term_frequency, ref_annotation_density)``.

    Both are dataset-wide aggregates independent of the query batch,
    so they are computed once before the per-query loop.
    """
    go_term_freq: dict[int, int] = {}
    ref_ann_density: dict[str, int] = {}
    for ref_acc, anns in annotations.items():
        if not anns:
            continue
        ref_ann_density[ref_acc] = len(anns)
        for ann in anns:
            gtid = int(ann["go_term_id"])
            go_term_freq[gtid] = go_term_freq.get(gtid, 0) + 1
    return go_term_freq, ref_ann_density


def _collect_query_distances(
    q_idx: int,
    neighbors_by_aspect: dict[str, list[list[tuple[str, float]]]],
) -> list[float]:
    """Flatten the KNN distances of one query across all aspect indices."""
    out: list[float] = []
    for neighbors_per_query in neighbors_by_aspect.values():
        if q_idx < len(neighbors_per_query):
            out.extend(float(d) for _, d in neighbors_per_query[q_idx])
    return out


def _fresh_stat(
    ref_acc: str,
    ann: dict[str, Any],
    k_pos: int,
    seq_rank: int | None,
    d: float,
) -> dict[str, Any]:
    """The stat a term gets on its first sighting, from its shallowest donor.

    Everything here is either that donor's identity or an accumulator
    seeded from it. ``k_position`` and ``sequence_rank`` stay as they are
    set here: a term's depth is where it first became reachable, and a
    later, further donor does not move that.
    """
    return {
        "ledger": DonorLedger(),
        "vote_count": 0,
        "sum_d": 0.0,
        "min_d": d,
        "donor_ref": ref_acc,
        "donor_ann": ann,
        "k_position": k_pos,
        "sequence_rank": seq_rank,
    }


def _tally_query_votes(
    *,
    q_idx: int,
    neighbors_by_aspect: dict[str, list[list[tuple[str, float]]]],
    annotations: dict[str, list[dict[str, Any]]],
    go_aspect_map: dict[int, str],
    aspect_separated: bool,
    sequence_keys: Mapping[str, str] | None = None,
) -> dict[int, dict[str, Any]]:
    """Run the vote-tally for one query and return per-(go_term) stats.

    ``k_position`` numbers the neighbour list by protein. When
    ``sequence_keys`` is given, ``sequence_rank`` numbers the same list
    by distinct sequence, so a later cut at a depth admits that many
    sequences rather than that many rows. Both are taken at the term's
    first appearance, which is its shallowest donor.
    """
    votes: dict[int, dict[str, Any]] = {}
    for aspect_key, neighbors_per_query in neighbors_by_aspect.items():
        if q_idx >= len(neighbors_per_query):
            continue
        top = neighbors_per_query[q_idx]
        seq_ranks = (
            dense_sequence_ranks(top, sequence_keys)
            if sequence_keys is not None
            else None
        )
        for k_pos, (ref_acc, distance) in enumerate(top, start=1):
            d = float(distance)
            for ann in annotations.get(ref_acc, []):
                gtid = int(ann["go_term_id"])
                if aspect_separated:
                    if go_aspect_map.get(gtid, "") != aspect_key:
                        continue
                seq_rank = seq_ranks[k_pos - 1] if seq_ranks is not None else None
                stat = votes.get(gtid)
                if stat is None:
                    stat = _fresh_stat(ref_acc, ann, k_pos, seq_rank, d)
                    votes[gtid] = stat
                stat["ledger"].record(ref_acc, k_pos, seq_rank, d)
                stat["vote_count"] += 1
                stat["sum_d"] += d
                if d < stat["min_d"]:
                    stat["min_d"] = d
                    stat["donor_ref"] = ref_acc
                    stat["donor_ann"] = ann
    return votes


@dataclass(frozen=True)
class _RowContext:
    """Static state shared by every ``(query, go_term)`` row of one batch."""

    go_id_map: dict[int, str]
    go_aspect_map: dict[int, str]
    go_term_freq: dict[int, int]
    ref_ann_density: dict[str, int]
    pair_features: dict[tuple[str, str], dict[str, Any]]
    k_div: float
    prediction_set_id: str | None
    sequence_keys: Mapping[str, str] | None = None
    #: Every ``(query, donor)`` a row asked for and did not find. A missing key
    #: and a computed-empty result used to be the same thing here, so a row
    #: emitted with fifteen NULL pair-feature columns was indistinguishable
    #: from a row whose features were genuinely uncomputable, and the caller
    #: was told nothing either way. Recording them costs one set.
    pair_feature_misses: set[tuple[str, str]] = field(default_factory=set)


def _vote_fraction(ledger: DonorLedger, k_div: float) -> float:
    """The share of the neighbourhood that voted, in [0, 1].

    DONORS, NOT ANNOTATIONS. This used to be ``vote_count / k``, and
    ``vote_count`` counts annotations: a donor holding the same GO term under
    two evidence codes votes twice, which is the ordinary shape of GOA. The
    denominator counts donor slots, so the ratio mixed units and was not a
    fraction of anything.

    Measured on a 2,441,584 row run at k=30: 258,632 rows (10.59%) carried a
    vote_count above their own donor count, and 805 came out above 1.0, to a
    maximum of 1.93, on a column whose name promises a fraction. Nothing had
    ever checked its range.

    The ledger is bounded by k by construction (max observed 30 of 30), so
    counting the numerator in the denominator's unit puts the value back in
    range. Nothing is lost: ``vote_count`` is stored beside it and still counts
    annotations, which is what a caller wanting weight by evidence should read.
    """
    return len(ledger) / k_div


def _make_row(
    q_acc: str,
    gtid: int,
    stat: dict[str, Any],
    distance_std: float,
    ctx: _RowContext,
) -> dict[str, Any]:
    """Build one PROTEA-shaped prediction row from a tally stat dict."""
    vote_count = int(stat["vote_count"])
    ledger: DonorLedger = stat["ledger"]
    mean_d = stat["sum_d"] / vote_count
    donor_ref = str(stat["donor_ref"])
    donor_ann = stat["donor_ann"]
    row: dict[str, Any] = {
        "protein_accession": q_acc,
        "go_term_id": gtid,
        "vote_count": vote_count,
        "min_distance": stat["min_d"],
        "mean_distance": mean_d,
        "distance": stat["min_d"],
        "aspect": ctx.go_aspect_map.get(gtid, ""),
        "ref_protein_accession": donor_ref,
        "qualifier": donor_ann.get("qualifier") or "",
        "evidence_code": donor_ann.get("evidence_code") or "",
        "k_position": int(stat["k_position"]),
        "donor_accessions": list(ledger.accessions),
        "donor_k_positions": list(ledger.k_positions),
        "donor_sequence_ranks": ledger.sequence_ranks_or_none(),
        "donor_distances": list(ledger.distances),
        "donor_count": len(ledger),
        "sequence_rank": (
            None if stat.get("sequence_rank") is None else int(stat["sequence_rank"])
        ),
        "go_term_frequency": ctx.go_term_freq.get(gtid, 0),
        "ref_annotation_density": ctx.ref_ann_density.get(donor_ref, 0),
        "neighbor_distance_std": distance_std,
        "neighbor_vote_fraction": _vote_fraction(ledger, ctx.k_div),
        "neighbor_min_distance": stat["min_d"],
        "neighbor_mean_distance": mean_d,
    }
    go_id = ctx.go_id_map.get(gtid)
    if go_id is not None:
        row["go_id"] = go_id
    if ctx.prediction_set_id is not None:
        row["prediction_set_id"] = ctx.prediction_set_id
    key = (q_acc, donor_ref)
    pf = ctx.pair_features.get(key)
    if pf:
        propagate_pair_features(row, pf)
    elif pf is None and ctx.pair_features:
        # Absent, not empty. An empty dict is a computed answer ("this pair has
        # no features"), a missing key is a question nobody asked, and the two
        # produce the same row. Only the second is recorded.
        ctx.pair_feature_misses.add(key)
    return row


def _accumulate_votes(
    *,
    query_accessions: list[str],
    neighbors_by_aspect: dict[str, list[list[tuple[str, float]]]],
    annotations: dict[str, list[dict[str, Any]]],
    ctx: _RowContext,
    aspect_separated: bool,
) -> list[dict[str, Any]]:
    """Build PROTEA-compatible prediction dicts with reranker aggregates.

    See ``predict`` for the row shape. The function delegates the
    per-query vote tally to ``_tally_query_votes`` and the row
    materialisation to ``_make_row``; this orchestrator just walks
    queries.
    """
    predictions: list[dict[str, Any]] = []
    for q_idx, q_acc in enumerate(query_accessions):
        dists = _collect_query_distances(q_idx, neighbors_by_aspect)
        distance_std = float(np.std(dists)) if len(dists) > 1 else 0.0
        votes = _tally_query_votes(
            q_idx=q_idx,
            neighbors_by_aspect=neighbors_by_aspect,
            annotations=annotations,
            go_aspect_map=ctx.go_aspect_map,
            aspect_separated=aspect_separated,
            sequence_keys=ctx.sequence_keys,
        )
        for gtid, stat in votes.items():
            predictions.append(_make_row(q_acc, gtid, stat, distance_std, ctx))
    return predictions


def _build_row_context(
    *,
    cfg: PredictConfig,
    annotations: dict[str, list[dict[str, Any]]],
    go_id_map: dict[int, str],
    go_aspect_map: dict[int, str],
    pair_features: dict[tuple[str, str], dict[str, Any]] | None,
) -> _RowContext:
    """Assemble the static row context for one ``predict`` invocation."""
    go_term_freq, ref_ann_density = _annotation_aggregates(annotations)
    return _RowContext(
        go_id_map=go_id_map,
        go_aspect_map=go_aspect_map,
        go_term_freq=go_term_freq,
        ref_ann_density=ref_ann_density,
        pair_features=pair_features or {},
        k_div=float(max(1, cfg.k)),
        prediction_set_id=cfg.prediction_set_id,
        sequence_keys=cfg.sequence_keys,
    )


#: The pair-feature fields copied onto a row. This list is the ONLY gate
#: between what a caller computes and what reaches the database, so a field a
#: caller emits and this omits is computed, paid for, and thrown away in
#: silence. That happened to three of them: PROTEA's compute_taxonomy returns
#: taxonomic_lca and its adapter sets query_taxonomy_id and ref_taxonomy_id,
#: all three name real columns, and all three were absent here. The result was
#: 0 non-null values in 7,082,480 rows across every prediction set that
#: exists, on runs where compute_taxonomy was switched on and its three
#: sibling columns were filled.
PAIR_FEATURE_KEYS: tuple[str, ...] = (
    "identity_nw",
    "similarity_nw",
    "alignment_score_nw",
    "gaps_pct_nw",
    "alignment_length_nw",
    "identity_sw",
    "similarity_sw",
    "alignment_score_sw",
    "gaps_pct_sw",
    "alignment_length_sw",
    "length_query",
    "length_ref",
    "taxonomic_distance",
    "taxonomic_common_ancestors",
    "taxonomic_relation",
    "taxonomic_lca",
    # The two inputs the taxonomy was computed from. On the row they let a
    # reader check the answer without a join, and their absence is why nobody
    # could see that the answer was missing.
    "query_taxonomy_id",
    "ref_taxonomy_id",
)


def propagate_pair_features(
    row: dict[str, Any], pf: dict[str, Any],
) -> None:
    """Copy the alignment / taxonomy fields the lab schema expects.

    Public because a caller whose own neighbour search disagreed with this
    one has to be able to repair those rows afterwards, and a caller that
    reimplemented this would carry a second copy of PAIR_FEATURE_KEYS. Two
    copies of a field list is how a field comes to be added to one of them.
    """
    for key in PAIR_FEATURE_KEYS:
        if key in pf:
            row[key] = pf[key]

