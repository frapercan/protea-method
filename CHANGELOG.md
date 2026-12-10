# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
The public feature schema is SemVer-coordinated with `protea-contracts`; a
breaking change to the schema forces a major bump here and re-training of every
downstream LightGBM booster.

## [Unreleased]

### Documentation

- The README and the docs install the package from the repository, pinned to a
  commit, instead of `pip install protea-method`: the package is not on PyPI
  yet, so the bare name would install whatever someone registers under it.
  The PyPI badge is removed until the first release is published.

### Changed

- The `protea-contracts` pin moves to release 2.0.0 (protea-contracts #58), and the
  optional `protea-backends` pin to the backends commit that pins it (protea-backends
  #55). The contract's feature schema gains the source families of the trees over the
  sources, and its search space `whiten_above_storage_noise`. `ALL_FEATURES`, which
  `prepare_dataset` selects from a training frame, grows from 78 to 135 columns;
  `predict` on a frame without a label aligns to the booster's own features, so a
  booster trained before scores as it did.
- One version string: `pyproject.toml` holds it, `__version__` and the
  documentation read it from the installed distribution, and a test checks the
  changelog's newest release entry against it.

### Added

- The package metadata names its homepage, repository, documentation, changelog
  and issue tracker.

## [0.4.0] - 2026-12-05

The API grows: `predict`'s steps after the retrieval and the fused exact search
are public, so a caller whose neighbours come from another search no longer
reaches into private names.

### Added
- `pipeline.predict_from_neighbours`, also exported from the package root:
  `predict`'s steps after the retrieval (the row context and the votes, the
  boosters per aspect or single, the diagnostics) on neighbour lists found by
  any search, in the shape the retrieval returns (`neighbors_by_aspect`,
  `go_map_by_aspect`). It takes the configuration the neighbours were searched
  with, without a default, and refuses `compute_v6_features=True` by name: the
  v6 features read the query embeddings, which neighbours found elsewhere do
  not carry. It also refuses lists whose aspect keys do not match
  `aspect_separated`, maps keyed differently, and an aspect whose list count is
  not the number of queries, since the lists are paired with the queries by
  position. `NeighboursByAspect` and `GoMapByAspect` name the two shapes.
- `fused_cosine.fused_unified_knn`: the fused exact search as a public
  retrieval, with its contract documented; it is the neighbour step's, with
  the configured self exclusion's margin before the search, its drop after it,
  and the check that the lists match the query accessions.
- `PAIR_FEATURE_KEYS` and `propagate_pair_features` in `pipeline.__all__`;
  both were already public.
- Exquisite Sphinx documentation: narrative guide pages (overview,
  quickstart, LAFA inference flow, own-reference temporal-cutoff design,
  container usage, contributing) alongside the full API autodoc reference.
- `cutoff` module wired into the API reference.
- Optional `docs` Poetry dependency group (sphinx + alabaster) and a
  `docs` CI workflow that builds with warnings treated as errors.
- The self-exclusion rule `"accession_after_retrieval"`, LAFA's own search:
  no margin, the k neighbours retrieved from the bank as it stands, then the
  query's own accession dropped, so a query in the bank keeps k - 1
  neighbours and any other keeps k, at the positions the `"accession"` rule
  gives them. It needs `exclude_self_neighbour=True`, as the contract's
  payloads require.
- `protea_method.fused_cosine`: exact cosine searches over `scipy.sparse` CSR
  rows, alone or fused with other representations of the same proteins.
  `search_sparse_cosine` ranks by the plain cosine (the theme mass: 32,768
  themes, one to about ten per row). `search_standardised_sparse_cosine` ranks
  by the cosine of `z = (f - mean) / sd` over every column (the five-residue
  words: 3,200,000 columns), computed from sparse products by the exact
  expansion `z_q . z_r = F_q diag(w) F_r' - A_q - A_r + C` with
  `w = 1 / sd^2`; the standard deviation is used as given, and PROTEA's word
  statistics already carry their 1e-6 offset. `search_fused_cosine` ranks by
  `1 - sum_i w_i cosine_i` over dense, plain sparse and standardised sparse
  components, summed exactly before the k nearest are chosen; the weights must
  be non-negative and sum to 1 within 1e-9, and are never rescaled, so a fused
  distance can leave `[0, 2]` by about as much as their sum differs from 1. A
  row with no stored value is a zero vector: its cosine with every row is 0
  (alone, a distance of exactly 1). Every sum that decides a neighbour runs in
  float64 in a fixed order, so the neighbours and their distances are
  identical for every block size and worker count (`Blocking`); a dense
  component's BLAS first pass is summed again in order for every pair its
  proven error margin cannot rule out. A sparse query block's postings grow
  with the values it stores, not with the number of columns. With no query
  row, every search returns an empty list, as `search_knn` does.
- `fused_unified_knn` in `protea_method._knn_step`: the fused search in the
  unified neighbour step, the configured self exclusion's margin added before
  the search and its drop applied after it; query accessions that do not
  match the components' query rows are refused.
- `scripts/benchmark_fused_cosine.py`: time and peak memory of the exact
  searches on synthetic rows at the five-residue words' sparsity.
- `scipy` (>= 1.8) as an explicit dependency; it already came in through
  `lightgbm`.

### Changed
- `predict` is the dense retrieval followed by the code
  `predict_from_neighbours` runs, with the v6 features between the votes and
  the boosters. Its rows and diagnostics are identical to the bit to those of
  the previous develop head, 4d47a66e, on every configuration of the test
  fixtures.
- The row context, the votes and the row builder moved unchanged from
  `pipeline.py` to the private `_neighbour_votes`, which keeps `pipeline.py`
  within the smell budget's 800 lines. `pipeline` still exposes
  `_build_row_context` and `_accumulate_votes`, which PROTEA's exact cosine
  paths import until they move to `predict_from_neighbours`.
- The package's `__version__` said 0.0.1; it now matches `pyproject.toml`
  and the documentation's release, and a test keeps the three in sync.
- Deduplicated the lambdarank sigmoid-calibration logic shared by
  `reranker.predict` and `reranker.apply_reranker` into a single
  `_calibrate_scores` helper.
- Aligned the packaged version to the latest release tag.
- Repin `protea-contracts` to `74d329ff`, which adds `extra="forbid"` to the
  base `ProteaPayload` and the `exclude_self_neighbour` field on the retrieval
  payloads. Poetry cannot resolve two revisions of one git dependency, so the
  old pin here held the whole sibling set back and blocked the campaign that
  needs the new field. Nothing in this package constructs or validates a
  `ProteaPayload` subclass, so the stricter base class has no effect on it: the
  only symbols imported from the contracts are the feature-schema constants,
  and those are byte-identical across the two revisions.

### Removed
- Unused `_ensure_text_stream` helper (and its `io` import) from
  `io/loaders.py`; the live copy lives in `io/lafa_tsv.py`.

## [0.3.1] - 2026-06-03

### Added
- Torch GPU KNN backend: chunked `cdist` + `topk` with automatic CPU
  fallback and an OOM-driven chunk-halving retry.
- Minimal Sphinx autodoc scaffold.

### Fixed
- Release CUDA tensors between `_search_torch` calls to bound VRAM growth.

### Changed
- Repin `protea-contracts` from `master` to `main`.

## [0.3.0] - 2026-05-11

### Added
- Production inference path packaged as the slim, standalone LAFA
  submission layer (KNN search, feature enrichment, LightGBM re-ranker
  apply, the `predict` orchestrator).
- LAFA container entrypoint (`method_main.py`) with the standard generic
  flags, 3-column TSV output, and `/app/data` + `/app/output` binds.
- In-container PLM embedder for the self-contained container mode
  (`embed/`), with a disk cache keyed by `(backend_id, fasta_sha256)`.

## [0.2.0] - 2026-05-09

### Added
- Initial extraction of the pure inference modules from PROTEA core into
  a dependency-light package (no FastAPI, no SQLAlchemy, no protea-core).

[Unreleased]: https://github.com/frapercan/protea-method/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/frapercan/protea-method/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/frapercan/protea-method/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/frapercan/protea-method/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/frapercan/protea-method/releases/tag/v0.2.0
