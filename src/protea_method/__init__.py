"""Pure inference path of PROTEA: KNN, feature compute, apply reranker."""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _distribution_version

from protea_method.anc2vec import Anc2VecIndex, get_index
from protea_method.feature_enricher import (
    ASPECT_CODES,
    NEW_V6_FEATURE_KEYS,
    enrich_v6_features,
)
from protea_method.knn_search import search_knn
from protea_method.lineage import LINEAGE_FEATURE_KEYS, compute_lineage_features
from protea_method.pca_cache import load_or_fit_pca_state
from protea_method.pipeline import (
    PredictConfig,
    PredictDiagnostics,
    load_boosters_by_aspect,
    predict,
    predict_from_neighbours,
)
from protea_method.reranker import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    EMBEDDING_PCA_DIM,
    LABEL_COLUMN,
    NUMERIC_FEATURES,
    apply_reranker,
    fit_embedding_pca,
    infer_active_feature_families,
    load_from_bytes,
    model_from_string,
    prepare_dataset,
)

#: The installed distribution's version: pyproject.toml holds the one version
#: string, and a source tree read without installing it reports "0+unknown".
try:
    __version__ = _distribution_version("protea-method")
except PackageNotFoundError:
    __version__ = "0+unknown"

# Note: ``predict`` exported from the package root is the high-level
# pipeline orchestrator. The lower-level booster-scoring helper with
# the same name is reachable via ``protea_method.reranker.predict``.
__all__ = [
    "ALL_FEATURES",
    "ASPECT_CODES",
    "CATEGORICAL_FEATURES",
    "EMBEDDING_PCA_DIM",
    "LABEL_COLUMN",
    "LINEAGE_FEATURE_KEYS",
    "NEW_V6_FEATURE_KEYS",
    "NUMERIC_FEATURES",
    "Anc2VecIndex",
    "PredictConfig",
    "PredictDiagnostics",
    "__version__",
    "apply_reranker",
    "compute_lineage_features",
    "enrich_v6_features",
    "fit_embedding_pca",
    "get_index",
    "infer_active_feature_families",
    "load_boosters_by_aspect",
    "load_from_bytes",
    "load_or_fit_pca_state",
    "model_from_string",
    "predict",
    "predict_from_neighbours",
    "prepare_dataset",
    "search_knn",
]
