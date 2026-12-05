pipeline
========

End-to-end inference orchestrator. Wires the KNN search, feature
enrichment (alignment, taxonomy, Anc2Vec, lineage), and LightGBM re-ranker into the single ``predict``
function. Supports both unified KNN and aspect-separated KNN modes via
``PredictConfig.aspect_separated``.

``predict`` is a retrieval followed by the steps that read its neighbour lists.
``predict_from_neighbours`` runs those steps on lists found by another search,
such as :func:`protea_method.fused_cosine.fused_unified_knn`, through the same
code; it refuses the v6 features, which read the query embeddings.

.. automodule:: protea_method.pipeline
   :members:
   :undoc-members:
   :show-inheritance:
   :no-index:
