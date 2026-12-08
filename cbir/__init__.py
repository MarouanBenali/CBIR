"""
Package CBIR (Content-Based Image Retrieval) basé exclusivement sur la forme.

Modules :
    - preprocessing : Binarisation, nettoyage des composantes, normalisation spatiale et squelettisation.
    - contour_descriptors : Descripteurs géométriques et de contour (5 familles, 47 dimensions).
    - skeleton_descriptors : Descripteurs topologiques et métriques du squelette (5 familles, 36 dimensions).
    - indexer : Extraction, normalisation (z-score) et mise en cache de l'index des caractéristiques.
    - search : Moteur de recherche par similarité (distances L2, L1, Cosinus, Canberra).
    - evaluation : Évaluation quantitative leave-one-out (mAP, P@K, R-Precision, Bull's Eye Percentage, Recall@2N).
"""

from .preprocessing import preprocess_image, zhang_suen_thinning, prune_skeleton
from .contour_descriptors import extract_contour_vector
from .skeleton_descriptors import extract_skeleton_vector
from .indexer import CBIRIndex, build_index, load_or_build_index
from .search import CBIRSearchEngine, SearchResult
from .evaluation import evaluate_retrieval, compute_precision_recall_curve, evaluate_per_class

__all__ = [
    "preprocess_image",
    "zhang_suen_thinning",
    "prune_skeleton",
    "extract_contour_vector",
    "extract_skeleton_vector",
    "CBIRIndex",
    "build_index",
    "load_or_build_index",
    "CBIRSearchEngine",
    "SearchResult",
    "evaluate_retrieval",
    "compute_precision_recall_curve",
    "evaluate_per_class",
]
