"""
Moteur de recherche d'images par le contenu (CBIR).

Distances supportées :
- ``euclidean`` : Distance euclidienne (norme L2)
- ``manhattan`` : Distance de Manhattan / Cityblock (norme L1)
- ``cosine``    : Distance cosinus (1 - cos(theta), soit une similarité cosinus exacte dans [-1, 1])
- ``canberra``  : Distance de Canberra

Interprétation des scores :
- Pour ``cosine``, ``similarity_score`` est la **similarité cosinus exacte**
  ``1 - distance`` dans ``[-1, 1]``.
- Pour ``euclidean``, ``manhattan`` et ``canberra``, ``similarity_score`` est un
  **score indicatif monotone** ``1 / (1 + distance / échelle)`` dans ``(0, 1]``.
  Ce score n'est ni une probabilité ni un pourcentage calibré : le classement
  repose exclusivement sur la distance croissante.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist

from .indexer import CBIRIndex, compute_zscore_stats

METRIC_MAP: dict[str, str] = {
    "euclidean": "euclidean",
    "l2": "euclidean",
    "manhattan": "cityblock",
    "cityblock": "cityblock",
    "l1": "cityblock",
    "cosine": "cosine",
    "canberra": "canberra",
}

VALID_METRICS = ("euclidean", "manhattan", "cosine", "canberra")


def resolve_metric(metric: str) -> str:
    """Normalise le nom de métrique vers l'identifiant scipy."""
    key = metric.strip().lower()
    if key not in METRIC_MAP:
        raise ValueError(f"Distance inconnue '{metric}'. Choix : {VALID_METRICS}")
    return METRIC_MAP[key]


def compute_pairwise_distances(matrix: np.ndarray, metric: str = "cosine") -> np.ndarray:
    """Calcule la matrice complète de distances NxN avec diagonale infinie."""
    scipy_metric = resolve_metric(metric)
    dists = cdist(matrix, matrix, metric=scipy_metric)
    np.fill_diagonal(dists, np.inf)
    return dists


def compute_similarity_score(distance: float, scipy_metric: str, dim: int) -> tuple[float, str]:
    """
    Calcule le score de similarité associé à une distance.

    Returns:
        Tuple (similarity_score, score_kind) où ``score_kind`` vaut
        ``'cosine_similarity'`` pour cosine et ``'indicative_score'`` sinon.
    """
    if scipy_metric == "cosine":
        return float(1.0 - distance), "cosine_similarity"
    scale = float(np.sqrt(max(1, dim))) if scipy_metric == "euclidean" else float(max(1, dim))
    return float(1.0 / (1.0 + distance / scale)), "indicative_score"


@dataclass
class SearchResult:
    """Résultat individuel retourné par une requête CBIR."""

    rank: int
    filename: str
    filepath: str
    label: str
    distance: float
    similarity_score: float
    score_kind: str = "indicative_score"
    is_relevant: bool | None = None


class CBIRSearchEngine:
    """Moteur de recherche par similarité de forme sur un ``CBIRIndex``."""

    def __init__(self, index: CBIRIndex, normalize: bool = True) -> None:
        self.index = index
        self.normalize = normalize

    def search(
        self,
        query: str | Path,
        feature_type: str = "concat",
        metric: str = "cosine",
        top_k: int = 10,
        exclude_self: bool = True,
    ) -> tuple[str, str | None, list[SearchResult]]:
        """
        Recherche les ``top_k`` images les plus similaires à ``query``.

        Retourne ``(query_name, query_label, results)`` :

        - requête **interne** (``query`` appartient à l'index) : ``query_label``
          est la vraie classe Ground Truth, la normalisation z-score est calculée
          strictement sur la galerie restante (Leave-One-Out) et chaque résultat
          porte ``is_relevant`` (booléen) ;
        - requête **externe** (image absente du dataset) : ``query_label`` vaut
          ``None`` (aucune classe n'est déduite du nom de fichier) et chaque
          résultat porte ``is_relevant=None`` (aucune évaluation possible).
        """
        query_str = str(query)
        query_name = Path(query_str).name
        raw_matrix = self.index.get_raw_matrix(feature_type)
        n_total = raw_matrix.shape[0]

        query_idx: int | None = None
        if query_name in self.index.filenames and (
            query_str == query_name
            or Path(query_str).resolve()
            == Path(self.index.filepaths[self.index.filenames.index(query_name)]).resolve()
        ):
            query_idx = self.index.filenames.index(query_name)
            q_raw = raw_matrix[query_idx : query_idx + 1]
            query_label: str | None = self.index.labels[query_idx]
        else:
            q_path = Path(query_str)
            if not q_path.is_file():
                candidate = Path(self.index.dataset_dir) / query_str
                if candidate.is_file():
                    q_path = candidate
                else:
                    raise FileNotFoundError(f"Image requête introuvable : {query_str}")
            q_raw = self.index.extract_raw_query_vector(str(q_path), feature_type).reshape(1, -1)
            # Requête externe : aucune classe Ground Truth connue. On n'infère
            # JAMAIS de classe à partir du nom de fichier (souvent un nom
            # temporaire de téléversement). query_label reste donc None, ce qui
            # neutralise la pertinence (is_relevant=None) et toute métrique.
            query_label = None

        if exclude_self and query_idx is not None:
            gallery_mask = np.ones(n_total, dtype=bool)
            gallery_mask[query_idx] = False
            gallery_indices = np.flatnonzero(gallery_mask)
            gallery_raw = raw_matrix[gallery_mask]
        else:
            gallery_indices = np.arange(n_total)
            gallery_raw = raw_matrix

        if self.normalize:
            mu, sd = compute_zscore_stats(gallery_raw)
            db_vecs = (gallery_raw - mu) / sd
            q_vec = (q_raw - mu) / sd
        else:
            db_vecs = gallery_raw
            q_vec = q_raw

        scipy_metric = resolve_metric(metric)
        dists = cdist(q_vec, db_vecs, metric=scipy_metric)[0]

        order = np.argsort(dists)
        valid_order = [int(j) for j in order if np.isfinite(dists[j])][:top_k]

        dim = max(1, db_vecs.shape[1])
        results: list[SearchResult] = []
        for rank, g_pos in enumerate(valid_order, start=1):
            idx = int(gallery_indices[g_pos])
            d = float(dists[g_pos])
            sim_score, score_kind = compute_similarity_score(d, scipy_metric, dim)
            lbl = self.index.labels[idx]
            rel = (lbl == query_label) if query_label is not None else None
            results.append(
                SearchResult(
                    rank=rank,
                    filename=self.index.filenames[idx],
                    filepath=self.index.filepaths[idx],
                    label=lbl,
                    distance=d,
                    similarity_score=sim_score,
                    score_kind=score_kind,
                    is_relevant=rel,
                )
            )
        return query_name, query_label, results
