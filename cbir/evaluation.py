"""
Module d'évaluation quantitative du système CBIR (protocole Leave-One-Out strict).

Protocole strict sans fuite statistique :
    Pour chaque image requête i :
    1. Exclure i de la galerie (N - 1 images).
    2. Calculer moyenne et écart-type (z-score) uniquement sur la galerie (sans étiquettes).
    3. Normaliser la galerie et la requête i avec ces statistiques de galerie.
    4. Calculer les distances et trier la galerie par ordre croissant.
    5. Évaluer les métriques de recherche d'information.

Métriques calculées :
- mAP (Mean Average Precision)
- Precision@K (P@1, P@5, P@10)
- R-Precision
- Bull's Eye Percentage (MPEG-7) : voisins pertinents parmi les 2N premiers /
  nombre d'images effectivement récupérées (min(2N, taille de la galerie)).
- Recall@2N : voisins pertinents parmi les 2N premiers / (N - 1), où N est le
  nombre d'images de la classe de la requête (métrique de rappel, distincte du
  Bull's Eye Percentage).
"""

from __future__ import annotations

from collections import Counter
import numpy as np
from scipy.spatial.distance import cdist

from .indexer import CBIRIndex, compute_zscore_stats
from .search import resolve_metric


def leave_one_out_query_ranking(
    raw_matrix: np.ndarray,
    query_idx: int,
    metric: str = "cosine",
    normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Exécute une requête Leave-One-Out stricte pour l'indice ``query_idx``.

    La moyenne et l'écart-type de standardisation sont calculés exclusivement
    sur les N - 1 vecteurs de la galerie, sans aucune utilisation des étiquettes
    de classe.

    Returns:
        Tuple (gallery_indices_sorted, distances_sorted).
    """
    n_total = raw_matrix.shape[0]
    gallery_mask = np.ones(n_total, dtype=bool)
    gallery_mask[query_idx] = False
    gallery_indices = np.flatnonzero(gallery_mask)
    gallery_raw = raw_matrix[gallery_mask]
    query_raw = raw_matrix[query_idx : query_idx + 1]

    if normalize:
        mu, sd = compute_zscore_stats(gallery_raw)
        gallery_vecs = (gallery_raw - mu) / sd
        query_vec = (query_raw - mu) / sd
    else:
        gallery_vecs = gallery_raw
        query_vec = query_raw

    scipy_metric = resolve_metric(metric)
    dists = cdist(query_vec, gallery_vecs, metric=scipy_metric)[0]
    order = np.argsort(dists)
    return gallery_indices[order], dists[order]


def bulls_eye_score(rel: np.ndarray, n_class: int) -> float:
    """
    Bull's Eye Percentage (MPEG-7) à partir d'un classement de galerie.

    Soit N le nombre total d'images de la classe de la requête (requête incluse).
    On considère les ``2N`` premiers éléments du classement de galerie (la requête
    est déjà exclue de la galerie en Leave-One-Out). Le score est le ratio :

        Bull's Eye = (voisins pertinents parmi les 2N premiers) / (nombre récupéré)

    où ``nombre récupéré = min(2N, taille de la galerie)``.

    Note : ceci est une précision au seuil 2N, à ne pas confondre avec le
    rappel ``Recall@2N`` (voir :func:`recall_at_2n`).

    Args:
        rel: Vecteur binaire (1 = pertinent, 0 = non) du classement de galerie,
            du plus proche au plus lointain.
        n_class: Nombre total d'images de la classe de la requête.

    Returns:
        Score dans ``[0, 1]``.
    """
    k = min(2 * n_class, len(rel))
    if k <= 0:
        return 0.0
    return float(rel[:k].sum() / k)


def recall_at_2n(rel: np.ndarray, n_class: int) -> float:
    """
    Recall@2N à partir d'un classement de galerie.

        Recall@2N = (voisins pertinents parmi les 2N premiers) / (N - 1)

    Le dénominateur ``N - 1`` correspond au nombre total de cibles pertinentes
    disponibles dans la galerie (toute la classe sauf la requête). Il s'agit bien
    d'un rappel, distinct du Bull's Eye Percentage.

    Args:
        rel: Vecteur binaire du classement de galerie.
        n_class: Nombre total d'images de la classe de la requête.

    Returns:
        Score dans ``[0, 1]``.
    """
    rel_total = n_class - 1
    if rel_total <= 0:
        return 0.0
    k = min(2 * n_class, len(rel))
    return float(rel[:k].sum() / rel_total)


def evaluate_retrieval(
    index: CBIRIndex,
    feature_type: str = "concat",
    metric: str = "cosine",
    normalize: bool = True,
) -> dict[str, float | int]:
    """Évalue la qualité globale de recherche en Leave-One-Out strict."""
    raw_mat = index.get_raw_matrix(feature_type)
    labels = index.labels
    class_counts = Counter(labels)
    n = len(labels)

    aps: list[float] = []
    p1s: list[float] = []
    p5s: list[float] = []
    p10s: list[float] = []
    r_precs: list[float] = []
    bullseyes: list[float] = []
    recalls_2n: list[float] = []

    for i in range(n):
        c = labels[i]
        rel_total = class_counts[c] - 1
        if rel_total <= 0:
            # Classe singleton (ex. car-01.jpg) : aucune autre cible pertinente
            continue

        order, _ = leave_one_out_query_ranking(raw_mat, i, metric=metric, normalize=normalize)
        rel = np.array([1 if labels[int(j)] == c else 0 for j in order], dtype=np.float64)

        cum_rel = np.cumsum(rel)
        precisions = cum_rel / np.arange(1, len(rel) + 1)
        ap = float(np.sum(precisions * rel) / rel_total)
        aps.append(ap)

        p1s.append(float(rel[0]))
        p5s.append(float(rel[:5].mean()))
        p10s.append(float(rel[:10].mean()))
        r_precs.append(float(rel[:rel_total].mean()))

        # N = nombre total d'images de la classe de la requête.
        n_class = class_counts[c]
        bullseyes.append(bulls_eye_score(rel, n_class))
        recalls_2n.append(recall_at_2n(rel, n_class))

    return {
        "n_total": n,
        "n_queries": len(aps),
        "mAP": float(np.mean(aps)),
        "P@1": float(np.mean(p1s)),
        "P@5": float(np.mean(p5s)),
        "P@10": float(np.mean(p10s)),
        "R-Precision": float(np.mean(r_precs)),
        "BullsEye": float(np.mean(bullseyes)),
        "Recall@2N": float(np.mean(recalls_2n)),
    }


def evaluate_per_class(
    index: CBIRIndex,
    feature_type: str = "concat",
    metric: str = "cosine",
    normalize: bool = True,
) -> dict[str, dict[str, float | int]]:
    """Calcule mAP, P@1, P@5, Bull's Eye Percentage et Recall@2N par classe (LOO strict)."""
    raw_mat = index.get_raw_matrix(feature_type)
    labels = index.labels
    class_counts = Counter(labels)

    results: dict[str, dict[str, float | int]] = {}
    for cls_name in sorted(class_counts):
        total_cls = class_counts[cls_name]
        rel_total = total_cls - 1
        if rel_total <= 0:
            continue

        indices = [i for i, lbl in enumerate(labels) if lbl == cls_name]
        aps, p1s, p5s, bullseyes, recalls_2n = [], [], [], [], []
        for i in indices:
            order, _ = leave_one_out_query_ranking(raw_mat, i, metric=metric, normalize=normalize)
            rel = np.array([1 if labels[int(j)] == cls_name else 0 for j in order], dtype=np.float64)
            cum_rel = np.cumsum(rel)
            precisions = cum_rel / np.arange(1, len(rel) + 1)
            aps.append(float(np.sum(precisions * rel) / rel_total))
            p1s.append(float(rel[0]))
            p5s.append(float(rel[:5].mean()))
            bullseyes.append(bulls_eye_score(rel, total_cls))
            recalls_2n.append(recall_at_2n(rel, total_cls))

        results[cls_name] = {
            "count": total_cls,
            "mAP": float(np.mean(aps)),
            "P@1": float(np.mean(p1s)),
            "P@5": float(np.mean(p5s)),
            "BullsEye": float(np.mean(bullseyes)),
            "Recall@2N": float(np.mean(recalls_2n)),
        }
    return results


def compute_precision_recall_curve(
    index: CBIRIndex,
    feature_type: str = "concat",
    metric: str = "cosine",
    normalize: bool = True,
    n_points: int = 11,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcule la courbe Précision-Rappel interpolée (11 points standard, LOO strict)."""
    raw_mat = index.get_raw_matrix(feature_type)
    labels = index.labels
    class_counts = Counter(labels)

    recall_grid = np.linspace(0.0, 1.0, n_points)
    interp_precisions: list[np.ndarray] = []

    for i, c in enumerate(labels):
        rel_total = class_counts[c] - 1
        if rel_total <= 0:
            continue
        order, _ = leave_one_out_query_ranking(raw_mat, i, metric=metric, normalize=normalize)
        rel = np.array([1 if labels[int(j)] == c else 0 for j in order], dtype=np.float64)
        cum_rel = np.cumsum(rel)
        precisions = cum_rel / np.arange(1, len(rel) + 1)
        recalls = cum_rel / rel_total

        curve = np.zeros(n_points, dtype=np.float64)
        for k, r_thr in enumerate(recall_grid):
            mask = recalls >= r_thr
            curve[k] = float(precisions[mask].max()) if np.any(mask) else 0.0
        interp_precisions.append(curve)

    return recall_grid, np.mean(interp_precisions, axis=0)
