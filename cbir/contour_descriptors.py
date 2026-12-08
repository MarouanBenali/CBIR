"""
Descripteurs de forme et de contour (5 familles, 47 dimensions au total).

Descripteurs implémentés (propriétés théoriques vs comportement discret) :
1. Indices géométriques région/contour (6 dims) :
   Circularité (4*pi*A/P^2), Solidité (A/A_conv), Convexité (P_conv/P),
   Rectangularité orientée (A/A_minRect), Ratio d'aspect minimal, Excentricité.
2. Moments invariants de Hu (7 dims) :
   Transformation logarithmique signée des 7 moments invariants de Hu (1962).
   Invariants en translation, échelle et rotation propre (h7 change de signe
   sous réflexion/symétrie miroir).
3. Descripteurs de Fourier du contour (16 dims) :
   Magnitudes normalisées L2 des 16 basses fréquences complexes (k = 1..8 et -8..-1)
   calculées sur le contour ré-échantillonné uniformément à 128 points.
4. Signature radiale normalisée (10 dims) :
   Écart-type, asymétrie (skewness), aplatissement (kurtosis), rapport min/max
   des distances centroïde-contour + histogramme normalisé sur 6 classes.
5. Histogramme de courbure locale multi-échelle (8 dims) :
   Moyenne et écart-type normalisés des angles de rotation tangents (pas=4 sur
   128 points, soit 1/32 du périmètre) + histogramme sur 6 classes dans [0, pi].

Remarque sur l'invariance en espace raster :
   En géométrie continue, ces 5 familles sont invariantes en translation,
   homothétie et rotation. Sur images discrètes (grilles de pixels), le
   périmètre, la courbure locale et les moments d'ordre élevé (h4..h7) ne sont
   qu'approximativement invariants en raison de la quantification spatiale et
   des effets d'escalier lors des rotations non multiples de 90°.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.stats import kurtosis, skew


CONTOUR_FEATURE_NAMES: list[str] = (
    [
        "geom_circularity",
        "geom_solidity",
        "geom_convexity",
        "geom_rectangularity",
        "geom_aspect_inv",
        "geom_eccentricity",
    ]
    + [f"hu_{i}" for i in range(1, 8)]
    + [f"fourier_pos_{k}" for k in range(1, 9)]
    + [f"fourier_neg_{k}" for k in range(1, 9)]
    + [
        "radial_std",
        "radial_skew",
        "radial_kurtosis",
        "radial_minmax",
    ]
    + [f"radial_hist_{i}" for i in range(6)]
    + ["curv_mean", "curv_std"]
    + [f"curv_hist_{i}" for i in range(6)]
)


def log_hu_moments(moments: dict[str, float]) -> np.ndarray:
    """Calcule les 7 moments de Hu avec compression logarithmique signée."""
    hu = cv2.HuMoments(moments).flatten()
    out = np.zeros_like(hu, dtype=np.float64)
    for i, val in enumerate(hu):
        if abs(val) > 1e-30:
            out[i] = -np.sign(val) * np.log10(abs(val))
    return out


def resample_contour(contour: np.ndarray, n_points: int = 128) -> np.ndarray:
    """Ré-échantillonne un contour fermé à ``n_points`` équidistants en abscisse curviligne."""
    pts = contour.reshape(-1, 2).astype(np.float64)
    if len(pts) < 2:
        return np.repeat(pts[:1], n_points, axis=0)
    pts_closed = np.vstack([pts, pts[0]])
    diffs = np.diff(pts_closed, axis=0)
    seg_lens = np.sqrt((diffs ** 2).sum(axis=1))
    cum_len = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(cum_len[-1])
    if total_len < 1e-8:
        return np.repeat(pts[:1], n_points, axis=0)
    targets = np.linspace(0.0, total_len, n_points, endpoint=False)
    rx = np.interp(targets, cum_len, pts_closed[:, 0])
    ry = np.interp(targets, cum_len, pts_closed[:, 1])
    return np.column_stack([rx, ry])


def compute_geometric_indices(
    contour: np.ndarray, moments: dict[str, float]
) -> np.ndarray:
    """Descripteur 1 : 6 indices géométriques globaux (région + enveloppe convexe)."""
    area = float(cv2.contourArea(contour))
    perim = float(cv2.arcLength(contour, True))
    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    hull_perim = float(cv2.arcLength(hull, True))

    circularity = (4.0 * np.pi * area) / (perim ** 2 + 1e-8)
    solidity = area / (hull_area + 1e-8)
    convexity = hull_perim / (perim + 1e-8)

    rect = cv2.minAreaRect(contour)
    rw, rh = rect[1]
    rect_area = max(float(rw * rh), 1e-8)
    rectangularity = area / rect_area
    aspect_inv = min(rw, rh) / (max(rw, rh) + 1e-8)

    m00 = moments["m00"] + 1e-8
    mu20 = moments["mu20"] / m00
    mu02 = moments["mu02"] / m00
    mu11 = moments["mu11"] / m00
    common = np.sqrt(4.0 * mu11 ** 2 + (mu20 - mu02) ** 2)
    lambda1 = 0.5 * (mu20 + mu02 + common)
    lambda2 = max(0.0, 0.5 * (mu20 + mu02 - common))
    eccentricity = np.sqrt(max(0.0, 1.0 - lambda2 / (lambda1 + 1e-8)))

    return np.array(
        [circularity, solidity, convexity, rectangularity, aspect_inv, eccentricity],
        dtype=np.float64,
    )


def compute_fourier_descriptors(
    resampled_pts: np.ndarray, moments: dict[str, float], n_harmonics: int = 8
) -> np.ndarray:
    """Descripteur 3 : Descripteurs de Fourier complexes du contour (16 dims)."""
    m00 = moments["m00"] + 1e-8
    cx = moments["m10"] / m00
    cy = moments["m01"] / m00
    centered = resampled_pts - np.array([cx, cy], dtype=np.float64)
    z = centered[:, 0] + 1j * centered[:, 1]
    fft_vals = np.fft.fft(z)
    mags = np.abs(fft_vals)

    pos = mags[1 : 1 + n_harmonics]
    neg = mags[-n_harmonics:][::-1]
    ac_norm = np.sqrt(float(np.sum(mags[1:] ** 2))) + 1e-8
    return np.concatenate([pos, neg]) / ac_norm


def compute_radial_signature(
    resampled_pts: np.ndarray, moments: dict[str, float], n_bins: int = 6
) -> np.ndarray:
    """Descripteur 4 : Signature radiale normalisée centroïde-contour (10 dims)."""
    m00 = moments["m00"] + 1e-8
    cx = moments["m10"] / m00
    cy = moments["m01"] / m00
    centered = resampled_pts - np.array([cx, cy], dtype=np.float64)
    radii = np.sqrt((centered ** 2).sum(axis=1))

    r_mean = float(radii.mean()) + 1e-8
    r_norm = radii / r_mean
    r_std = float(r_norm.std())
    r_skew = float(skew(r_norm)) if r_std > 1e-6 else 0.0
    r_kurt = float(kurtosis(r_norm)) if r_std > 1e-6 else 0.0
    r_minmax = float(radii.min()) / (float(radii.max()) + 1e-8)

    r_scaled = radii / (float(radii.max()) + 1e-8)
    r_hist, _ = np.histogram(r_scaled, bins=n_bins, range=(0.0, 1.0))
    r_hist = r_hist.astype(np.float64) / (r_hist.sum() + 1e-8)

    return np.concatenate([[r_std, r_skew, r_kurt, r_minmax], r_hist])


def compute_curvature_histogram(
    resampled_pts: np.ndarray, step: int = 4, n_bins: int = 6
) -> np.ndarray:
    """Descripteur 5 : Histogramme des angles de courbure locale multi-échelle (8 dims)."""
    v1 = resampled_pts - np.roll(resampled_pts, step, axis=0)
    v2 = np.roll(resampled_pts, -step, axis=0) - resampled_pts
    n1 = np.linalg.norm(v1, axis=1) + 1e-8
    n2 = np.linalg.norm(v2, axis=1) + 1e-8
    cos_a = np.clip(np.sum(v1 * v2, axis=1) / (n1 * n2), -1.0, 1.0)
    angles = np.arccos(cos_a)

    ang_hist, _ = np.histogram(angles, bins=n_bins, range=(0.0, np.pi))
    ang_hist = ang_hist.astype(np.float64) / (ang_hist.sum() + 1e-8)
    return np.concatenate([[float(angles.mean()) / np.pi, float(angles.std()) / np.pi], ang_hist])


def extract_contour_vector(
    mask: np.ndarray, return_groups: bool = False
) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Extrait le vecteur complet de caractéristiques Forme/Contour (47 dimensions).

    Args:
        mask: Masque binaire normalisé (0 / 255).
        return_groups: Si True, retourne également le dictionnaire des 5 sous-vecteurs.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        zero_vec = np.zeros(len(CONTOUR_FEATURE_NAMES), dtype=np.float64)
        if return_groups:
            return zero_vec, {}
        return zero_vec

    main_contour = max(contours, key=cv2.contourArea)
    moments = cv2.moments(mask, binaryImage=True)
    resampled = resample_contour(main_contour, n_points=128)

    geom = compute_geometric_indices(main_contour, moments)
    hu = log_hu_moments(moments)
    fourier = compute_fourier_descriptors(resampled, moments, n_harmonics=8)
    radial = compute_radial_signature(resampled, moments, n_bins=6)
    curvature = compute_curvature_histogram(resampled, step=4, n_bins=6)

    vector = np.concatenate([geom, hu, fourier, radial, curvature]).astype(np.float64)
    if return_groups:
        groups = {
            "geometric_indices": geom,
            "hu_moments": hu,
            "fourier_descriptors": fourier,
            "radial_signature": radial,
            "curvature_histogram": curvature,
        }
        return vector, groups
    return vector
