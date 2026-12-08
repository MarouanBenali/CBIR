"""
Module de prétraitement d'images binaires et d'extraction du squelette.

Pipeline de prétraitement justifié pour la base ``Formes`` :
1. Conversion en niveaux de gris : les fichiers JPEG étant encodés sur 3 canaux,
   la luminance suffit pour isoler la silhouette.
2. Détection automatique de polarité et seuillage d'Otsu : corrige les artefacts
   de compression JPEG sur les transitions nettes noir/blanc et garantit une
   convention uniforme (fond = 0, forme = 255).
3. Filtrage par plus grande composante connexe (LCC) : supprime les îlots de
   bruit isolés (ex. composantes parasites de 1 à 20 pixels dans ``bat-4.jpg``,
   ``bat-18.jpg``, ``chopper-17.jpg``).
4. Recadrage serré, redimensionnement homothétique et centrage avec marge noire
   (padding) : normalise l'échelle dans un canevas fixe (160x160 avec 16 px de
   marge) tout en préservant le ratio d'aspect et en évitant toute troncature
   lorsque la silhouette touche le bord (ex. ``bell-5.jpg``).
5. Lissage morphologique (fermeture puis ouverture elliptique 3x3) : régularise
   les micro-entailles de contour pour éviter la génération de barbules parasites
   lors de la squelettisation.
6. Squelettisation topologique de Zhang-Suen et élagage des micro-barbules.
"""

from __future__ import annotations

import cv2
import numpy as np


def load_grayscale(image_path: str) -> np.ndarray:
    """Charge une image depuis le disque en niveaux de gris (uint8)."""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Impossible de lire l'image : {image_path}")
    return img


def keep_largest_component(binary_mask: np.ndarray) -> np.ndarray:
    """Conserve uniquement la composante connexe de plus grande aire."""
    num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    if num_cc <= 1:
        return binary_mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_label = 1 + int(np.argmax(areas))
    return ((labels == largest_label).astype(np.uint8)) * 255


def preprocess_image(
    image_path: str,
    target_size: int = 160,
    pad: int = 16,
    return_steps: bool = False,
) -> np.ndarray | dict[str, np.ndarray]:
    """
    Applique la chaîne complète de prétraitement sur une image binaire/JPEG.

    Args:
        image_path: Chemin vers l'image d'entrée.
        target_size: Taille (carrée) du canevas normalisé en pixels.
        pad: Marge noire minimale autour de la forme sur chaque bord.
        return_steps: Si True, retourne un dictionnaire contenant les étapes
            intermédiaires (utile pour la visualisation et le rapport).

    Returns:
        Masque binaire normalisé (uint8, valeurs 0 ou 255), ou dictionnaire
        des étapes si ``return_steps=True``.
    """
    gray = load_grayscale(image_path)

    # Détection de polarité sur la bordure externe de l'image
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    thresh_mode = cv2.THRESH_BINARY_INV if float(border.mean()) > 127.0 else cv2.THRESH_BINARY
    _, otsu = cv2.threshold(gray, 0, 255, thresh_mode + cv2.THRESH_OTSU)

    # Suppression des artefacts isolés
    lcc = keep_largest_component(otsu)

    ys, xs = np.where(lcc > 0)
    if len(ys) == 0:
        empty = np.zeros((target_size, target_size), dtype=np.uint8)
        if return_steps:
            return {"gray": gray, "otsu": otsu, "lcc": lcc, "normalized": empty}
        return empty

    # Recadrage sur la boîte englobante serrée
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = lcc[y0:y1, x0:x1]

    # Redimensionnement en conservant le ratio d'aspect
    inner = target_size - 2 * pad
    if inner <= 0:
        raise ValueError("pad doit être strictement inférieur à target_size / 2")
    h, w = crop.shape
    scale = inner / float(max(h, w))
    nh = max(1, int(round(h * scale)))
    nw = max(1, int(round(w * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(crop, (nw, nh), interpolation=interp)
    _, resized = cv2.threshold(resized, 127, 255, cv2.THRESH_BINARY)

    # Centrage dans le canevas noir avec padding
    canvas = np.zeros((target_size, target_size), dtype=np.uint8)
    oy = (target_size - nh) // 2
    ox = (target_size - nw) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized

    # Lissage morphologique léger (fermeture puis ouverture)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    smoothed = cv2.morphologyEx(canvas, cv2.MORPH_CLOSE, kernel)
    smoothed = cv2.morphologyEx(smoothed, cv2.MORPH_OPEN, kernel)
    smoothed = keep_largest_component(smoothed)

    if return_steps:
        return {
            "gray": gray,
            "otsu": otsu,
            "lcc": lcc,
            "normalized": smoothed,
        }
    return smoothed


def zhang_suen_thinning(binary_mask: np.ndarray) -> np.ndarray:
    """
    Algorithme d'amincissement itératif de Zhang-Suen (1984).

    Produit un squelette d'épaisseur 1 pixel préservant la 8-connexité et
    la topologie (trous et composantes) de la silhouette.

    Args:
        binary_mask: Masque binaire (0 / 255).

    Returns:
        Squelette binaire (uint8, valeurs 0 ou 1).
    """
    img = (binary_mask > 0).astype(np.uint8)
    img = np.pad(img, 1, mode="constant", constant_values=0)

    changed = True
    while changed:
        changed = False
        for step in (0, 1):
            p2 = img[:-2, 1:-1]
            p3 = img[:-2, 2:]
            p4 = img[1:-1, 2:]
            p5 = img[2:, 2:]
            p6 = img[2:, 1:-1]
            p7 = img[2:, :-2]
            p8 = img[1:-1, :-2]
            p9 = img[:-2, :-2]
            center = img[1:-1, 1:-1]

            neighbors = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            transitions = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            if step == 0:
                cond3 = (p2 * p4 * p6) == 0
                cond4 = (p4 * p6 * p8) == 0
            else:
                cond3 = (p2 * p4 * p8) == 0
                cond4 = (p2 * p6 * p8) == 0

            to_delete = (
                (center == 1)
                & (neighbors >= 2)
                & (neighbors <= 6)
                & (transitions == 1)
                & cond3
                & cond4
            )
            if np.any(to_delete):
                img[1:-1, 1:-1][to_delete] = 0
                changed = True

    return img[1:-1, 1:-1]


def prune_skeleton(skeleton: np.ndarray, iterations: int = 3) -> np.ndarray:
    """
    Élague les micro-barbules (spurs) terminales sur ``iterations`` passes.

    Chaque passe supprime les pixels terminaux (degré 8-connexe == 1),
    réduisant la sensibilité du squelette aux petites irrégularités du bord
    tout en préservant les branches principales.
    """
    pruned = (skeleton > 0).astype(np.uint8)
    for _ in range(iterations):
        ys, xs = np.where(pruned > 0)
        if len(ys) <= 5:
            break
        endpoints = []
        h, w = pruned.shape
        for y, x in zip(ys, xs):
            patch = pruned[max(0, y - 1) : min(h, y + 2), max(0, x - 1) : min(w, x + 2)]
            if int(patch.sum()) - 1 == 1:
                endpoints.append((y, x))
        if not endpoints or len(ys) - len(endpoints) < 5:
            break
        for y, x in endpoints:
            pruned[y, x] = 0
    return pruned
