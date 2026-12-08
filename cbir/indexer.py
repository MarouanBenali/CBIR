"""
Module d'indexation de la base d'images et de gestion des vecteurs de caractéristiques.

Construit pour chaque image :
- un vecteur Forme / Contour (47 dims),
- un vecteur Squelette (36 dims),
- un vecteur Concaténé (83 dims),
ainsi que les empreintes SHA-256 du contenu de chaque fichier image pour une
validation fiable du cache (détection d'ajout, de suppression et de modification).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import time
import numpy as np

from .contour_descriptors import extract_contour_vector
from .preprocessing import preprocess_image
from .skeleton_descriptors import extract_skeleton_vector

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
VALID_FEATURE_TYPES = ("contour", "skeleton", "concat")
INDEX_SCHEMA_VERSION = "2.0"


def infer_class_label(filename: str) -> str:
    """Déduit le nom de classe à partir du préfixe du nom de fichier (ex. 'apple-1.jpg' -> 'apple')."""
    stem = Path(filename).stem
    if "-" in stem:
        return stem.split("-")[0]
    if "_" in stem:
        return stem.split("_")[0]
    return stem


def compute_file_sha256(file_path: str | Path) -> str:
    """Calcule l'empreinte SHA-256 d'un fichier image pour invalider le cache si le contenu change."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_zscore_stats(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Calcule moyenne et écart-type par colonne en protégeant contre la variance nulle."""
    mu = matrix.mean(axis=0)
    sd = matrix.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return mu, sd


def _safe_std(arr: np.ndarray) -> np.ndarray:
    _, sd = compute_zscore_stats(arr)
    return sd


@dataclass
class CBIRIndex:
    """Structure contenant les vecteurs bruts indexés, leurs métadonnées et empreintes."""

    dataset_dir: str
    filenames: list[str]
    filepaths: list[str]
    labels: list[str]
    contour_raw: np.ndarray
    skeleton_raw: np.ndarray
    contour_mean: np.ndarray
    contour_std: np.ndarray
    skeleton_mean: np.ndarray
    skeleton_std: np.ndarray
    file_hashes: list[str] = field(default_factory=list)
    schema_version: str = INDEX_SCHEMA_VERSION
    build_seconds: float = 0.0

    @property
    def concat_raw(self) -> np.ndarray:
        return np.hstack([self.contour_raw, self.skeleton_raw])

    @property
    def concat_mean(self) -> np.ndarray:
        return np.concatenate([self.contour_mean, self.skeleton_mean])

    @property
    def concat_std(self) -> np.ndarray:
        return np.concatenate([self.contour_std, self.skeleton_std])

    def get_raw_matrix(self, feature_type: str) -> np.ndarray:
        """Retourne la matrice brute (N, D) non normalisée pour le type de descripteur demandé."""
        if feature_type not in VALID_FEATURE_TYPES:
            raise ValueError(
                f"Type de descripteur inconnu '{feature_type}'. Choix : {VALID_FEATURE_TYPES}"
            )
        if feature_type == "contour":
            return self.contour_raw.copy()
        if feature_type == "skeleton":
            return self.skeleton_raw.copy()
        return self.concat_raw.copy()

    def get_matrix(self, feature_type: str, normalize: bool = True) -> np.ndarray:
        """
        Retourne la matrice (N, D) pour le type de descripteur demandé.

        Note : Pour une évaluation Leave-One-Out stricte, utiliser
        ``get_raw_matrix`` et calculer les statistiques de normalisation
        uniquement sur la galerie (hors requête).
        """
        mat = self.get_raw_matrix(feature_type)
        if not normalize:
            return mat
        if feature_type == "contour":
            mu, sd = self.contour_mean, self.contour_std
        elif feature_type == "skeleton":
            mu, sd = self.skeleton_mean, self.skeleton_std
        else:
            mu, sd = self.concat_mean, self.concat_std
        return (mat - mu) / sd

    def transform_query_vector(
        self, raw_vec: np.ndarray, feature_type: str, normalize: bool = True
    ) -> np.ndarray:
        """Projette un vecteur requête brut dans l'espace normalisé de la galerie complète."""
        if not normalize:
            return raw_vec.astype(np.float64)
        if feature_type == "contour":
            return (raw_vec - self.contour_mean) / self.contour_std
        if feature_type == "skeleton":
            return (raw_vec - self.skeleton_mean) / self.skeleton_std
        return (raw_vec - self.concat_mean) / self.concat_std

    def extract_raw_query_vector(self, image_path: str, feature_type: str) -> np.ndarray:
        """Prétraite une image requête et en extrait le vecteur brut (non normalisé)."""
        mask = preprocess_image(image_path)
        if feature_type == "contour":
            return extract_contour_vector(mask)
        if feature_type == "skeleton":
            return extract_skeleton_vector(mask)
        if feature_type == "concat":
            return np.concatenate([extract_contour_vector(mask), extract_skeleton_vector(mask)])
        raise ValueError(
            f"Type de descripteur inconnu '{feature_type}'. Choix : {VALID_FEATURE_TYPES}"
        )

    def extract_query_vector(
        self, image_path: str, feature_type: str, normalize: bool = True
    ) -> np.ndarray:
        """Prétraite une image requête et en extrait le vecteur (éventuellement normalisé)."""
        raw = self.extract_raw_query_vector(image_path, feature_type)
        return self.transform_query_vector(raw, feature_type, normalize=normalize)

    def save(self, cache_path: str | Path) -> None:
        """Sauvegarde l'index complet et les empreintes de fichiers au format .npz."""
        np.savez_compressed(
            str(cache_path),
            schema_version=np.array([self.schema_version]),
            dataset_dir=np.array([self.dataset_dir]),
            filenames=np.array(self.filenames),
            filepaths=np.array(self.filepaths),
            labels=np.array(self.labels),
            file_hashes=np.array(self.file_hashes),
            contour_raw=self.contour_raw,
            skeleton_raw=self.skeleton_raw,
            contour_mean=self.contour_mean,
            contour_std=self.contour_std,
            skeleton_mean=self.skeleton_mean,
            skeleton_std=self.skeleton_std,
            build_seconds=np.array([self.build_seconds]),
        )

    @classmethod
    def load(cls, cache_path: str | Path) -> "CBIRIndex":
        """Charge un index préalablement sauvegardé."""
        data = np.load(str(cache_path), allow_pickle=False)
        schema_version = str(data["schema_version"][0]) if "schema_version" in data else "1.0"
        file_hashes = data["file_hashes"].tolist() if "file_hashes" in data else []
        return cls(
            dataset_dir=str(data["dataset_dir"][0]),
            filenames=data["filenames"].tolist(),
            filepaths=data["filepaths"].tolist(),
            labels=data["labels"].tolist(),
            contour_raw=data["contour_raw"],
            skeleton_raw=data["skeleton_raw"],
            contour_mean=data["contour_mean"],
            contour_std=data["contour_std"],
            skeleton_mean=data["skeleton_mean"],
            skeleton_std=data["skeleton_std"],
            file_hashes=file_hashes,
            schema_version=schema_version,
            build_seconds=float(data["build_seconds"][0]),
        )


def _scan_dataset_files(dataset_path: Path) -> list[Path]:
    return sorted(
        p
        for p in dataset_path.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def build_index(
    dataset_dir: str | Path = "Formes",
    cache_path: str | Path | None = None,
    verbose: bool = False,
) -> CBIRIndex:
    """Parcourt le dossier d'images, extrait les descripteurs et construit l'index."""
    dataset_path = Path(dataset_dir)
    if not dataset_path.is_dir():
        raise FileNotFoundError(f"Dossier introuvable : {dataset_path}")

    files = _scan_dataset_files(dataset_path)
    if not files:
        raise ValueError(f"Aucune image trouvée dans {dataset_path}")

    t0 = time.perf_counter()
    filenames: list[str] = []
    filepaths: list[str] = []
    labels: list[str] = []
    file_hashes: list[str] = []
    contour_list: list[np.ndarray] = []
    skeleton_list: list[np.ndarray] = []

    for i, fpath in enumerate(files, start=1):
        mask = preprocess_image(str(fpath))
        c_vec = extract_contour_vector(mask)
        s_vec = extract_skeleton_vector(mask)
        filenames.append(fpath.name)
        filepaths.append(str(fpath))
        labels.append(infer_class_label(fpath.name))
        file_hashes.append(compute_file_sha256(fpath))
        contour_list.append(c_vec)
        skeleton_list.append(s_vec)
        if verbose and (i % 30 == 0 or i == len(files)):
            print(f"  Indexation : {i}/{len(files)} images traitées...")

    contour_raw = np.vstack(contour_list)
    skeleton_raw = np.vstack(skeleton_list)
    elapsed = time.perf_counter() - t0

    c_mu, c_sd = compute_zscore_stats(contour_raw)
    s_mu, s_sd = compute_zscore_stats(skeleton_raw)

    index = CBIRIndex(
        dataset_dir=str(dataset_path.resolve()),
        filenames=filenames,
        filepaths=filepaths,
        labels=labels,
        contour_raw=contour_raw,
        skeleton_raw=skeleton_raw,
        contour_mean=c_mu,
        contour_std=c_sd,
        skeleton_mean=s_mu,
        skeleton_std=s_sd,
        file_hashes=file_hashes,
        schema_version=INDEX_SCHEMA_VERSION,
        build_seconds=elapsed,
    )

    if cache_path is not None:
        index.save(cache_path)

    return index


def load_or_build_index(
    dataset_dir: str | Path = "Formes",
    cache_path: str | Path = ".cbir_index.npz",
    force_rebuild: bool = False,
    verbose: bool = False,
) -> CBIRIndex:
    """
    Charge l'index depuis le cache s'il est strictement à jour, sinon le reconstruit.

    Vérifie : la version du schéma d'extraction, la liste exacte des fichiers et
    l'empreinte SHA-256 de chaque fichier image.
    """
    cache = Path(cache_path)
    dataset_path = Path(dataset_dir)
    if not force_rebuild and cache.is_file() and dataset_path.is_dir():
        try:
            idx = CBIRIndex.load(cache)
            current_files = _scan_dataset_files(dataset_path)
            current_names = [p.name for p in current_files]
            if (
                idx.schema_version == INDEX_SCHEMA_VERSION
                and idx.filenames == current_names
                and len(idx.file_hashes) == len(current_files)
            ):
                current_hashes = [compute_file_sha256(p) for p in current_files]
                if idx.file_hashes == current_hashes:
                    return idx
        except Exception:
            pass
    return build_index(dataset_dir=dataset_dir, cache_path=cache, verbose=verbose)
