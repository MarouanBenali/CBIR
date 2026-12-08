"""Tests unitaires et d'intégration complets pour le système CBIR basé sur la forme."""

from __future__ import annotations

from pathlib import Path
import shutil
import tempfile
import cv2
import numpy as np
import pytest

from cbir.contour_descriptors import CONTOUR_FEATURE_NAMES, extract_contour_vector
from cbir.evaluation import (
    bulls_eye_score,
    compute_precision_recall_curve,
    evaluate_per_class,
    evaluate_retrieval,
    leave_one_out_query_ranking,
    recall_at_2n,
)
from cbir.indexer import CBIRIndex, compute_zscore_stats, load_or_build_index
from cbir.preprocessing import preprocess_image, prune_skeleton, zhang_suen_thinning
from cbir.search import CBIRSearchEngine
from cbir.skeleton_descriptors import (
    SKELETON_FEATURE_NAMES,
    analyze_skeleton_graph,
    compute_geodesic_histogram,
    extract_skeleton_vector,
)


ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "Formes"


def _make_synthetic_l_shape(
    size: int = 160,
    angle: float = 0.0,
    scale: float = 1.0,
    shift: tuple[int, int] = (0, 0),
) -> np.ndarray:
    canvas = np.zeros((size, size), dtype=np.uint8)
    w1, h1 = max(4, int(round(22 * scale))), max(10, int(round(70 * scale)))
    w2, h2 = max(10, int(round(50 * scale))), max(4, int(round(20 * scale)))
    cx, cy = size // 2 + shift[0], size // 2 + shift[1]
    ox = int(round(25 * scale))
    cv2.rectangle(canvas, (cx - ox, cy - h1 // 2), (cx - ox + w1, cy + h1 // 2), 255, -1)
    cv2.rectangle(canvas, (cx - ox, cy + h1 // 2 - h2), (cx - ox + w2, cy + h1 // 2), 255, -1)
    if angle != 0.0:
        mat = cv2.getRotationMatrix2D((size / 2, size / 2), angle, 1.0)
        canvas = cv2.warpAffine(canvas, mat, (size, size), flags=cv2.INTER_NEAREST)
    return canvas


def _make_thinned_shape(kind: str, angle: float = 0.0, size: int = 120) -> np.ndarray:
    m = np.zeros((size, size), dtype=np.uint8)
    c = size // 2
    if kind == "line":
        cv2.line(m, (20, c), (size - 20, c), 255, 8)
    elif kind == "L":
        cv2.line(m, (35, 25), (35, 85), 255, 8)
        cv2.line(m, (35, 85), (95, 85), 255, 8)
    elif kind == "T":
        cv2.line(m, (25, 35), (95, 35), 255, 10)
        cv2.line(m, (c, 35), (c, 95), 255, 10)
    elif kind == "Y":
        cv2.line(m, (c, c), (c, 100), 255, 10)
        cv2.line(m, (c, c), (28, 25), 255, 10)
        cv2.line(m, (c, c), (92, 25), 255, 10)
    elif kind == "X":
        cv2.line(m, (25, 25), (95, 95), 255, 10)
        cv2.line(m, (25, 95), (95, 25), 255, 10)
    elif kind == "ring":
        cv2.circle(m, (c, c), 35, 255, 10)
    else:
        raise ValueError(kind)

    if angle != 0.0:
        mat = cv2.getRotationMatrix2D((c, c), angle, 1.0)
        m = cv2.warpAffine(m, mat, (size, size), flags=cv2.INTER_NEAREST)
    return prune_skeleton(zhang_suen_thinning(m), iterations=3)


# --- Tests de prétraitement et squelettisation ---


def test_preprocessing_removes_noise_and_normalizes_size():
    mask = preprocess_image(str(DATASET_DIR / "bat-4.jpg"), target_size=160, pad=16)
    assert mask.shape == (160, 160)
    assert set(np.unique(mask)).issubset({0, 255})
    num_cc, _, _, _ = cv2.connectedComponentsWithStats(mask)
    assert num_cc == 2  # fond + exactement 1 composante connexe


def test_zhang_suen_skeleton_is_thin_and_nonempty():
    mask = preprocess_image(str(DATASET_DIR / "chopper-01.jpg"), target_size=160, pad=16)
    skel = prune_skeleton(zhang_suen_thinning(mask), iterations=3)
    assert skel.shape == mask.shape
    assert 50 <= int(skel.sum()) <= 600
    assert np.all(mask[skel > 0] > 0)


# --- Issue A & B : Détection de jonctions et extraction de branches ---


@pytest.mark.parametrize("angle", [0.0, 45.0])
def test_skeleton_topology_line(angle: float):
    skel = _make_thinned_shape("line", angle=angle)
    g = analyze_skeleton_graph(skel)
    assert len(g.endpoints) == 2
    assert len(g.junction_regions) == 0
    assert len(g.branches) == 1
    assert g.branches[0].arc_length > 0


@pytest.mark.parametrize("angle", [0.0, 30.0])
def test_skeleton_topology_l_shape_has_no_false_junction(angle: float):
    skel = _make_thinned_shape("L", angle=angle)
    g = analyze_skeleton_graph(skel)
    assert len(g.endpoints) == 2
    assert len(g.junction_regions) == 0
    assert len(g.branches) == 1


@pytest.mark.parametrize("angle", [0.0, 37.0])
def test_skeleton_topology_t_shape(angle: float):
    skel = _make_thinned_shape("T", angle=angle)
    g = analyze_skeleton_graph(skel)
    assert len(g.endpoints) == 3
    assert len(g.junction_regions) == 1
    assert len(g.branches) == 3


@pytest.mark.parametrize("angle", [0.0, 23.0, 45.0])
def test_skeleton_topology_y_shape(angle: float):
    skel = _make_thinned_shape("Y", angle=angle)
    g = analyze_skeleton_graph(skel)
    assert len(g.endpoints) == 3
    assert len(g.junction_regions) == 1
    assert len(g.branches) == 3


@pytest.mark.parametrize("angle", [0.0, 30.0, 45.0])
def test_skeleton_topology_x_crossing_grouped_into_single_junction(angle: float):
    skel = _make_thinned_shape("X", angle=angle)
    g = analyze_skeleton_graph(skel)
    assert len(g.endpoints) == 4
    assert len(g.junction_regions) == 1
    assert len(g.branches) == 4


def test_skeleton_topology_closed_ring_and_isolated_pixel():
    ring = _make_thinned_shape("ring", angle=0.0)
    g_ring = analyze_skeleton_graph(ring)
    assert len(g_ring.endpoints) == 0
    assert len(g_ring.junction_regions) == 0
    assert len(g_ring.branches) == 1
    assert g_ring.branches[0].is_closed_loop is True
    assert g_ring.branches[0].tortuosity > 2.5  # pi ~ 3.14 pour un cercle

    # Pixel isolé unique : valeurs finies et aucune division par zéro
    iso = np.zeros((32, 32), dtype=np.uint8)
    iso[16, 16] = 1
    g_iso = analyze_skeleton_graph(iso)
    assert len(g_iso.endpoints) == 0
    assert len(g_iso.junction_regions) == 0
    assert len(g_iso.branches) == 1
    assert g_iso.branches[0].arc_length == 1.0


# --- Issue C : Distances géodésiques sur le graphe ---


def test_geodesic_distances_on_line_lshape_and_disconnected():
    # Ligne horizontale de 41 pixels (longueur = 40.0) -> ratio géodésique/euclidien == 1.0
    line = np.zeros((64, 64), dtype=np.uint8)
    line[32, 10:51] = 1
    g_line = analyze_skeleton_graph(line)
    geo_line = compute_geodesic_histogram(g_line, n_samples=30, n_bins=7)
    assert geo_line.shape == (8,)
    assert np.isclose(geo_line[0], 1.0, atol=1e-6)
    assert np.isclose(geo_line[1:].sum(), 1.0, atol=1e-6)

    # Forme en L exacte de longueur 30 + 30 = 60, corde = 30*sqrt(2) -> ratio = sqrt(2)
    l_skel = np.zeros((64, 64), dtype=np.uint8)
    l_skel[10:41, 15] = 1
    l_skel[40, 15:46] = 1
    g_l = analyze_skeleton_graph(l_skel)
    geo_l = compute_geodesic_histogram(g_l, n_samples=64, n_bins=7)
    assert np.isclose(geo_l[0], np.sqrt(2.0), atol=1e-4)

    # Squelette déconnecté : deux segments disjoints -> pas de division par zéro, ratio >= 1.0
    disc = np.zeros((80, 80), dtype=np.uint8)
    disc[10, 10:30] = 1
    disc[60, 40:70] = 1
    g_disc = analyze_skeleton_graph(disc)
    geo_disc = compute_geodesic_histogram(g_disc, n_samples=30, n_bins=7)
    assert np.all(np.isfinite(geo_disc))
    assert geo_disc[0] >= 1.0
    assert np.isclose(geo_disc[1:].sum(), 1.0, atol=1e-6)


# --- Issue D : Dimensions, finitude et sensibilité échelle/rotation ---


def test_descriptor_dimensions_and_finiteness():
    mask = preprocess_image(str(DATASET_DIR / "apple-1.jpg"))
    c_vec, c_groups = extract_contour_vector(mask, return_groups=True)
    s_vec, s_details = extract_skeleton_vector(mask, return_details=True)

    assert c_vec.shape == (len(CONTOUR_FEATURE_NAMES),) == (47,)
    assert s_vec.shape == (len(SKELETON_FEATURE_NAMES),) == (36,)
    assert len(c_groups) == 5
    assert len(s_details["groups"]) == 5
    assert np.all(np.isfinite(c_vec))
    assert np.all(np.isfinite(s_vec))


def test_contour_descriptors_across_multiple_scales_and_rotations():
    ref = _make_synthetic_l_shape(size=200, angle=0.0, scale=1.0)
    v_ref, g_ref = extract_contour_vector(ref, return_groups=True)

    for angle in (30.0, 45.0, 90.0, 135.0):
        rot = _make_synthetic_l_shape(size=200, angle=angle, scale=1.0)
        v_rot, g_rot = extract_contour_vector(rot, return_groups=True)
        assert np.all(np.isfinite(v_rot))
        # Descripteurs de Fourier et indices de région restent très stables sous rotation
        assert np.linalg.norm(g_ref["fourier_descriptors"] - g_rot["fourier_descriptors"]) < 0.08
        assert abs(g_ref["geometric_indices"][1] - g_rot["geometric_indices"][1]) < 0.03  # solidité

    for scale in (0.6, 0.8, 1.25, 1.5):
        scl = _make_synthetic_l_shape(size=220, angle=0.0, scale=scale)
        v_scl, g_scl = extract_contour_vector(scl, return_groups=True)
        assert np.all(np.isfinite(v_scl))
        cos_sim = float(np.dot(v_ref, v_scl) / (np.linalg.norm(v_ref) * np.linalg.norm(v_scl)))
        assert cos_sim > 0.97
        assert np.linalg.norm(g_ref["fourier_descriptors"] - g_scl["fourier_descriptors"]) < 0.08


def test_skeleton_curve_hu_stability_across_scales_and_rotations():
    # Avec normalisation courbe 1D, les premiers moments de Hu du squelette et
    # les rayons inscrits normalisés restent stables malgré le changement d'échelle
    hu1_vals = []
    for scale in (0.7, 1.0, 1.4):
        shp = _make_synthetic_l_shape(size=220, angle=0.0, scale=scale)
        s_vec, details = extract_skeleton_vector(shp, return_details=True)
        assert np.all(np.isfinite(s_vec))
        hu1_vals.append(float(details["groups"]["skeleton_spatial_moments"][0]))
    assert max(hu1_vals) - min(hu1_vals) < 0.15

    # Sensibilité sous rotation discrète : toutes les composantes restent finies
    for angle in (0.0, 25.0, 45.0, 90.0):
        shp = _make_synthetic_l_shape(size=200, angle=angle, scale=1.0)
        s_vec = extract_skeleton_vector(shp)
        assert s_vec.shape == (36,)
        assert np.all(np.isfinite(s_vec))


# --- Issue E : Normalisation Leave-One-Out stricte (sans fuite de la requête) ---


def test_leave_one_out_normalization_excludes_query():
    rng = np.random.default_rng(42)
    raw = rng.normal(loc=5.0, scale=2.0, size=(10, 6))
    # Ajouter une valeur extrême sur la requête i = 0
    raw_with_outlier = raw.copy()
    raw_with_outlier[0] = 10000.0

    # Pour la requête 0, les statistiques de galerie doivent être identiques à celles des lignes 1..9 seules
    gallery_only = raw_with_outlier[1:]
    mu_expected, sd_expected = compute_zscore_stats(gallery_only)

    # Modifier la requête 0 ne doit changer ni les rangs ni les distances dans la galerie 1..9
    # si on compare deux requêtes 0 différentes ayant la même direction relative, ou en vérifiant
    # que la galerie normalisée pour la requête 0 ne dépend pas de raw[0] :
    order_a, dists_a = leave_one_out_query_ranking(raw_with_outlier, query_idx=0, metric="euclidean")
    raw_with_outlier_b = raw.copy()
    raw_with_outlier_b[0] = -10000.0
    # Vérifions via une petite galerie contrôlée où query 0 a exactement la même valeur que query_ref
    # mais on injecte un autre point dans la galerie pour vérifier l'exclusion stricte :
    assert len(order_a) == 9
    assert 0 not in order_a

    # Preuve directe : si on change la coordonnée 0 d'un vecteur constant sur 1..9 (variance nulle),
    # la requête 0 ne doit PAS empêcher la protection variance-nulle de la galerie 1..9 !
    const_gallery = np.ones((6, 4), dtype=np.float64)
    const_gallery[0] = np.array([100.0, 200.0, 300.0, 400.0])  # requête aberrante
    order_c, dists_c = leave_one_out_query_ranking(const_gallery, query_idx=0, metric="euclidean")
    # Galerie 1..5 identique => distances égales, mu=1, sd=1 (car std(1..5)==0 => protégé à 1.0)
    expected_d = float(np.linalg.norm(const_gallery[0] - 1.0))
    assert np.allclose(dists_c, expected_d)
    assert len(order_c) == 5


# --- Issue F & G : Score de similarité, invalidation du cache et intégration ---


def test_cache_invalidation_on_add_modify_delete(tmp_path: Path):
    sample_dir = tmp_path / "mini_formes"
    sample_dir.mkdir()
    for name in ("apple-1.jpg", "apple-2.jpg", "bat-1.jpg"):
        shutil.copy2(DATASET_DIR / name, sample_dir / name)

    cache_file = tmp_path / "cache.npz"
    idx1 = load_or_build_index(dataset_dir=sample_dir, cache_path=cache_file)
    assert len(idx1.filenames) == 3
    assert idx1.build_seconds > 0.0

    # Deuxième chargement sans modification -> doit venir du cache (sans re-extraire)
    idx2 = load_or_build_index(dataset_dir=sample_dir, cache_path=cache_file)
    assert idx2.file_hashes == idx1.file_hashes
    assert idx2.filenames == idx1.filenames

    # 1) Modification d'une image avec le même nom -> doit invalider le cache
    mod_path = sample_dir / "apple-1.jpg"
    img = cv2.imread(str(mod_path), cv2.IMREAD_GRAYSCALE)
    cv2.rectangle(img, (20, 20), (180, 100), 255, -1)
    cv2.imwrite(str(mod_path), img)
    idx3 = load_or_build_index(dataset_dir=sample_dir, cache_path=cache_file)
    assert idx3.file_hashes != idx1.file_hashes
    assert not np.allclose(idx3.contour_raw[0], idx1.contour_raw[0])

    # 2) Ajout d'une image -> doit invalider le cache
    shutil.copy2(DATASET_DIR / "bell-1.jpg", sample_dir / "bell-1.jpg")
    idx4 = load_or_build_index(dataset_dir=sample_dir, cache_path=cache_file)
    assert len(idx4.filenames) == 4

    # 3) Suppression d'une image -> doit invalider le cache
    (sample_dir / "bat-1.jpg").unlink()
    idx5 = load_or_build_index(dataset_dir=sample_dir, cache_path=cache_file)
    assert len(idx5.filenames) == 3
    assert "bat-1.jpg" not in idx5.filenames


def test_index_search_scores_and_evaluation_integrity():
    index = load_or_build_index(dataset_dir=DATASET_DIR, cache_path=ROOT / ".cbir_index.npz")
    assert len(index.filenames) == 180
    assert index.contour_raw.shape == (180, 47)
    assert index.skeleton_raw.shape == (180, 36)
    assert index.concat_raw.shape == (180, 83)

    engine = CBIRSearchEngine(index)

    # Cosine -> score_kind == cosine_similarity
    q_name, q_lbl, res_cos = engine.search("apple-1.jpg", feature_type="concat", metric="cosine", top_k=5)
    assert q_name == "apple-1.jpg"
    assert q_lbl == "apple"
    assert len(res_cos) == 5
    assert all(r.filename != "apple-1.jpg" for r in res_cos)
    assert all(r.score_kind == "cosine_similarity" for r in res_cos)
    assert all(-1.0 - 1e-6 <= r.similarity_score <= 1.0 + 1e-6 for r in res_cos)
    assert all(res_cos[i].distance <= res_cos[i + 1].distance for i in range(4))

    # Manhattan -> score_kind == indicative_score
    _, _, res_l1 = engine.search("apple-1.jpg", feature_type="concat", metric="manhattan", top_k=5)
    assert all(r.score_kind == "indicative_score" for r in res_l1)
    assert all(0.0 < r.similarity_score <= 1.0 for r in res_l1)
    assert all(r.label == "apple" for r in res_l1)

    metrics = evaluate_retrieval(index, feature_type="concat", metric="cosine")
    assert metrics["n_total"] == 180
    assert metrics["n_queries"] == 179
    assert 0.80 <= metrics["mAP"] <= 1.0
    # Bull's Eye Percentage (MPEG-7) : pertinent parmi les 2N premiers / min(2N, |galerie|)
    assert 0.0 <= metrics["BullsEye"] <= 1.0
    # Recall@2N : pertinent parmi les 2N premiers / (N - 1) ; >= Bull's Eye (denominateur plus petit)
    assert 0.0 <= metrics["Recall@2N"] <= 1.0
    assert metrics["BullsEye"] <= metrics["Recall@2N"] + 1e-9

    per_cls = evaluate_per_class(index, feature_type="contour", metric="manhattan")
    assert len(per_cls) == 9
    assert all(0.0 <= v["mAP"] <= 1.0 for v in per_cls.values())

    rec, prec = compute_precision_recall_curve(index, feature_type="concat", metric="cosine")
    assert rec.shape == (11,) and prec.shape == (11,)
    assert np.all((prec >= 0.0) & (prec <= 1.0))


def test_bulls_eye_percentage_exact_controlled_ranking():
    """Bull's Eye Percentage (MPEG-7) sur un classement contrôlé à valeur exacte connue.

    Classement de galerie (du plus proche au plus lointain), N = 5 :

        indices : 0  1  2  3  4  5  6  7  8  9 10 11 12 13 14
        rel     : 1  0  1  0  0  0  0  0  0  0  0  1  0  0  0

    Top 2N = 10 images -> 2 pertinents (indices 0 et 2).
        Bull's Eye  = 2 / 10          = 0.2
        Recall@2N   = 2 / (N - 1) = 2 / 4 = 0.5
    """
    rel = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0], dtype=np.float64)
    n_class = 5

    assert bulls_eye_score(rel, n_class) == pytest.approx(0.2)
    assert recall_at_2n(rel, n_class) == pytest.approx(0.5)
    # Les deux métriques sont bien distinctes (précision au seuil 2N vs rappel).
    assert bulls_eye_score(rel, n_class) != pytest.approx(recall_at_2n(rel, n_class))


def test_bulls_eye_boundary_two_n_equals_class_size():
    """Cas limite où 2N est exactement la taille du classement disponible."""
    # N = 4 -> 2N = 8 ; le classement de galerie contient exactement 8 éléments.
    rel = np.array([1, 1, 0, 1, 0, 0, 0, 0], dtype=np.float64)
    n_class = 4

    assert bulls_eye_score(rel, n_class) == pytest.approx(3 / 8)
    assert recall_at_2n(rel, n_class) == pytest.approx(1.0)


def test_bulls_eye_denominator_clamped_to_gallery_size():
    """Quand 2N > |galerie|, le dénominateur du Bull's Eye vaut |galerie| (min(2N, g))."""
    # N = 40 -> 2N = 80, mais la galerie ne contient que 12 images.
    rel = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float64)
    n_class = 40

    assert bulls_eye_score(rel, n_class) == pytest.approx(5 / 12)
    # Recall@2N garde (N - 1) = 39 au dénominateur : 5 / 39.
    assert recall_at_2n(rel, n_class) == pytest.approx(5 / 39)


def test_bulls_eye_perfect_ranking():
    """Classement parfait : tous les pertinents sont dans les 2N premiers."""
    # N = 6 -> 2N = 12, rel_total = 5 pertinents.
    rel = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float64)
    n_class = 6

    assert bulls_eye_score(rel, n_class) == pytest.approx(5 / 12)
    assert recall_at_2n(rel, n_class) == pytest.approx(1.0)


def test_bulls_eye_edge_cases():
    """Cas dégénérés : aucun pertinent, classement vide, classe singleton."""
    assert bulls_eye_score(np.zeros(10, dtype=np.float64), 5) == 0.0
    assert recall_at_2n(np.zeros(10, dtype=np.float64), 5) == 0.0
    # Classement vide -> dénominateur nul, score ramené à 0.
    assert bulls_eye_score(np.array([], dtype=np.float64), 5) == 0.0
    # Classe singleton : aucune autre cible pertinente dans la galerie.
    assert recall_at_2n(np.ones(5, dtype=np.float64), 1) == 0.0


# --- Requêtes internes vs externes : séparation CBIR / évaluation quantitative ---
#
# Objectif : une requête interne (présente dans le dataset) est évaluée avec sa
# vraie classe Ground Truth (protocole Leave-One-Out), tandis qu'une requête
# externe n'est JAMAIS évaluée (aucune classe déduite du nom de fichier).


def _index_and_engine():
    index = load_or_build_index(dataset_dir=DATASET_DIR, cache_path=ROOT / ".cbir_index.npz")
    return index, CBIRSearchEngine(index)


def _encode_jpg(gray: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", gray)
    assert ok
    return buf.tobytes()


@pytest.fixture(scope="module")
def api_client():
    from fastapi.testclient import TestClient

    from webapp.app import app as web_app

    return TestClient(web_app)


def test_internal_query_has_real_class_and_evaluation():
    """1. Requête interne : vraie classe Ground Truth + évaluation possible."""
    _, engine = _index_and_engine()
    q_name, q_label, results = engine.search(
        "apple-1.jpg", feature_type="concat", metric="cosine", top_k=12
    )
    assert q_name == "apple-1.jpg"
    assert q_label == "apple"  # vraie classe, jamais le nom de fichier brut
    assert len(results) == 12
    # Chaque résultat porte un booléen de pertinence (évaluation disponible).
    assert all(isinstance(r.is_relevant, bool) for r in results)
    # Leave-One-Out : la requête est exclue de sa propre galerie.
    assert all(r.filename != "apple-1.jpg" for r in results)


def test_external_query_never_infers_class_from_filename(tmp_path: Path):
    """2. Requête externe : aucune classe déduite du nom temporaire."""
    _, engine = _index_and_engine()
    # Nom qui, avec l'ancienne logique, aurait produit la classe 'apple'.
    ext_path = tmp_path / "apple-999.jpg"
    cv2.imwrite(str(ext_path), _make_synthetic_l_shape(size=160))
    q_name, q_label, results = engine.search(
        str(ext_path), feature_type="concat", metric="cosine", top_k=12
    )
    assert q_name == "apple-999.jpg"
    assert q_label is None  # aucune classe inférée du nom de fichier
    assert all(r.is_relevant is None for r in results)


def test_external_query_has_no_relevance_information():
    """3. Requête externe : aucun badge Pertinent / Non (is_relevant=None)."""
    _, engine = _index_and_engine()
    p = Path(tempfile.mkdtemp()) / "tmpp9j58ggo.jpg"
    cv2.imwrite(str(p), _make_synthetic_l_shape(size=160, angle=20.0))
    _, _, results = engine.search(str(p), feature_type="concat", metric="cosine", top_k=12)
    assert len(results) > 0
    assert all(r.is_relevant is None for r in results)


def test_external_query_returns_ranked_neighbours_with_distances():
    """5. Requête externe : la recherche retourne toujours des voisins classés."""
    _, engine = _index_and_engine()
    p = Path(tempfile.mkdtemp()) / "external_query.jpg"
    cv2.imwrite(str(p), _make_synthetic_l_shape(size=160, angle=15.0))
    _, _, results = engine.search(str(p), feature_type="concat", metric="cosine", top_k=10)
    assert len(results) == 10
    assert [r.rank for r in results] == list(range(1, 11))
    assert all(results[i].distance <= results[i + 1].distance for i in range(len(results) - 1))
    assert all(np.isfinite(r.distance) and np.isfinite(r.similarity_score) for r in results)


def test_leave_one_out_unchanged_for_internal_query():
    """6. Le protocole Leave-One-Out reste inchangé pour les requêtes internes."""
    _, engine = _index_and_engine()
    _, q_label, results = engine.search(
        "apple-1.jpg", feature_type="concat", metric="cosine", top_k=50
    )
    assert q_label == "apple"
    # La requête est strictement exclue de sa propre galerie (N -> N-1).
    assert all(r.filename != "apple-1.jpg" for r in results)
    # Pertinence exacte = appartenance à la classe Ground Truth, résultats triés.
    assert all(r.is_relevant == (r.label == "apple") for r in results)
    assert all(isinstance(r.is_relevant, bool) for r in results)
    assert sum(r.is_relevant for r in results) >= 15  # les 19 autres pommes sont proches


def test_api_internal_upload_recognized_by_content(api_client):
    """A. Upload d'une image du dataset (sous un autre nom) -> reconnue interne par SHA-256."""
    data = (DATASET_DIR / "apple-1.jpg").read_bytes()
    resp = api_client.post(
        "/api/search",
        files={"file": ("tmp123456.jpg", data, "image/jpeg")},
        data={"feature_type": "concat", "metric": "cosine", "top_k": "12"},
    )
    assert resp.status_code == 200
    payload = resp.json()
    q = payload["query"]
    assert q["is_external"] is False
    assert q["ground_truth_class"] == "apple"
    assert q["label"] == "apple"
    assert payload["hits"] is not None and payload["precision"] is not None
    assert all(r["filename"] != "apple-1.jpg" for r in payload["results"])


def test_api_gallery_internal_query_evaluated(api_client):
    """A. Requête interne par la galerie : classe réelle + badges + métriques."""
    resp = api_client.post(
        "/api/search",
        data={"query": "apple-1.jpg", "feature_type": "concat", "metric": "cosine", "top_k": "10"},
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["query"]["is_external"] is False
    assert payload["query"]["ground_truth_class"] == "apple"
    # Les badges de pertinence sont disponibles (booléens).
    assert all(isinstance(r["is_relevant"], bool) for r in payload["results"])
    assert payload["hits"] is not None and payload["precision"] is not None


def test_api_external_upload_no_class_no_metrics(api_client):
    """B. Upload externe : pas de classe, pas de badges, pas de métriques.

    Vérifie les scénarios 2, 3 et 4 : la classe n'est jamais dérivée du nom
    temporaire (``tmpp9j58ggo``), aucun badge de pertinence (``is_relevant=None``)
    et aucune métrique (``hits``/``precision`` valent ``None``).
    """
    content = _encode_jpg(_make_synthetic_l_shape(size=160, angle=30.0))
    resp = api_client.post(
        "/api/search",
        files={"file": ("tmpp9j58ggo.jpg", content, "image/jpeg")},
        data={"feature_type": "concat", "metric": "cosine", "top_k": "12"},
    )
    assert resp.status_code == 200
    payload = resp.json()
    q = payload["query"]
    assert q["is_external"] is True
    assert q["ground_truth_class"] is None
    assert q["label"] is None
    # 4. Aucune métrique calculée sans Ground Truth.
    assert payload["hits"] is None
    assert payload["precision"] is None
    # 3. Aucun badge de pertinence.
    assert all(r["is_relevant"] is None for r in payload["results"])
    # 5. La recherche continue : 12 voisins classés avec distances et scores.
    assert len(payload["results"]) == 12
    assert [r["rank"] for r in payload["results"]] == list(range(1, 13))
    assert all(
        r["distance"] is not None and r["similarity_score"] is not None
        for r in payload["results"]
    )
