"""
Descripteurs calculés exclusivement à partir du squelette (5 familles, 36 dimensions).

Représentation du graphe squelettique :
    Le squelette aminci (Zhang-Suen + élagage léger) est modélisé par un graphe
    8-connexe non redondant G = (V, E) :
    - Les arêtes 4-connexes (horizontales/verticales) ont un poids de 1.0.
    - Les arêtes diagonales ont un poids de sqrt(2) et ne sont ajoutées que si
      aucun des deux voisins 4-connexes partagés n'appartient au squelette. Cette
      règle élimine les raccourcis artificiels dans les virages en L (escaliers
      discrets) et aux jonctions, rendant le degré du graphe cohérent avec la
      topologie de Rutovitz.

Descripteurs implémentés (36 dimensions au total) :
1. Topologie du graphe squelettique (5 dims) :
   Nombre de points terminaux (degré 1 dans G), nombre de régions de jonction
   (composantes connexes de pixels de degré >= 3 dans G), nombre de branches
   topologiques valides, ratio N_junc/N_end et ratio N_end/N_branches.
2. Géométrie et métrique des branches (5 dims) :
   Longueur géodésique totale normalisée par le rayon de giration (L_arc / R_gir),
   longueur moyenne / écart-type / maximale des branches normalisées par L_arc,
   et tortuosité moyenne pondérée des branches.
3. Axe Médian / Rayons inscrits le long du squelette (10 dims) :
   Épaisseur moyenne normalisée (r_mean / R_gir), coefficient de variation
   (sigma_r / r_mean), ratio rayons extrémités/max, ratio r_max/L_arc, et
   histogramme normalisé des rayons inscrits sur 6 classes.
4. Moments spatiaux du squelette (8 dims) :
   7 moments invariants de Hu normalisés pour une courbe 1D (par m00 * L_arc^(p+q)
   afin de préserver l'invariance d'échelle sur un squelette d'épaisseur 1 pixel)
   + excentricité du squelette.
5. Distribution des distances géodésiques sur le squelette (8 dims) :
   Ratio diamètre géodésique / diamètre euclidien (calculé uniquement sur les
   paires connexes atteignables) + histogramme normalisé des distances
   géodésiques sur 7 classes.

Limites connues en espace discret :
    Contrairement aux descripteurs purement continus, les comptages topologiques
    (N_end, N_junc, N_branches) restent sensibles à l'échantillonnage raster, aux
    rotations non multiples de 90° et aux petites perturbations du contour.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import heapq
import math
import cv2
import numpy as np
from scipy.spatial.distance import cdist

from .preprocessing import prune_skeleton, zhang_suen_thinning

SQRT2 = math.sqrt(2.0)

SKELETON_FEATURE_NAMES: list[str] = (
    [
        "skel_n_endpoints",
        "skel_n_junctions",
        "skel_n_branches",
        "skel_junc_end_ratio",
        "skel_end_branch_ratio",
    ]
    + [
        "skel_norm_length",
        "skel_branch_mean",
        "skel_branch_std",
        "skel_branch_max",
        "skel_tortuosity",
    ]
    + [
        "medial_r_mean_norm",
        "medial_r_cv",
        "medial_end_max_ratio",
        "medial_rmax_len_ratio",
    ]
    + [f"medial_r_hist_{i}" for i in range(6)]
    + [f"skel_hu_{i}" for i in range(1, 8)]
    + ["skel_eccentricity"]
    + ["skel_geodesic_eucl_ratio"]
    + [f"skel_geodesic_hist_{i}" for i in range(7)]
)


@dataclass
class SkeletonBranch:
    """Représente une branche topologique valide du graphe squelettique."""

    pixel_indices: list[int]
    arc_length: float
    tortuosity: float
    is_closed_loop: bool


@dataclass
class SkeletonGraph:
    """Représentation structurée du graphe squelettique non redondant."""

    coords: np.ndarray  # shape (N, 2) en (x, y) float64
    ys: np.ndarray
    xs: np.ndarray
    adj: list[dict[int, float]]
    endpoints: list[tuple[int, int]]
    endpoint_indices: list[int]
    junction_regions: list[list[int]]
    junction_mask: np.ndarray
    branches: list[SkeletonBranch]
    total_arc_length: float


def build_skeleton_graph(skel: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[dict[int, float]]]:
    """
    Construit le graphe 8-connexe non redondant des pixels du squelette.

    Les arêtes orthogonales (4-connexes) ont un poids 1.0. Une arête diagonale
    de poids sqrt(2) n'est ajoutée que si aucun des deux voisins 4-connexes
    intermédiaires n'est actif, évitant ainsi les raccourcis diagonaux dans les
    virages en L et aux bifurcations.
    """
    ys, xs = np.where(skel > 0)
    n_pts = len(ys)
    if n_pts == 0:
        return ys, xs, []

    h, w = skel.shape
    idx_map = -np.ones_like(skel, dtype=np.int32)
    for idx, (y, x) in enumerate(zip(ys, xs)):
        idx_map[int(y), int(x)] = idx

    adj: list[dict[int, float]] = [{} for _ in range(n_pts)]
    for idx, (y_val, x_val) in enumerate(zip(ys, xs)):
        y, x = int(y_val), int(x_val)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w:
                nidx = int(idx_map[ny, nx])
                if nidx >= 0:
                    adj[idx][nidx] = 1.0

        for dy, dx in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w:
                nidx = int(idx_map[ny, nx])
                if nidx >= 0 and idx_map[y + dy, x] < 0 and idx_map[y, x + dx] < 0:
                    adj[idx][nidx] = SQRT2

    return ys, xs, adj


def analyze_skeleton_graph(skel: np.ndarray) -> SkeletonGraph:
    """
    Analyse la topologie complète d'un squelette binaire via son graphe non redondant.

    - Détecte les points terminaux (degré == 1) et les pixels de jonction (degré >= 3).
    - Regroupe les pixels de jonction adjacents en régions de jonction uniques.
    - Absorbe les micro-ponts internes (<= 2 pixels de degré 2 ne reliant que la
      même région de jonction) pour éviter de faux fragments dans les blocs 2x2.
    - Extrait les branches topologiques valides avec leur longueur d'arc euclidienne
      et leur tortuosité.
    """
    ys, xs, adj = build_skeleton_graph(skel)
    n_pts = len(ys)
    coords = np.column_stack([xs, ys]).astype(np.float64) if n_pts > 0 else np.zeros((0, 2), dtype=np.float64)
    junc_mask = np.zeros_like(skel, dtype=np.uint8)

    if n_pts == 0:
        return SkeletonGraph(
            coords=coords,
            ys=ys,
            xs=xs,
            adj=adj,
            endpoints=[],
            endpoint_indices=[],
            junction_regions=[],
            junction_mask=junc_mask,
            branches=[],
            total_arc_length=0.0,
        )

    degrees = [len(nbrs) for nbrs in adj]
    endpoint_indices = [i for i, d in enumerate(degrees) if d == 1]
    endpoints = [(int(ys[i]), int(xs[i])) for i in endpoint_indices]
    junc_set = {i for i, d in enumerate(degrees) if d >= 3}

    # Regroupement initial des pixels de jonction connexes en régions
    def _group_junctions(j_set: set[int]) -> tuple[list[list[int]], dict[int, int]]:
        visited: set[int] = set()
        regions: list[list[int]] = []
        node_to_region: dict[int, int] = {}
        for j in sorted(j_set):
            if j in visited:
                continue
            comp: list[int] = []
            q = deque([j])
            visited.add(j)
            while q:
                u = q.popleft()
                comp.append(u)
                node_to_region[u] = len(regions)
                for v in adj[u]:
                    if v in j_set and v not in visited:
                        visited.add(v)
                        q.append(v)
            regions.append(comp)
        return regions, node_to_region

    junction_regions, node_to_region = _group_junctions(junc_set)

    # Extraction des composantes hors jonctions et absorption des micro-ponts internes (<=2 px)
    def _extract_non_junc_components(j_set: set[int]) -> list[list[int]]:
        visited = set(j_set)
        comps: list[list[int]] = []
        for i in range(n_pts):
            if i in visited:
                continue
            comp: list[int] = []
            q = deque([i])
            visited.add(i)
            while q:
                u = q.popleft()
                comp.append(u)
                for v in adj[u]:
                    if v not in visited:
                        visited.add(v)
                        q.append(v)
            comps.append(comp)
        return comps

    raw_comps = _extract_non_junc_components(junc_set)
    absorbed = False
    for comp in raw_comps:
        if len(comp) <= 2 and all(degrees[u] >= 2 for u in comp):
            adj_regions = {
                node_to_region[v]
                for u in comp
                for v in adj[u]
                if v in junc_set
            }
            if len(adj_regions) == 1:
                junc_set.update(comp)
                absorbed = True

    if absorbed:
        junction_regions, node_to_region = _group_junctions(junc_set)
        raw_comps = _extract_non_junc_components(junc_set)

    for j in junc_set:
        junc_mask[int(ys[j]), int(xs[j])] = 1

    # Construction des branches topologiques valides
    branches: list[SkeletonBranch] = []
    for comp in raw_comps:
        comp_set = set(comp)
        # Ignorer les pixels strictement isolés (degré 0) s'il existe d'autres composantes
        if len(comp) == 1 and degrees[comp[0]] == 0 and n_pts > 1:
            continue

        # Longueur d'arc interne + arêtes d'attache aux pixels de jonction adjacents
        internal_len = 0.0
        attach_edges: list[tuple[int, int, float]] = []
        for u in comp:
            for v, w in adj[u].items():
                if v in comp_set and u < v:
                    internal_len += w
                elif v in junc_set:
                    attach_edges.append((u, v, w))

        attach_len = sum(w for _, _, w in attach_edges)
        arc_len = internal_len + attach_len
        if arc_len <= 0.0:
            arc_len = 1.0

        comp_ends = [u for u in comp if degrees[u] == 1]
        is_closed_loop = len(comp_ends) == 0 and len(attach_edges) == 0

        # Calcul de la tortuosité (longueur d'arc / corde euclidienne)
        terminal_pts: list[np.ndarray] = [coords[u] for u in comp_ends] + [
            coords[j] for _, j, _ in attach_edges
        ]
        if len(terminal_pts) >= 2:
            t_arr = np.vstack(terminal_pts)
            eucl_span = float(cdist(t_arr, t_arr).max())
        elif len(comp) >= 2:
            b_arr = coords[comp]
            eucl_span = float(cdist(b_arr, b_arr).max())
        else:
            eucl_span = 1.0

        if is_closed_loop and len(comp) >= 3:
            b_arr = coords[comp]
            eucl_span = float(cdist(b_arr, b_arr).max())

        tortuosity = max(1.0, arc_len / max(eucl_span, 1.0))
        branches.append(
            SkeletonBranch(
                pixel_indices=comp,
                arc_length=float(arc_len),
                tortuosity=float(tortuosity),
                is_closed_loop=is_closed_loop,
            )
        )

    # Longueur d'arc totale du graphe G (somme de toutes les arêtes)
    total_arc_length = 0.0
    for u in range(n_pts):
        for v, w in adj[u].items():
            if u < v:
                total_arc_length += w
    if total_arc_length <= 0.0:
        total_arc_length = float(n_pts)

    return SkeletonGraph(
        coords=coords,
        ys=ys,
        xs=xs,
        adj=adj,
        endpoints=endpoints,
        endpoint_indices=endpoint_indices,
        junction_regions=junction_regions,
        junction_mask=junc_mask,
        branches=branches,
        total_arc_length=float(total_arc_length),
    )


def compute_curve_hu_moments(skel: np.ndarray, total_arc_length: float) -> np.ndarray:
    """
    Calcule les 7 moments invariants de Hu adaptés à une courbe 1D d'épaisseur 1 px.

    Les moments centraux sont normalisés par ``m00 * L_arc^(p+q)`` (et non par
    ``m00^((p+q)/2 + 1)`` utilisé pour les régions 2D), garantissant l'invariance
    à l'échelle même sans redimensionnement préalable.
    """
    m = cv2.moments((skel * 255).astype(np.uint8), binaryImage=True)
    m00 = float(m["m00"])
    if m00 <= 1e-8:
        return np.zeros(7, dtype=np.float64)

    arc = max(float(total_arc_length), 1.0)
    arc2 = arc * arc
    arc3 = arc2 * arc

    n20 = m["mu20"] / (m00 * arc2)
    n02 = m["mu02"] / (m00 * arc2)
    n11 = m["mu11"] / (m00 * arc2)
    n30 = m["mu30"] / (m00 * arc3)
    n12 = m["mu12"] / (m00 * arc3)
    n21 = m["mu21"] / (m00 * arc3)
    n03 = m["mu03"] / (m00 * arc3)

    h1 = n20 + n02
    h2 = (n20 - n02) ** 2 + 4.0 * n11 ** 2
    h3 = (n30 - 3.0 * n12) ** 2 + (3.0 * n21 - n03) ** 2
    h4 = (n30 + n12) ** 2 + (n21 + n03) ** 2
    h5 = (n30 - 3.0 * n12) * (n30 + n12) * ((n30 + n12) ** 2 - 3.0 * (n21 + n03) ** 2) + (
        3.0 * n21 - n03
    ) * (n21 + n03) * (3.0 * (n30 + n12) ** 2 - (n21 + n03) ** 2)
    h6 = (n20 - n02) * ((n30 + n12) ** 2 - (n21 + n03) ** 2) + 4.0 * n11 * (n30 + n12) * (
        n21 + n03
    )
    h7 = (3.0 * n21 - n03) * (n30 + n12) * ((n30 + n12) ** 2 - 3.0 * (n21 + n03) ** 2) - (
        n30 - 3.0 * n12
    ) * (n21 + n03) * (3.0 * (n30 + n12) ** 2 - (n21 + n03) ** 2)

    hu = np.array([h1, h2, h3, h4, h5, h6, h7], dtype=np.float64)
    out = np.zeros(7, dtype=np.float64)
    for i, val in enumerate(hu):
        if abs(val) > 1e-30:
            out[i] = -np.sign(val) * np.log10(abs(val))
    return out


def compute_geodesic_histogram(
    graph: SkeletonGraph, n_samples: int = 30, n_bins: int = 7
) -> np.ndarray:
    """
    Descripteur 5 : Distribution des distances géodésiques sur le graphe non redondant.

    Les distances euclidiennes de comparaison sont calculées uniquement entre les
    paires connexes atteignables depuis chaque sommet échantillonné, gérant ainsi
    proprement d'éventuelles composantes squelettiques déconnectées.
    """
    n_pts = len(graph.ys)
    if n_pts < 2:
        return np.concatenate([[1.0], np.zeros(n_bins, dtype=np.float64)])

    sample_indices = np.unique(np.linspace(0, n_pts - 1, min(n_samples, n_pts), dtype=int))
    geo_dists: list[np.ndarray] = []
    eucl_dists: list[np.ndarray] = []

    for s_i in sample_indices:
        dist_arr = np.full(n_pts, np.inf, dtype=np.float64)
        dist_arr[s_i] = 0.0
        pq: list[tuple[float, int]] = [(0.0, int(s_i))]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist_arr[u]:
                continue
            for v, w_step in graph.adj[u].items():
                nd = d + w_step
                if nd < dist_arr[v]:
                    dist_arr[v] = nd
                    heapq.heappush(pq, (nd, v))

        reachable = np.isfinite(dist_arr) & (dist_arr > 0.0)
        if np.any(reachable):
            geo_dists.append(dist_arr[reachable])
            diffs = graph.coords[reachable] - graph.coords[s_i]
            eucl_dists.append(np.sqrt((diffs ** 2).sum(axis=1)))

    if not geo_dists:
        return np.concatenate([[1.0], np.zeros(n_bins, dtype=np.float64)])

    all_geo = np.concatenate(geo_dists)
    all_eucl = np.concatenate(eucl_dists)
    g_max = float(all_geo.max())
    e_max = float(all_eucl.max())
    if g_max <= 1e-12:
        return np.concatenate([[1.0], np.zeros(n_bins, dtype=np.float64)])

    geo_ratio = max(1.0, g_max / max(e_max, 1e-8))
    g_hist, _ = np.histogram(all_geo / g_max, bins=n_bins, range=(0.0, 1.0))
    g_hist = g_hist.astype(np.float64) / max(float(g_hist.sum()), 1.0)
    return np.concatenate([[geo_ratio], g_hist])


def extract_skeleton_vector(
    mask: np.ndarray,
    prune_iters: int = 3,
    return_details: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, object]]:
    """
    Extrait le vecteur complet de caractéristiques du squelette (36 dimensions).

    Args:
        mask: Masque binaire normalisé (0 / 255).
        prune_iters: Nombre de passes d'élagage des micro-barbules.
        return_details: Si True, retourne également le squelette, le graphe et
            les sous-vecteurs par famille.
    """
    skel_raw = zhang_suen_thinning(mask)
    skel = prune_skeleton(skel_raw, iterations=prune_iters)
    if int(skel.sum()) < 5:
        skel = skel_raw

    graph = analyze_skeleton_graph(skel)
    n_pts = len(graph.ys)
    if n_pts == 0:
        zero_vec = np.zeros(len(SKELETON_FEATURE_NAMES), dtype=np.float64)
        if return_details:
            return zero_vec, {"skeleton": skel, "graph": graph, "groups": {}}
        return zero_vec

    # 1. Topologie du graphe squelettique (5 dims)
    n_end = len(graph.endpoints)
    n_junc = len(graph.junction_regions)
    n_branches = len(graph.branches)

    topo = np.array(
        [
            float(n_end),
            float(n_junc),
            float(n_branches),
            n_junc / max(1, n_end),
            n_end / max(1, n_branches),
        ],
        dtype=np.float64,
    )

    # 2. Moments spatiaux du squelette & rayon de giration
    m_s = cv2.moments((skel * 255).astype(np.uint8), binaryImage=True)
    m00 = m_s["m00"] + 1e-8
    mu20 = m_s["mu20"] / m00
    mu02 = m_s["mu02"] / m00
    mu11 = m_s["mu11"] / m00
    r_gir = float(np.sqrt(mu20 + mu02 + 1e-8))
    common = np.sqrt(4.0 * mu11 ** 2 + (mu20 - mu02) ** 2)
    l1 = 0.5 * (mu20 + mu02 + common)
    l2 = max(0.0, 0.5 * (mu20 + mu02 - common))
    skel_ecc = float(np.sqrt(max(0.0, 1.0 - l2 / (l1 + 1e-8))))

    # 3. Géométrie & métrique des branches (5 dims)
    total_len = max(graph.total_arc_length, 1.0)
    if graph.branches:
        br_arr = np.array([b.arc_length for b in graph.branches], dtype=np.float64)
        tort_arr = np.array([b.tortuosity for b in graph.branches], dtype=np.float64)
        br_sum = max(float(br_arr.sum()), 1.0)
        geom_skel = np.array(
            [
                total_len / r_gir,
                float(br_arr.mean()) / br_sum,
                float(br_arr.std()) / br_sum,
                float(br_arr.max()) / br_sum,
                float(np.average(tort_arr, weights=br_arr)),
            ],
            dtype=np.float64,
        )
    else:
        geom_skel = np.array([total_len / r_gir, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)

    # 4. Axe médian / transformée en distance le long du squelette (10 dims)
    dt = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    radii = dt[graph.ys, graph.xs].astype(np.float64)
    r_max = float(radii.max()) + 1e-8
    r_mean = float(radii.mean())
    r_std = float(radii.std())
    end_r = float(np.mean([dt[y, x] for y, x in graph.endpoints])) if n_end > 0 else r_mean
    r_hist, _ = np.histogram(radii / r_max, bins=6, range=(0.0, 1.0))
    r_hist = r_hist.astype(np.float64) / max(float(r_hist.sum()), 1.0)
    medial_feat = np.concatenate(
        [[r_mean / r_gir, r_std / (r_mean + 1e-8), end_r / r_max, r_max / total_len], r_hist]
    )

    # 5. Moments de Hu normalisés pour une courbe 1D + excentricité (8 dims)
    hu_s = compute_curve_hu_moments(skel, total_arc_length=total_len)
    spatial_feat = np.concatenate([hu_s, [skel_ecc]])

    # 6. Distribution des distances géodésiques sur le squelette (8 dims)
    geodesic_feat = compute_geodesic_histogram(graph, n_samples=30, n_bins=7)

    vector = np.concatenate([topo, geom_skel, medial_feat, spatial_feat, geodesic_feat]).astype(
        np.float64
    )

    if return_details:
        details = {
            "skeleton": skel,
            "skeleton_raw": skel_raw,
            "graph": graph,
            "distance_transform": dt,
            "endpoints": graph.endpoints,
            "junction_mask": graph.junction_mask,
            "groups": {
                "skeleton_topology": topo,
                "skeleton_geometry": geom_skel,
                "medial_axis_radii": medial_feat,
                "skeleton_spatial_moments": spatial_feat,
                "skeleton_geodesic": geodesic_feat,
            },
        }
        return vector, details
    return vector
