"""
Interface web (FastAPI) du système CBIR basé sur les descripteurs de forme.

Expose l'index et le moteur de recherche de ``cbir`` via une API JSON et sert
l'interface HTML/CSS/JS statique.

Lancement (depuis la racine du projet) :
    uvicorn webapp.app:app --reload
"""

from __future__ import annotations

import base64
import hashlib
import os
import sys
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cbir.evaluation import evaluate_per_class, evaluate_retrieval
from cbir.indexer import VALID_FEATURE_TYPES, load_or_build_index
from cbir.search import CBIRSearchEngine, VALID_METRICS

DATASET_DIR = ROOT / "Formes"
CACHE_PATH = ROOT / ".cbir_index.npz"
STATIC_DIR = Path(__file__).resolve().parent / "static"
FIGURES_DIR = ROOT / "figures"

FEATURE_LABELS = {
    "contour": "Forme / Contour (47 dim.)",
    "skeleton": "Squelette (36 dim.)",
    "concat": "Concaténation (83 dim.)",
}

# Catalogue des figures analytiques présentées dans la section « Analyse graphique ».
FIGURE_CATALOG = [
    ("fig1_preprocessing_pipeline.png", "Chaîne de prétraitement",
     "Conversion en niveaux de gris, seuillage d'Otsu + plus grande composante connexe, normalisation 160×160 et squelette Zhang-Suen avec élagage."),
    ("fig2_metrics_comparison.png", "Comparaison des performances",
     "mAP et Bull's Eye Percentage (MPEG-7) pour les trois vecteurs et les quatre distances."),
    ("fig3_pr_curves.png", "Courbes Précision-Rappel",
     "Courbes Précision-Rappel interpolées (Contour vs Squelette vs Concaténation)."),
    ("fig4_per_class_ap.png", "mAP par classe",
     "Précision moyenne par classe pour les trois vecteurs de descripteurs."),
    ("fig5_query_examples.png", "Exemples de recherche Top-5",
     "Quatre requêtes et leurs 5 plus proches voisins (cadres verts = pertinents)."),
    ("fig6_class_distribution.png", "Distribution des classes",
     "Effectif de chaque classe (le singleton en rouge)."),
    ("fig7_dataset_samples.png", "Exemples par classe",
     "Un exemple représentatif de chacune des classes de la base."),
]

app = FastAPI(title="CBIR Formes — Interface Web", version="1.0.0")

INDEX = load_or_build_index(dataset_dir=DATASET_DIR, cache_path=CACHE_PATH)
ENGINE = CBIRSearchEngine(INDEX)

app.mount("/images", StaticFiles(directory=str(INDEX.dataset_dir)), name="images")

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")

_METRICS_CACHE: dict | None = None
_FIGURES_READY = False


def _serialize_result(result) -> dict:
    return {
        "rank": result.rank,
        "filename": result.filename,
        "label": result.label,
        "distance": round(float(result.distance), 5),
        "similarity_score": round(float(result.similarity_score), 5),
        "score_kind": result.score_kind,
        "is_relevant": result.is_relevant,
        "image_url": f"/images/{result.filename}",
    }


def _summarize(results: list) -> tuple[int, float | None]:
    labeled = [r for r in results if r.is_relevant is not None]
    hits = sum(1 for r in labeled if r.is_relevant)
    precision = (hits / len(labeled)) if labeled else None
    return hits, precision


@app.get("/api/info")
def api_info() -> dict:
    """Informations générales sur la base indexée."""
    return {
        "n_images": len(INDEX.filenames),
        "classes": sorted(set(INDEX.labels)),
        "dims": {
            "contour": int(INDEX.contour_raw.shape[1]),
            "skeleton": int(INDEX.skeleton_raw.shape[1]),
            "concat": int(INDEX.concat_raw.shape[1]),
        },
        "metrics": list(VALID_METRICS),
        "feature_labels": FEATURE_LABELS,
    }


@app.get("/api/gallery")
def api_gallery() -> dict:
    """Liste toutes les images indexées avec leur classe."""
    items = [
        {"filename": fname, "label": label, "image_url": f"/images/{fname}"}
        for fname, label in zip(INDEX.filenames, INDEX.labels)
    ]
    return {
        "count": len(items),
        "classes": sorted(set(INDEX.labels)),
        "items": items,
    }


@app.post("/api/search")
async def api_search(
    query: str | None = Form(None),
    feature_type: str = Form("concat"),
    metric: str = Form("cosine"),
    top_k: int = Form(12),
    file: UploadFile | None = File(None),
) -> JSONResponse:
    """
    Recherche les images les plus similaires à une requête.

    La requête peut être soit le nom d'une image de la base (``query``), soit
    une image téléversée (``file``). Le vecteur (``feature_type``) peut valoir
    ``contour``, ``skeleton``, ``concat`` ou ``compare`` (les trois à la fois).

    Détection fiable de l'origine (jamais uniquement le nom de fichier) :
    - **interne** : image identifiée dans le dataset — par nom pour une
      sélection de galerie, ou par empreinte SHA-256 pour un fichier importé
      (le nom du fichier téléversé n'est jamais utilisé comme classe) ;
      la classe Ground Truth est connue et l'évaluation est possible (LOO).
    - **externe** : image absente du dataset ; ``ground_truth_class`` vaut
      ``None`` et aucune métrique d'évaluation n'est produite.
    """
    valid_features = (*VALID_FEATURE_TYPES, "compare")
    if feature_type not in valid_features:
        raise HTTPException(400, f"Type de descripteur invalide : {feature_type}")
    if metric not in VALID_METRICS:
        raise HTTPException(400, f"Distance invalide : {metric}")
    top_k = max(1, min(int(top_k), 50))

    tmp_path: str | None = None
    preview_url: str | None = None
    in_index = False
    display_name: str | None = None

    if file is not None:
        data = await file.read()
        if not data:
            raise HTTPException(400, "Fichier image vide.")
        mime = file.content_type or "image/jpeg"
        preview_url = f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
        # Détection de l'origine par CONTENU (SHA-256) et non par le nom :
        # une image téléversée identique à une image du dataset est traitée
        # comme une requête interne (classe réelle + exclusion Leave-One-Out).
        digest = hashlib.sha256(data).hexdigest()
        match_idx = INDEX.file_hashes.index(digest) if digest in INDEX.file_hashes else None
        if match_idx is not None:
            query_ref = INDEX.filenames[match_idx]
            in_index = True
            display_name = INDEX.filenames[match_idx]
        else:
            suffix = Path(file.filename or "query.jpg").suffix or ".jpg"
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            tmp.write(data)
            tmp.close()
            tmp_path = tmp.name
            query_ref = tmp_path
            in_index = False
            display_name = file.filename or "image importée"
    elif query:
        query_ref = query
        display_name = Path(query).name
        in_index = Path(query).name in INDEX.filenames
        if in_index:
            preview_url = f"/images/{Path(query).name}"
    else:
        raise HTTPException(400, "Aucune image requête fournie.")

    try:
        response: dict = {
            "metric": metric,
            "top_k": top_k,
            "feature_type": feature_type,
        }

        if feature_type == "compare":
            groups: dict[str, dict] = {}
            q_name = q_label = None
            for f_type in VALID_FEATURE_TYPES:
                name, label, results = ENGINE.search(
                    query_ref, f_type, metric, top_k, exclude_self=True
                )
                q_name, q_label = name, label
                group: dict = {
                    "feature_type": f_type,
                    "label": FEATURE_LABELS[f_type],
                    "results": [_serialize_result(r) for r in results],
                }
                # Le résumé d'évaluation n'est produit que si un Ground Truth
                # réel existe (requête interne) ; sinon hit/précision restent None.
                if q_label is not None:
                    group["hits"], group["precision"] = _summarize(results)
                else:
                    group["hits"], group["precision"] = None, None
                groups[f_type] = group
            response["mode"] = "compare"
            response["groups"] = groups
        else:
            name, label, results = ENGINE.search(
                query_ref, feature_type, metric, top_k, exclude_self=True
            )
            q_name, q_label = name, label
            response["mode"] = "single"
            response["results"] = [_serialize_result(r) for r in results]
            if q_label is not None:
                response["hits"], response["precision"] = _summarize(results)
            else:
                response["hits"], response["precision"] = None, None

        # Origine fiable : la classe Ground Truth n'existe que si l'image
        # appartient réellement au dataset (détection par nom de galerie ou par
        # empreinte SHA-256 du contenu). Une requête externe a ground_truth_class
        # = None et is_external = True : aucune évaluation n'est possible.
        response["query"] = {
            "name": q_name,
            "label": q_label,
            "ground_truth_class": q_label,
            "is_external": q_label is None,
            "preview_url": preview_url,
            "in_index": in_index,
        }
        return JSONResponse(response)
    except FileNotFoundError:
        raise HTTPException(400, "Image requête illisible ou introuvable.")
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


@app.get("/api/metrics")
def api_metrics() -> dict:
    """Tableau des performances (Leave-One-Out strict) pour tous les vecteurs et distances."""
    global _METRICS_CACHE
    if _METRICS_CACHE is not None:
        return _METRICS_CACHE

    rows = []
    for f_type in VALID_FEATURE_TYPES:
        for metric in VALID_METRICS:
            res = evaluate_retrieval(INDEX, feature_type=f_type, metric=metric)
            rows.append(
                {
                    "feature_type": f_type,
                    "feature_label": FEATURE_LABELS[f_type],
                    "metric": metric,
                    "mAP": round(res["mAP"] * 100, 2),
                    "P@1": round(res["P@1"] * 100, 2),
                    "P@5": round(res["P@5"] * 100, 2),
                    "P@10": round(res["P@10"] * 100, 2),
                    "R-Precision": round(res["R-Precision"] * 100, 2),
                    "BullsEye": round(res["BullsEye"] * 100, 2),
                    "Recall@2N": round(res["Recall@2N"] * 100, 2),
                }
            )

    contour_all = evaluate_per_class(INDEX, "contour", metric="cosine")
    skel_all = evaluate_per_class(INDEX, "skeleton", metric="cosine")
    concat_all = evaluate_per_class(INDEX, "concat", metric="cosine")
    per_class = []
    for cls_name in sorted(contour_all):
        contour = contour_all
        skel = skel_all
        concat = concat_all
        per_class.append(
            {
                "class": cls_name,
                "count": contour[cls_name]["count"],
                "contour": round(contour[cls_name]["mAP"] * 100, 2),
                "skeleton": round(skel[cls_name]["mAP"] * 100, 2),
                "concat": round(concat[cls_name]["mAP"] * 100, 2),
            }
        )

    _METRICS_CACHE = {"rows": rows, "per_class": per_class, "protocol": "Leave-One-Out strict"}
    return _METRICS_CACHE


@app.get("/api/figures")
def api_figures() -> dict:
    """Catalogue des figures analytiques (générées à la demande si absentes)."""
    global _FIGURES_READY
    if not _FIGURES_READY:
        missing = [name for name, _, _ in FIGURE_CATALOG if not (FIGURES_DIR / name).exists()]
        if missing:
            try:
                from cbir.visualization import generate_all_figures

                generate_all_figures(INDEX, out_dir=FIGURES_DIR)
            except Exception:  # pragma: no cover - dégradation gracieuse
                pass
        _FIGURES_READY = True

    items = [
        {
            "filename": name,
            "title": title,
            "description": description,
            "image_url": f"/figures/{name}",
            "available": (FIGURES_DIR / name).exists(),
        }
        for name, title, description in FIGURE_CATALOG
    ]
    return {"count": sum(1 for it in items if it["available"]), "items": items}


@app.get("/api/health")
def api_health() -> dict:
    return {"status": "ok", "n_images": len(INDEX.filenames)}


app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
