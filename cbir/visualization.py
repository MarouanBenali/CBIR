"""
Génération des figures analytiques pour le rapport CBIR.

Produit 5 figures haute résolution (300 DPI) :
1. fig1_preprocessing_pipeline.png : Illustration du prétraitement et du squelette
   sur des cas variés (bruit JPEG, contact au bord, formes articulées/pleines).
2. fig2_metrics_comparison.png : Comparaison globale (mAP, P@1, P@5, Bull's Eye)
   par type de descripteur et par métrique de distance.
3. fig3_pr_curves.png : Courbes Précision-Rappel interpolées (Contour vs Squelette vs Concat).
4. fig4_per_class_ap.png : Comparaison de l'Average Precision par classe.
5. fig5_query_examples.png : Exemples visuels de requêtes Top-5 (apple, chopper, camel, car-01).
6. fig6_class_distribution.png : Distribution du nombre d'images par classe.
7. fig7_dataset_samples.png : Un exemple représentatif par classe.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .evaluation import (
    compute_precision_recall_curve,
    evaluate_per_class,
    evaluate_retrieval,
)
from .indexer import CBIRIndex
from .preprocessing import preprocess_image
from .search import CBIRSearchEngine
from .skeleton_descriptors import extract_skeleton_vector


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)


def plot_preprocessing_examples(dataset_dir: Path, out_path: Path) -> None:
    """Figure 1 : Pipeline de prétraitement + squelette sur 4 images représentatives."""
    samples = ["bat-4.jpg", "bell-5.jpg", "chopper-17.jpg", "children-1.jpg"]
    fig, axes = plt.subplots(len(samples), 4, figsize=(11.5, 9.5))
    col_titles = [
        "1. Image originale",
        "2. Otsu + LCC\n(nettoyée)",
        "3. Normalisée\n(160×160 + marge)",
        "4. Squelette Zhang-Suen\n+ élagage",
    ]

    for row, fname in enumerate(samples):
        fpath = str(dataset_dir / fname)
        steps = preprocess_image(fpath, return_steps=True)
        _, skel_details = extract_skeleton_vector(steps["normalized"], return_details=True)
        skel = skel_details["skeleton"]
        norm = steps["normalized"]

        # Superposer le squelette en rouge sur la silhouette grisée pour une lecture nette
        overlay = np.zeros((*norm.shape, 3), dtype=np.uint8)
        overlay[norm > 0] = [215, 225, 240]
        # Dilater légèrement le squelette de 1 px uniquement pour l'affichage lisible
        skel_vis = cv2.dilate((skel * 255).astype(np.uint8), np.ones((2, 2), np.uint8))
        overlay[skel_vis > 0] = [210, 35, 35]

        imgs = [steps["gray"], steps["lcc"], norm, overlay]
        for col, im in enumerate(imgs):
            ax = axes[row, col]
            if im.ndim == 2:
                ax.imshow(im, cmap="gray")
            else:
                ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(col_titles[col], pad=8)
            if col == 0:
                ax.set_ylabel(fname, fontsize=10, fontweight="bold", labelpad=8)

    fig.suptitle(
        "Chaîne de prétraitement et extraction du squelette topologique",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_global_comparison(index: CBIRIndex, out_path: Path) -> None:
    """Figure 2 : Comparaison mAP et Bull's Eye Percentage par descripteur et distance."""
    features = [("contour", "Forme / Contour"), ("skeleton", "Squelette"), ("concat", "Concaténation (C+S)")]
    metrics = [("euclidean", "Euclidienne (L2)"), ("manhattan", "Manhattan (L1)"), ("cosine", "Cosinus"), ("canberra", "Canberra")]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=False)
    x = np.arange(len(metrics))
    width = 0.25
    colors = ["#2563eb", "#ea580c", "#16a34a"]

    for panel_idx, (score_key, panel_title) in enumerate(
        [
            ("mAP", "Mean Average Precision (mAP)"),
            ("BullsEye", "Bull's Eye Percentage (MPEG-7, seuil 2N)"),
        ]
    ):
        ax = axes[panel_idx]
        panel_max = 0.0
        for f_idx, (f_key, f_label) in enumerate(features):
            vals = [evaluate_retrieval(index, f_key, m_key)[score_key] * 100.0 for m_key, _ in metrics]
            panel_max = max(panel_max, max(vals))
            bars = ax.bar(x + (f_idx - 1) * width, vals, width, label=f_label, color=colors[f_idx], alpha=0.9)
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 0.8,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    fontweight="bold",
                )
        ax.set_title(panel_title)
        ax.set_xticks(x)
        ax.set_xticklabels([m_lbl for _, m_lbl in metrics], rotation=12)
        # Échelles indépendantes : le Bull's Eye (dénominateur 2N) est structurellement
        # plus petit que le mAP, il ne faut donc pas partager l'axe des ordonnées.
        ax.set_ylim(0.0, max(panel_max * 1.18, 10.0))
        ax.set_ylabel("Score (%)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=3, frameon=True, fontsize=9.5)
    fig.suptitle(
        "Comparaison des performances selon le vecteur de descripteurs et la distance",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.87])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_pr_curves(index: CBIRIndex, out_path: Path, metric: str = "cosine") -> None:
    """Figure 3 : Courbes Précision-Rappel comparatives."""
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    configs = [
        ("contour", "Forme / Contour (47 dim.)", "#2563eb", "o-"),
        ("skeleton", "Squelette (36 dim.)", "#ea580c", "s--"),
        ("concat", "Concaténation C+S (83 dim.)", "#16a34a", "^-"),
    ]
    for f_key, label, color, style in configs:
        rec, prec = compute_precision_recall_curve(index, f_key, metric=metric)
        res = evaluate_retrieval(index, f_key, metric=metric)
        ax.plot(
            rec * 100.0,
            prec * 100.0,
            style,
            color=color,
            linewidth=2.2,
            markersize=5.5,
            label=f"{label} — mAP = {res['mAP']*100:.1f}%",
        )

    ax.set_title(f"Courbes Précision-Rappel interpolées (distance : {metric})")
    ax.set_xlabel("Rappel (%)")
    ax.set_ylabel("Précision (%)")
    ax.set_xlim(0, 102)
    ax.set_ylim(40, 103)
    ax.legend(loc="lower left", fontsize=9.5)
    plt.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_per_class_comparison(index: CBIRIndex, out_path: Path, metric: str = "manhattan") -> None:
    """Figure 4 : Average Precision (AP) par classe pour Contour vs Squelette vs Concat."""
    c_res = evaluate_per_class(index, "contour", metric=metric)
    s_res = evaluate_per_class(index, "skeleton", metric=metric)
    b_res = evaluate_per_class(index, "concat", metric=metric)

    classes = list(c_res.keys())
    x = np.arange(len(classes))
    width = 0.26

    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    ax.bar(x - width, [c_res[c]["mAP"] * 100 for c in classes], width, label="Forme / Contour", color="#2563eb")
    ax.bar(x, [s_res[c]["mAP"] * 100 for c in classes], width, label="Squelette", color="#ea580c")
    ax.bar(x + width, [b_res[c]["mAP"] * 100 for c in classes], width, label="Concaténation (C+S)", color="#16a34a")

    ax.set_title(f"Précision Moyenne (mAP) par classe — distance {metric}", pad=26)
    ax.set_xticks(x)
    ax.set_xticklabels(classes, fontsize=10)
    ax.set_ylabel("mAP (%)")
    ax.set_ylim(40, 106)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=3, frameon=True, fontsize=9.5)
    plt.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_query_examples(index: CBIRIndex, out_path: Path, feature_type: str = "concat", metric: str = "cosine") -> None:
    """Figure 5 : Planche visuelle de 4 requêtes et leurs Top-5 résultats."""
    engine = CBIRSearchEngine(index)
    queries = ["apple-1.jpg", "chopper-01.jpg", "camel-10.jpg", "car-01.jpg"]

    fig, axes = plt.subplots(len(queries), 6, figsize=(12.0, 8.6))
    for row, qname in enumerate(queries):
        _, q_lbl, results = engine.search(qname, feature_type=feature_type, metric=metric, top_k=5)
        q_img = cv2.imread(str(Path(index.dataset_dir) / qname), cv2.IMREAD_GRAYSCALE)

        ax0 = axes[row, 0]
        ax0.imshow(q_img, cmap="gray")
        ax0.set_title(f"Requête\n{qname}", fontsize=9, fontweight="bold", color="#1e3a8a")
        ax0.set_xticks([])
        ax0.set_yticks([])
        for spine in ax0.spines.values():
            spine.set_edgecolor("#1e3a8a")
            spine.set_linewidth(2.2)

        for col, res in enumerate(results, start=1):
            r_img = cv2.imread(res.filepath, cv2.IMREAD_GRAYSCALE)
            ax = axes[row, col]
            ax.imshow(r_img, cmap="gray")
            ok_color = "#15803d" if res.is_relevant else "#b91c1c"
            if qname == "car-01.jpg":
                ok_color = "#475569"
            if res.score_kind == "cosine_similarity":
                score_txt = f"cos={res.similarity_score:.2f}"
            else:
                score_txt = f"d={res.distance:.2f}"
            ax.set_title(
                f"#{res.rank} {res.filename}\n{score_txt}",
                fontsize=8,
                color=ok_color,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor(ok_color)
                spine.set_linewidth(1.5)

    fig.suptitle(
        f"Exemples de recherche Top-5 (vecteur : {feature_type}, distance : {metric})",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95], h_pad=1.6)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_class_distribution(index: CBIRIndex, out_path: Path) -> None:
    """Figure 6 : Distribution du nombre d'images par classe (les singletons en rouge)."""
    counts = Counter(index.labels)
    classes = sorted(counts)
    values = [counts[c] for c in classes]

    fig, ax = plt.subplots(figsize=(9.8, 4.6))
    bar_colors = ["#b91c1c" if v < 5 else "#2563eb" for v in values]
    bars = ax.bar(classes, values, color=bar_colors, alpha=0.92)
    for bar, v in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 0.12,
            str(v),
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_title("Distribution des images par classe (base complète)")
    ax.set_xlabel("Classe")
    ax.set_ylabel("Nombre d'images")
    ax.set_ylim(0, max(values) + 2.5)
    ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_dataset_samples(index: CBIRIndex, out_path: Path) -> None:
    """Figure 7 : Grille d'un exemple représentatif par classe (avec effectif)."""
    labels = index.labels
    classes = sorted(set(labels))
    counts = Counter(labels)

    ncols = 5
    nrows = int(np.ceil(len(classes) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12.6, 2.7 * nrows))
    axes = np.atleast_2d(axes)

    for ax, cls in zip(axes.ravel(), classes):
        idx = labels.index(cls)
        img = cv2.imread(index.filepaths[idx], cv2.IMREAD_GRAYSCALE)
        ax.imshow(img, cmap="gray")
        ax.set_title(f"{cls}  (N={counts[cls]})", fontsize=10, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    for ax in axes.ravel()[len(classes):]:
        ax.axis("off")

    fig.suptitle("Un exemple représentatif par classe", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def generate_all_figures(index: CBIRIndex, out_dir: str | Path = "figures") -> list[Path]:
    """Génère toutes les figures analytiques dans ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = [
        out / "fig1_preprocessing_pipeline.png",
        out / "fig2_metrics_comparison.png",
        out / "fig3_pr_curves.png",
        out / "fig4_per_class_ap.png",
        out / "fig5_query_examples.png",
        out / "fig6_class_distribution.png",
        out / "fig7_dataset_samples.png",
    ]
    plot_preprocessing_examples(Path(index.dataset_dir), paths[0])
    plot_global_comparison(index, paths[1])
    plot_pr_curves(index, paths[2], metric="cosine")
    plot_per_class_comparison(index, paths[3], metric="cosine")
    plot_query_examples(index, paths[4], feature_type="concat", metric="cosine")
    plot_class_distribution(index, paths[5])
    plot_dataset_samples(index, paths[6])
    return paths
