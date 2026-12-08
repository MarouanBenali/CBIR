"""
Interface en ligne de commande (CLI) du système CBIR basé sur la forme.

Exemples d'utilisation :
    python main.py index --dataset Formes
    python main.py search --query apple-1.jpg --features concat --metric cosine --top-k 10
    python main.py compare --query chopper-01.jpg --metric cosine --top-k 5
    python main.py evaluate --per-class
    python main.py report-figures --out-dir figures
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from cbir.evaluation import evaluate_per_class, evaluate_retrieval
from cbir.indexer import VALID_FEATURE_TYPES, load_or_build_index
from cbir.search import CBIRSearchEngine, VALID_METRICS
from cbir.visualization import generate_all_figures


def _print_banner(title: str) -> None:
    line = "=" * 78
    print(f"\n{line}\n  {title}\n{line}")


def _print_search_results(
    query_name: str,
    query_label: str | None,
    feature_type: str,
    metric: str,
    results: list,
) -> None:
    _print_banner(
        f"RECHERCHE CBIR | Requête : {query_name} "
        f"(classe : {query_label if query_label is not None else 'inconnue (requête externe)'}) "
        f"| Vecteur : {feature_type} | Distance : {metric}"
    )
    score_col = "Cos.Sim" if metric.lower() == "cosine" else "Score(ind)"
    header = f"{'Rang':>4}  {'Fichier':<20} {'Classe':<12} {'Distance':>10} {score_col:>11}  {'Pertinent'}"
    print(header)
    print("-" * len(header))
    hits = 0
    for r in results:
        if r.is_relevant is True:
            rel_str = "[OUI]"
            hits += 1
        elif r.is_relevant is False:
            rel_str = "[NON]"
        else:
            rel_str = "[-]"
        print(
            f"{r.rank:>4}  {r.filename:<20} {r.label:<12} {r.distance:>10.4f} {r.similarity_score:>11.4f}  {rel_str}"
        )
    if metric.lower() == "cosine":
        print("\nNote : Cos.Sim = 1 - distance cosinus ∈ [-1, 1] (similarité angulaire exacte).")
    else:
        print(
            "\nNote : Score(ind) = 1 / (1 + d/échelle) ∈ (0, 1] est un score indicatif non calibré ; "
            "le classement repose sur la distance."
        )
    if results and results[0].is_relevant is not None:
        print(
            f"Précision@{len(results)} sur cette requête : "
            f"{hits}/{len(results)} ({100.0 * hits / len(results):.1f}%)"
        )


def cmd_index(args: argparse.Namespace) -> int:
    _print_banner(f"INDEXATION DE LA BASE : {args.dataset}")
    idx = load_or_build_index(
        dataset_dir=args.dataset,
        cache_path=args.cache,
        force_rebuild=args.rebuild,
        verbose=True,
    )
    print(
        f"\nIndex prêt : {len(idx.filenames)} images | "
        f"Contour={idx.contour_raw.shape[1]} dim | "
        f"Squelette={idx.skeleton_raw.shape[1]} dim | "
        f"Concat={idx.concat_raw.shape[1]} dim"
    )
    if idx.build_seconds > 0:
        print(f"Temps d'extraction : {idx.build_seconds:.2f} s")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    idx = load_or_build_index(dataset_dir=args.dataset, cache_path=args.cache)
    engine = CBIRSearchEngine(idx)
    q_name, q_lbl, results = engine.search(
        query=args.query,
        feature_type=args.features,
        metric=args.metric,
        top_k=args.top_k,
        exclude_self=not args.include_self,
    )
    _print_search_results(q_name, q_lbl, args.features, args.metric, results)
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    idx = load_or_build_index(dataset_dir=args.dataset, cache_path=args.cache)
    engine = CBIRSearchEngine(idx)
    for f_type in VALID_FEATURE_TYPES:
        q_name, q_lbl, results = engine.search(
            query=args.query,
            feature_type=f_type,
            metric=args.metric,
            top_k=args.top_k,
            exclude_self=True,
        )
        _print_search_results(q_name, q_lbl, f_type, args.metric, results)
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    idx = load_or_build_index(dataset_dir=args.dataset, cache_path=args.cache)
    _print_banner("ÉVALUATION QUANTITATIVE GLOBALE (Protocole Leave-One-Out)")
    print(
        f"Base : {len(idx.filenames)} images indexées | "
        f"Requêtes évaluables (>=2 instances) : "
        f"{evaluate_retrieval(idx, 'contour', 'cosine')['n_queries']} "
        f"(classe singleton 'car-01.jpg' conservée comme distracteur)\n"
    )
    header = (
        f"{'Descripteur':<16} {'Distance':<11} {'mAP':>7} {'P@1':>7} "
        f"{'P@5':>7} {'P@10':>7} {'R-Prec':>8} {'BullEye':>9} {'Rec@2N':>8}"
    )
    print(header)
    print("-" * len(header))
    for f_type in VALID_FEATURE_TYPES:
        for metric in VALID_METRICS:
            res = evaluate_retrieval(idx, feature_type=f_type, metric=metric)
            print(
                f"{f_type:<16} {metric:<11} "
                f"{res['mAP']*100:>6.2f}% {res['P@1']*100:>6.2f}% "
                f"{res['P@5']*100:>6.2f}% {res['P@10']*100:>6.2f}% "
                f"{res['R-Precision']*100:>7.2f}% {res['BullsEye']*100:>8.2f}% "
                f"{res['Recall@2N']*100:>7.2f}%"
            )
        print("-" * len(header))
    print(
        "\nNote : BullEye = Bull's Eye Percentage (MPEG-7) = pertinents dans les 2N premiers / "
        "min(2N, |galerie|) ;\n       Rec@2N = pertinents dans les 2N premiers / (N - 1) "
        "(rappel, métrique distincte)."
    )

    if args.per_class:
        metric = args.metric
        _print_banner(f"DÉTAIL PAR CLASSE (mAP, distance : {metric})")
        c_cls = evaluate_per_class(idx, "contour", metric=metric)
        s_cls = evaluate_per_class(idx, "skeleton", metric=metric)
        b_cls = evaluate_per_class(idx, "concat", metric=metric)
        h2 = f"{'Classe':<12} {'N':>4}  {'Contour mAP':>12}  {'Squelette mAP':>14}  {'Concat mAP':>12}  {'Meilleur'}"
        print(h2)
        print("-" * len(h2))
        for cls_name in c_cls:
            vc = c_cls[cls_name]["mAP"] * 100
            vs = s_cls[cls_name]["mAP"] * 100
            vb = b_cls[cls_name]["mAP"] * 100
            best = max([("Contour", vc), ("Squelette", vs), ("Concat", vb)], key=lambda t: t[1])[0]
            print(
                f"{cls_name:<12} {c_cls[cls_name]['count']:>4}  "
                f"{vc:>11.2f}%  {vs:>13.2f}%  {vb:>11.2f}%  {best}"
            )
    return 0


def cmd_report_figures(args: argparse.Namespace) -> int:
    idx = load_or_build_index(dataset_dir=args.dataset, cache_path=args.cache)
    paths = generate_all_figures(idx, out_dir=args.out_dir)
    _print_banner("FIGURES GÉNÉRÉES")
    for p in paths:
        print(f"  - {Path(p).resolve()}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    # Options communes acceptées APRÈS la sous-commande (ex: "index --dataset Formes").
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--dataset", default="Formes", help="Dossier contenant les images binaires.")
    common.add_argument("--cache", default=".cbir_index.npz", help="Fichier cache de l'index.")

    parser = argparse.ArgumentParser(
        description="Système CBIR basé exclusivement sur les descripteurs de forme (Contour & Squelette)."
    )

    sub = parser.add_subparsers(dest="command")

    p_idx = sub.add_parser("index", parents=[common], help="Indexer les images de la base.")
    p_idx.add_argument("--rebuild", action="store_true", help="Forcer la ré-extraction.")

    p_search = sub.add_parser("search", parents=[common], help="Rechercher les images les plus similaires.")
    p_search.add_argument("--query", required=True, help="Nom ou chemin de l'image requête.")
    p_search.add_argument(
        "--features",
        default="concat",
        choices=VALID_FEATURE_TYPES,
        help="Vecteur de descripteurs à utiliser.",
    )
    p_search.add_argument(
        "--metric",
        default="cosine",
        choices=VALID_METRICS,
        help="Distance de similarité.",
    )
    p_search.add_argument("--top-k", type=int, default=10, help="Nombre de résultats à afficher.")
    p_search.add_argument("--include-self", action="store_true", help="Inclure l'image requête.")

    p_cmp = sub.add_parser("compare", parents=[common], help="Comparer Contour vs Squelette vs Concat sur une requête.")
    p_cmp.add_argument("--query", required=True, help="Nom ou chemin de l'image requête.")
    p_cmp.add_argument("--metric", default="cosine", choices=VALID_METRICS)
    p_cmp.add_argument("--top-k", type=int, default=5)

    p_eval = sub.add_parser("evaluate", parents=[common], help="Évaluer les performances globales du système.")
    p_eval.add_argument("--per-class", action="store_true", help="Afficher les résultats par classe.")
    p_eval.add_argument("--metric", default="manhattan", choices=VALID_METRICS)

    p_fig = sub.add_parser("report-figures", parents=[common], help="Générer les graphiques d'analyse.")
    p_fig.add_argument("--out-dir", default="figures", help="Dossier de sortie des figures.")

    sub.add_parser("demo", parents=[common], help="Démonstration complète (indexation + recherche + évaluation).")
    return parser


def main(argv: list[str] | None = None) -> int:
    # Évite les UnicodeEncodeError sur la console Windows (cp1252) avec certains symboles.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    parser = build_parser()
    args = parser.parse_args(argv)

    dataset = getattr(args, "dataset", "Formes")
    cache = getattr(args, "cache", ".cbir_index.npz")

    if args.command is None or args.command == "demo":
        args_idx = argparse.Namespace(dataset=dataset, cache=cache, rebuild=False)
        cmd_index(args_idx)
        args_cmp = argparse.Namespace(
            dataset=dataset, cache=cache, query="chopper-01.jpg", metric="cosine", top_k=5
        )
        cmd_compare(args_cmp)
        args_eval = argparse.Namespace(
            dataset=dataset, cache=cache, per_class=True, metric="manhattan"
        )
        return cmd_evaluate(args_eval)

    handlers = {
        "index": cmd_index,
        "search": cmd_search,
        "compare": cmd_compare,
        "evaluate": cmd_evaluate,
        "report-figures": cmd_report_figures,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
