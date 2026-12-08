# Système CBIR par Descripteurs de Forme (Contour & Squelette)

Système d'indexation et de recherche d'images par le contenu (*Content-Based Image Retrieval*, CBIR) reposant exclusivement sur des descripteurs de forme (contour/région et squelette topologique), évalué sur la base d'images binaires `Formes/` (180 images : 9 classes principales de 19–20 images et 1 classe singleton `car-01.jpg`).

## Structure du projet

```text
.
├── Formes/                     # Base d'images binaires (180 images JPEG)
├── cbir/                       # Package Python principal
│   ├── preprocessing.py        # Binarisation Otsu, LCC, padding 160x160, Zhang-Suen, élagage
│   ├── contour_descriptors.py  # 5 familles de descripteurs forme/contour (47 dim.)
│   ├── skeleton_descriptors.py # Graphe squelettique non redondant + 5 familles (36 dim.)
│   ├── indexer.py              # Extraction, validation cache SHA-256 (.npz) et stats z-score
│   ├── search.py               # Recherche par similarité (L2, L1, Cosinus, Canberra)
│   ├── evaluation.py           # Protocole Leave-One-Out strict sans fuite statistique
│   └── visualization.py        # Génération des 7 figures analytiques (220 DPI)
├── webapp/                     # Interface web (FastAPI + frontend HTML/CSS/JS)
│   ├── app.py                  # API REST (info, galerie, recherche, métriques, figures)
│   └── static/                 # app.js, index.html, style.css
├── tests/
│   └── test_cbir.py            # Suite de tests unitaires et d'intégration (35 tests pytest)
├── figures/                    # Figures générées pour le rapport et l'interface
├── main.py                     # Interface CLI en terminal
├── setup.bat                   # Installation automatique (venv + dépendances + index)
├── run.bat                     # Démarrage du serveur web et ouverture du navigateur
├── pyproject.toml              # Dépendances et configuration pytest
└── Rapport-MarouanBENALI.pdf   # Livrable PDF d'analyse et justifications
```

## Descripteurs implémentés et propriétés d'invariance

### 1. Vecteur Forme / Contour (47 dimensions)
1. **Indices géométriques (6 dim.)** : circularité ($4\pi A / P^2$), solidité ($A / A_{\text{conv}}$), convexité ($P_{\text{conv}} / P$), rectangularité orientée, ratio d'aspect minimal, excentricité d'inertie.

2. **Moments invariants de Hu (7 dim.)** : transformation logarithmique signée des 7 moments centraux normalisés ($h_1..h_6$ invariants en translation, échelle et rotation ; $h_7$ change de signe sous réflexion).

3. **Descripteurs de Fourier du contour (16 dim.)** : magnitudes normalisées $L_2$ des harmoniques basses fréquences complexes ($k \in \{1..8\} \cup \{-8..-1\}$) sur contour ré-échantillonné à 128 points.

4. **Signature radiale normalisée (10 dim.)** : écart-type, asymétrie (*skewness*), aplatissement (*kurtosis*), rapport $r_{\min}/r_{\max}$ et histogramme à 6 classes des distances centroïde-contour.

5. **Histogramme de courbure multi-échelle (8 dim.)** : moyenne, écart-type et histogramme à 6 classes des angles de rotation tangents (pas $\delta = 4$ sur 128 points).

*Note d'invariance :* en géométrie continue ces descripteurs sont invariants en translation, échelle et rotation ; sur grille discrète (raster), les mesures sensibles au périmètre et à la courbure discrète ainsi que les moments d'ordre élevé ($h_4..h_7$) ne sont qu'approximativement invariants.

### 2. Vecteur Squelette (36 dimensions)
Le squelette (Zhang-Suen + élagage 3 itérations) est représenté par un **graphe 8-connexe non redondant** $G=(V, E)$ : arêtes 4-connexes de poids $1.0$, arêtes diagonales de poids $\sqrt{2}$ ajoutées **uniquement** lorsqu'aucun voisin 4-connexe intermédiaire n'est actif (éliminant les raccourcis diagonaux dans les escaliers et aux jonctions). Les pixels de jonction connexes (degré $\ge 3$) sont regroupés en régions uniques et les micro-ponts internes ($\le 2$ px) sont absorbés.

1. **Topologie du graphe squelettique (5 dim.)** : points terminaux (degré 1 dans $G$), régions de jonction, branches topologiques valides, ratios $N_{\text{junc}}/N_{\text{end}}$ et $N_{\text{end}}/N_{\text{branches}}$.
2. **Géométrie des branches (5 dim.)** : longueur d'arc euclidienne totale normalisée par le rayon de giration ($L_{\text{arc}} / R_{\text{gir}}$), longueur d'arc moyenne/écart-type/max normalisées, tortuosité moyenne pondérée.
3. **Axe médian / Rayons inscrits (10 dim.)** : transformée en distance euclidienne évaluée sur le squelette ($\bar{r}/R_{\text{gir}}$, $\sigma_r/\bar{r}$, $\bar{r}_{\text{end}}/r_{\max}$, $r_{\max}/L_{\text{arc}}$ et histogramme à 6 classes).
4. **Moments spatiaux du squelette (8 dim.)** : 7 moments de Hu normalisés pour une courbe 1D ($\eta_{pq} = \mu_{pq} / (m_{00} \cdot L_{\text{arc}}^{p+q})$) préservant l'invariance d'échelle + excentricité du squelette.
5. **Distances géodésiques (8 dim.)** : plus courts chemins pondérés (Dijkstra) sur $G$ entre sommets connexes atteignables : ratio diamètre géodésique / diamètre euclidien et histogramme à 7 classes.

*Limites en espace discret :* les comptages topologiques du squelette ($N_{\text{end}}, N_{\text{junc}}, N_{\text{branches}}$) restent sensibles au crénelage raster et aux rotations non multiples de $90^\circ$.

## Protocole d'évaluation, normalisation et score de similarité

- **Protocole Leave-One-Out strict** : pour chaque requête $i$, $i$ est exclue de la galerie ; moyenne et écart-type (z-score, sans utilisation d'étiquettes) sont calculés **uniquement** sur les $N-1$ images de la galerie avant normalisation et classement.
- **Validation du cache** : `.cbir_index.npz` stocke la version du schéma (`2.0`) et les empreintes **SHA-256** de chaque image afin d'invalider le cache en cas d'ajout, de suppression ou de modification d'un fichier.
- **Interprétation des scores** : pour `cosine`, `similarity_score = 1 - distance` est la similarité cosinus exacte $\in [-1, 1]$. Pour `euclidean`, `manhattan` et `canberra`, le score affiché est un **score indicatif monotone** non calibré `1 / (1 + d/échelle)` $\in (0, 1]$ ; le classement repose exclusivement sur la distance.

## Utilisation via le terminal

```bash
# Ré-indexer la base d'images
python main.py index --dataset Formes --rebuild

# Rechercher les images les plus similaires
python main.py search --query apple-1.jpg --features concat --metric cosine --top-k 10
python main.py search --query Formes/chopper-01.jpg --features skeleton --metric manhattan --top-k 5

# Comparer Contour vs Squelette vs Concaténation sur une requête
python main.py compare --query camel-10.jpg --metric cosine --top-k 5

# Évaluation quantitative Leave-One-Out stricte (globale et par classe)
python main.py evaluate --per-class --metric cosine

# Générer les figures analytiques (utilisées par le rapport et l'interface web)
python main.py report-figures --out-dir figures
```

Le rapport d'analyse et de justification est fourni sous forme PDF :
**`Rapport-MarouanBENALI.pdf`**. Il documente et justifie les prétraitements, les
descripteurs (avec leur formulation mathématique), les distances, le protocole
Leave-One-Out et les métriques, et présente les **résultats exacts** recalculés sur
les 180 images ainsi que les 7 figures analytiques.

## Interface Web (FastAPI)

Une interface web interactive complète est fournie dans le dossier `webapp/`.
Elle permet d'explorer la base d'images, de lancer une recherche par clic ou par
téléversement, de comparer les trois vecteurs (Contour / Squelette / Concaténation)
et de consulter les performances du système.

### Démarrage rapide (Windows) — recommandé

```bat
setup.bat   :: à lancer une seule fois (créé .venv, installe les dépendances, construit l'index)
run.bat     :: démarre le serveur et ouvre l'interface dans le navigateur
```

### Démarrage manuel

```bash
# Installer les dépendances de l'interface
pip install "fastapi>=0.110" "uvicorn[standard]>=0.27" "python-multipart>=0.0.9"

# Lancer le serveur (depuis la racine du projet)
uvicorn webapp.app:app --reload
# puis ouvrir http://127.0.0.1:8000
```

Fonctionnalités : galerie filtrable par classe, recherche par clic sur une image
ou par téléversement, sélection du vecteur et de la distance, top-K réglable,
mode comparaison des trois vecteurs côte à côte, tableau des performances
(mAP, P@K, R-Precision, Bull's Eye Percentage, Recall@2N) et section
**« Analyse graphique »** présentant les 7 figures analytiques (prétraitement,
comparaison mAP / Bull's Eye, courbes Précision-Rappel, mAP par classe,
exemples Top-5, distribution des classes et exemples par classe). Le Bull's Eye
Percentage suit la définition MPEG-7 (pertinents parmi les 2N premiers / min(2N, |galerie|)) ;
le Recall@2N est la métrique de rappel distincte (pertinents parmi les 2N premiers / (N − 1)).

### Requêtes internes et externes

- **Requête interne** (image du dataset, sélectionnée par clic ou téléversée — reconnue par empreinte SHA-256 du contenu) : la classe réelle, les badges de pertinence et les métriques sont affichés ; l'image requête est exclue de la galerie (Leave-One-Out).
- **Requête externe** (image hors dataset) : la classe n'est jamais déduite du nom de fichier ; l'interface affiche « Classe : inconnue (requête externe) », masque les badges et les métriques et indique « Évaluation non disponible… », tout en conservant le classement par distance de similarité.

## Tests

```bash
python -m pytest tests/ -v
```
