/* Interface web CBIR — logique côté client (recherche, comparaison, métriques). */

const state = {
  feature: "concat",
  metric: "cosine",
  topK: 12,
  queryName: null, // nom d'une image de la base
  queryFile: null, // fichier téléversé
  gallery: [],
};

const $ = (sel) => document.querySelector(sel);

/* ---------- Utilitaires ---------- */

function relevanceBadge(isRelevant) {
  if (isRelevant === true) return '<span class="badge-rel ok">Pertinent</span>';
  if (isRelevant === false) return '<span class="badge-rel ko">Non</span>';
  return "";
}

function scoreLabel(scoreKind) {
  return scoreKind === "cosine_similarity" ? "Cos.Sim" : "Score";
}

function cardHTML(r) {
  return `
    <div class="card">
      <div class="img-wrap">
        <span class="badge-rank">#${r.rank}</span>
        ${relevanceBadge(r.is_relevant)}
        <img src="${r.image_url}" alt="${r.filename}" loading="lazy" />
      </div>
      <div class="info">
        <div class="fname" title="${r.filename}">${r.filename}</div>
        <span class="label-chip">${r.label}</span>
        <div class="meta">
          <span title="Distance">d=${r.distance.toFixed(4)}</span>
          <span title="${scoreLabel(r.score_kind)}">${scoreLabel(r.score_kind)}=${r.similarity_score.toFixed(3)}</span>
        </div>
      </div>
    </div>`;
}

function summaryText(data) {
  if (data.query && data.query.is_external) {
    return "Évaluation non disponible : l'image requête est externe au dataset et sa classe de référence est inconnue.";
  }
  if (data.precision === null || data.precision === undefined) {
    return `${data.results.length} résultats affichés.`;
  }
  const pct = (data.precision * 100).toFixed(1);
  return `Précision@${data.results.length} sur cette requête : ${data.hits}/${data.results.length} (${pct}%) — Pertinent = même classe que la requête.`;
}

/* Classe affichée pour la requête : vraie classe si interne, sinon mention explicite. */
function queryClassLabel(q) {
  if (q.is_external) return "Requête externe — classe inconnue";
  return `classe ${q.label || "?"}`;
}

/* ---------- Chargement des infos et de la galerie ---------- */

async function loadInfo() {
  try {
    const info = await (await fetch("/api/info")).json();
    $("#db-info").textContent =
      `${info.n_images} images · ${info.classes.length} classes · ` +
      `vecteurs ${info.dims.contour}/${info.dims.skeleton}/${info.dims.concat}D`;
  } catch (e) {
    $("#db-info").textContent = "base indisponible";
  }
}

async function loadGallery() {
  const data = await (await fetch("/api/gallery")).json();
  state.gallery = data.items;
  $("#gallery-count").textContent = `(${data.count})`;
  const filter = $("#class-filter");
  data.classes.forEach((c) => {
    const opt = document.createElement("option");
    opt.value = c;
    opt.textContent = c;
    filter.appendChild(opt);
  });
  renderGallery();
}

function renderGallery() {
  const cls = $("#class-filter").value;
  const q = $("#gallery-search").value.trim().toLowerCase();
  const items = state.gallery.filter(
    (it) => (!cls || it.label === cls) && (!q || it.filename.toLowerCase().includes(q))
  );
  const grid = $("#gallery");
  if (!items.length) {
    grid.innerHTML = '<div class="empty">Aucune image.</div>';
    return;
  }
  grid.innerHTML = items
    .map(
      (it) => `
      <div class="thumb ${it.filename === state.queryName ? "selected" : ""}"
           data-name="${it.filename}" title="${it.filename} (${it.label})">
        <img src="${it.image_url}" alt="${it.filename}" loading="lazy" />
        <span>${it.filename}</span>
      </div>`
    )
    .join("");
  grid.querySelectorAll(".thumb").forEach((el) => {
    el.addEventListener("click", () => selectGalleryQuery(el.dataset.name));
  });
}

/* ---------- Sélection de la requête ---------- */

function setQueryPreview(url, name, label) {
  const box = $("#query-preview");
  if (url) {
    box.innerHTML = `<img src="${url}" alt="requête" />`;
  } else {
    box.innerHTML = '<span class="placeholder">Aucune image sélectionnée.</span>';
  }
  $("#query-meta").textContent = name ? `${name}${label ? " — classe " + label : ""}` : "";
}

function selectGalleryQuery(name) {
  state.queryName = name;
  state.queryFile = null;
  const item = state.gallery.find((it) => it.filename === name);
  setQueryPreview(`/images/${name}`, name, item ? item.label : "");
  renderGallery();
  runSearch();
}

function handleUpload(evt) {
  const file = evt.target.files[0];
  if (!file) return;
  state.queryFile = file;
  state.queryName = null;
  setQueryPreview(URL.createObjectURL(file), file.name, "(requête externe)");
  renderGallery();
  runSearch();
}

/* ---------- Recherche ---------- */

function currentControls() {
  state.feature = $("#feature-select").value;
  state.metric = $("#metric-select").value;
  state.topK = Math.max(1, Math.min(50, parseInt($("#topk-input").value || "12", 10)));
}

async function runSearch() {
  if (!state.queryName && !state.queryFile) return;
  currentControls();

  const form = new FormData();
  if (state.queryFile) {
    form.append("file", state.queryFile);
  } else {
    form.append("query", state.queryName);
  }
  form.append("feature_type", state.feature);
  form.append("metric", state.metric);
  form.append("top_k", state.topK);

  const btn = $("#search-btn");
  btn.disabled = true;
  btn.textContent = "Recherche…";
  try {
    const resp = await fetch("/api/search", { method: "POST", body: form });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      throw new Error(err.detail || `Erreur ${resp.status}`);
    }
    renderResults(await resp.json());
  } catch (e) {
    $("#results").innerHTML = `<div class="empty">Erreur : ${e.message}</div>`;
    $("#results-summary").textContent = "";
  } finally {
    btn.disabled = false;
    btn.textContent = "Rechercher";
  }
}

function renderResults(data) {
  const q = data.query || {};
  const metricName = { cosine: "Cosinus", manhattan: "Manhattan (L1)", euclidean: "Euclidienne (L2)", canberra: "Canberra" }[data.metric] || data.metric;
  const clsLabel = queryClassLabel(q);

  // La réponse du backend fait foi sur l'origine (nom interne ou contenu SHA-256).
  if (q.name) $("#query-meta").textContent = `${q.name} — ${clsLabel}`;

  if (data.mode === "compare") {
    $("#results-title").textContent =
      `Comparaison des vecteurs — requête : ${q.name} (${clsLabel}) — distance ${metricName}`;
    const order = ["contour", "skeleton", "concat"];
    $("#results-summary").textContent = q.is_external
      ? "Évaluation non disponible : l'image requête est externe au dataset et sa classe de référence est inconnue."
      : "Chaque colonne applique le même protocole ; comparer la précision et l'ordre des voisins.";
    $("#results").innerHTML = `<div class="compare-cols">${order
      .map((key) => {
        const g = data.groups[key];
        const colSummary =
          g.hits === null || g.hits === undefined
            ? "Évaluation non disponible (requête externe)."
            : `Précision@${g.results.length} : ${g.hits}/${g.results.length} (${
                g.precision === null ? "—" : (g.precision * 100).toFixed(1) + "%"
              })`;
        return `
          <div class="compare-col">
            <h3>${g.label}</h3>
            <p class="col-summary">${colSummary}</p>
            <div class="results-grid">${g.results.map(cardHTML).join("")}</div>
          </div>`;
      })
      .join("")}</div>`;
    return;
  }

  const featureLabels = {
    contour: "Forme / Contour (47 dim.)",
    skeleton: "Squelette (36 dim.)",
    concat: "Concaténation (83 dim.)",
  };
  $("#results-title").textContent =
    `Résultats — requête : ${q.name} (${clsLabel}) · ` +
    `${featureLabels[data.feature_type] || data.feature_type} · ${metricName}`;
  $("#results-summary").textContent = summaryText(data);
  $("#results").innerHTML = data.results.length
    ? `<div class="results-grid">${data.results.map(cardHTML).join("")}</div>`
    : '<div class="empty">Aucun résultat.</div>';
}

/* ---------- Métriques ---------- */

async function loadMetrics() {
  try {
    const data = await (await fetch("/api/metrics")).json();
    renderMetrics(data);
    $("#metrics-loading").style.display = "none";
  } catch (e) {
    $("#metrics-loading").textContent = "Impossible de charger les performances.";
  }
}

function renderMetrics(data) {
  const cols = ["mAP", "P@1", "P@5", "P@10", "R-Precision", "BullsEye", "Recall@2N"];
  const colLabels = { "R-Precision": "R-Prec.", BullsEye: "Bull's Eye %", "Recall@2N": "Recall@2N" };
  const metricNames = { cosine: "Cosinus", manhattan: "Manhattan (L1)", euclidean: "Euclidienne (L2)", canberra: "Canberra" };
  // Formatage tolérant : une colonne absente (backend non redémarré) ne doit pas casser le rendu.
  const fmt = (v) => (typeof v === "number" ? `${v.toFixed(2)}%` : "—");

  // Meilleure valeur par colonne (pour surlignage)
  const best = {};
  cols.forEach((c) => (best[c] = Math.max(...data.rows.map((r) => r[c]).filter((v) => typeof v === "number"))));

  let html = "<h3>Résultats globaux (179 requêtes multi-instances)</h3>";
  html += '<table class="metrics"><thead><tr><th>Vecteur</th><th>Distance</th>' +
    cols.map((c) => `<th>${colLabels[c] || c}</th>`).join("") + "</tr></thead><tbody>";
  data.rows.forEach((r) => {
    html += `<tr><td>${r.feature_label}</td><td>${metricNames[r.metric] || r.metric}</td>` +
      cols.map((c) => `<td class="${r[c] === best[c] ? "best" : ""}">${fmt(r[c])}</td>`).join("") +
      "</tr>";
  });
  html += "</tbody></table>";

  // Tableau par classe (mAP, distance cosinus)
  html += "<h3>mAP par classe (distance cosinus)</h3>";
  html += '<table class="metrics"><thead><tr><th>Classe</th><th>N</th><th>Contour</th><th>Squelette</th><th>Concaténation</th><th>Meilleur</th></tr></thead><tbody>';
  data.per_class.forEach((r) => {
    const vals = { Contour: r.contour, Squelette: r.skeleton, Concaténation: r.concat };
    const bestKey = Object.keys(vals).reduce((a, b) => (vals[a] >= vals[b] ? a : b));
    html += `<tr><td>${r.class}</td><td>${r.count}</td>` +
      `<td>${r.contour.toFixed(2)}%</td><td>${r.skeleton.toFixed(2)}%</td><td>${r.concat.toFixed(2)}%</td>` +
      `<td class="best">${bestKey}</td></tr>`;
  });
  html += "</tbody></table>";

  $("#metrics").innerHTML = html;
}

/* ---------- Analyse graphique (figures) ---------- */

async function loadFigures() {
  try {
    const data = await (await fetch("/api/figures")).json();
    renderFigures(data);
  } catch (e) {
    $("#figures").innerHTML = '<div class="empty">Figures indisponibles.</div>';
  }
}

function renderFigures(data) {
  const items = (data.items || []).filter((it) => it.available);
  if (!items.length) {
    $("#figures").innerHTML =
      '<div class="empty">Aucune figure générée. Lancez le rapport pour les produire.</div>';
    return;
  }
  $("#figures").innerHTML = items
    .map(
      (it) => `
      <figure class="fig-card">
        <a href="${it.image_url}" target="_blank" rel="noopener">
          <img src="${it.image_url}" alt="${it.title}" loading="lazy" />
        </a>
        <figcaption>
          <strong>${it.title}</strong>
          <span>${it.description}</span>
        </figcaption>
      </figure>`
    )
    .join("");
}

/* ---------- Initialisation ---------- */

function init() {
  $("#class-filter").addEventListener("change", renderGallery);
  $("#gallery-search").addEventListener("input", renderGallery);
  $("#file-input").addEventListener("change", handleUpload);
  $("#search-btn").addEventListener("click", runSearch);
  ["#feature-select", "#metric-select", "#topk-input"].forEach((sel) =>
    $(sel).addEventListener("change", () => {
      if (state.queryName || state.queryFile) runSearch();
    })
  );

  loadInfo();
  loadGallery();
  loadMetrics();
  loadFigures();
}

document.addEventListener("DOMContentLoaded", init);
