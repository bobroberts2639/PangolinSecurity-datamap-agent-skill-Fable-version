---
name: datamap-builder
description: >
  Build interactive "datamaps" — 2D embedding maps of a dataset with hierarchically labeled
  clusters, rendered as a zoomable/searchable HTML visualization (DataMapPlot-style), plus a
  static preview PNG. Use this skill whenever the user wants a datamap, data map, datamapplot,
  embedding map, cluster map, topic map, semantic map, UMAP plot, or any "map of a dataset" /
  "map of documents" — including phrasings like "map this corpus", "visualize these records as
  clusters", "make an interactive map of this CSV/JSON dataset", or references to Nomic
  Atlas-style or connoiter-style maps. Also use it when the user has precomputed embeddings
  (.npy/.npz) and wants them laid out, clustered, and labeled. The deliverable is an interactive
  HTML datamap; do NOT use this for geographic maps (choropleths, lat/long plotting) or for
  privacy/compliance "data mapping" inventories.
---

# Datamap Builder

Build beautiful, interactive datamaps: every row of a dataset becomes a point in 2D space
(via embeddings + UMAP), clusters get human-readable labels at multiple zoom levels, and the
result is a self-contained interactive HTML file plus a static preview PNG.

The pipeline is deliberately split into two phases with **you (Claude) in the middle as the
cluster labeler**. Automated keyword labels are mediocre; you reading actual sample points and
writing real labels is what separates a great datamap from a flat scatter plot.

```
Phase 1: build   →  embeddings, UMAP layout, hierarchical clusters, cluster samples
        (you)    →  read cluster_samples.json, write labels.json (2–3 layers of labels)
Phase 2: render  →  interactive HTML + static preview PNG + manifest
```

## Step 0 — Interview: the schema conversation

Before running anything, look at the data (head, columns, row count) and settle these with the
user (use AskUserQuestion if available). This step is what makes maps rich instead of generic —
most datamaps fail by ignoring metadata:

1. **Text column** — which column carries the semantic content to embed? (Or do they have
   precomputed embeddings? Accept `.npy` / `.npz` — see `--embeddings`.)
2. **Hover fields** — which columns should appear in the tooltip?
3. **Color** — a categorical column to color points by (optional but very effective).
4. **Click-through** — a URL column so clicking a point opens something (optional).
5. **Histogram/time** — a date or numeric column for the filter-histogram widget (optional).
6. **Scale** — row count. Over ~200k rows, discuss sampling (`--sample`) before building;
   over ~50k rows, expect the embed step to take a while with the TF-IDF fallback and warn
   the user about timing.
7. **Look** — dark or light mode, title/subtitle, stock renderer vs custom template
   (see `references/custom-template.md`).

## Phase 1 — Build

Install deps once (already listed in the script header):

```bash
pip install --break-system-packages datamapplot umap-learn hdbscan scikit-learn pandas pyarrow
```

Then:

```bash
python scripts/datamap_pipeline.py build \
  --data /path/to/data.csv --text-col text \
  --workdir ./dm_work \
  [--embeddings /path/to/emb.npy]   # precomputed embeddings, row-aligned with data
  [--embedder auto|st|tfidf]        # st = sentence-transformers if installed; tfidf fallback
  [--layers 3] [--sample 50000] [--seed 42]
  [--umap-neighbors 15] [--umap-min-dist 0.1]
```

What this produces in `--workdir`:

- `manifest.json` — data hash, seeds, every parameter, library versions, row count, timings.
  This is the reproducibility contract: re-running with identical inputs reuses caches; any
  change to data or params invalidates exactly the affected stages.
- `cache/` — content-addressed `.npz` intermediates (embeddings, layout, clusters). Never
  delete these mid-project; they're what makes re-renders take seconds instead of minutes.
- `cluster_samples.json` — for each label layer and each cluster: point count, top c-TF-IDF
  keywords, and ~8 representative sample texts. **This is your labeling input.**

Long builds: run under `nohup ... &` and poll the log, since each shell call has a timeout.

## Between phases — Label the clusters (your job)

Read `cluster_samples.json` and write `labels.json`:

```json
{
  "layer_0": {"0": "Cloud & Hosting Providers", "3": "University Networks"},
  "layer_1": {"0": "CDN / Edge Networks", "1": "Regional ISPs — Southeast Asia"}
}
```

Rules of thumb (full guidance in `references/labeling.md` — read it the first time you do this):

- `layer_0` is the coarsest (visible fully zoomed out): short, thematic, 2–4 words.
- Deeper layers get more specific; a child label must not just repeat its parent.
- Label from the **sample texts**, using keywords only as a hint — keywords are often
  misleading tokens, samples are ground truth.
- Clusters you can't make coherent sense of: label honestly ("Mixed: X and Y") rather than
  inventing false precision. Leave nothing unlabeled.
- For very large maps (>150 clusters in the fine layer), label the coarse layer(s) yourself
  and use `--auto-labels-fine` to keyword-label only the finest layer.

## Phase 2 — Render

```bash
python scripts/datamap_pipeline.py render \
  --workdir ./dm_work --labels labels.json --out my_datamap.html \
  --title "My Dataset" --subtitle "n=48,201 · built 2026-07-18" \
  [--darkmode] [--hover-cols title,author,year] [--color-col category] \
  [--url-col link] [--histogram-col date] \
  [--mode stock|custom]        # custom = bundled deck.gl template, see references/custom-template.md
  [--sidecar]                  # write point data as separate .json files instead of inline
  [--hover-max-chars 300]
```

Produces:

- `my_datamap.html` — the interactive map (search, zoom-dependent label layers, hover,
  optional click-through and histogram filter).
- `my_datamap_preview.png` — static preview using the coarse labels (for READMEs/sharing).
- Updated `manifest.json` with render params and output file sizes.

The renderer quantizes coordinates and trims hover payloads automatically. If the HTML
exceeds ~40 MB the script warns and recommends `--sidecar`; see
`references/size-and-publishing.md` for hosting sidecar builds (GitHub Pages workflow included,
since inline-everything repos get huge fast).

## Verify before delivering

Always do these checks — a datamap that renders blank is worse than no datamap:

1. `python scripts/datamap_pipeline.py validate --workdir ./dm_work` — structural checks:
   outputs exist, HTML contains point data and label text, coords are finite, every layer
   fully labeled.
2. Open/read the preview PNG yourself. Do clusters look separated? Are coarse labels legible
   and sensible? A single undifferentiated blob usually means UMAP `--umap-neighbors` too high
   for a small dataset, or embeddings that carry no signal (see
   `references/troubleshooting.md`).
3. Report the HTML file size to the user along with the deliverables.

## Quick self-test

`python scripts/datamap_pipeline.py selftest --workdir /tmp/dm_selftest` runs the entire
pipeline (build → auto-labels → render → validate) on a bundled synthetic dataset in under a
couple of minutes. Run this after any modification to the pipeline script, and when first
using the skill in a new environment to confirm dependencies work.

## Reference files — when to read what

- `references/parameters.md` — UMAP/HDBSCAN/datamapplot knob cheatsheet. Read when defaults
  produce a bad layout (blob, shattered clusters, too much noise) or the user wants tuning.
- `references/labeling.md` — full hierarchical labeling guide with worked examples. Read on
  first use of the skill.
- `references/interactivity.md` — hover templates, search, on-click URLs, histogram/time
  slider, per-category coloring, custom fonts/CSS. Read when the user wants anything beyond
  default interactivity.
- `references/size-and-publishing.md` — quantization, sidecar data, GitHub Pages publishing,
  dated-repo versioning conventions. Read when output >40 MB or the user wants to publish.
- `references/custom-template.md` — the bundled deck.gl template (`assets/custom_template.html`):
  branding slots, styling, when to prefer it over stock datamapplot output.
- `references/troubleshooting.md` — failed installs (numba/llvmlite), sentence-transformers
  unavailable, memory limits, degenerate layouts, empty clusters, datamapplot API drift.

## Working conventions

- Keep one `--workdir` per dataset per project; date-stamp deliverables the way the user
  versions drafts (e.g. `internet_asn_datamap_2026-07-18.html`).
- Deliver: interactive HTML + preview PNG + (if the user will iterate) the workdir with
  manifest and labels.json so future sessions can re-render without recomputing.
- Embeddings note: the TF-IDF+SVD fallback is solid for topical text. If the user cares about
  fine semantic nuance and sentence-transformers isn't installable, suggest they generate
  embeddings elsewhere and pass `--embeddings` — the pipeline is designed to accept them.
- Restricted environments: if PyPI is blocked and sklearn/umap/hdbscan can't be installed,
  the pipeline auto-switches to a numpy-only **lite engine** (PCA+refinement layout, k-means
  hierarchy) and `--mode custom` rendering (zero external deps). Maps are noticeably less
  organic than UMAP's — tell the user, and offer to rebuild with the full engine when deps
  are available (same workdir; caches key on engine, so nothing is lost).
