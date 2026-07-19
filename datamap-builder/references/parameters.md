# Parameter Cheatsheet

Defaults are sane for most corpora. Read this when the layout or clustering looks wrong,
or the user asks for tuning. Every change here re-runs only the affected cache stage —
tweaking clustering never re-runs UMAP; tweaking UMAP never re-embeds.

## UMAP (layout)

| Flag | Default | Effect | When to change |
|---|---|---|---|
| `--umap-neighbors` | 15 | Local vs global structure | One giant blob → try 8–10 (more local detail). Shattered confetti with no macro shape → try 30–50 (more global structure). Small datasets (<2k rows) usually want 10. |
| `--umap-min-dist` | 0.1 | Point packing tightness | Overlapping smears → 0.05. Clusters too tight/pointy to see internal structure → 0.25–0.4. |
| `--seed` | 42 | Reproducibility | Keep fixed. Different seeds give different (equally valid) layouts; changing it invalidates layout+cluster caches by design. |

Rule of thumb: n_neighbors is the knob that changes the map's *shape*; min_dist changes its
*texture*. Change one at a time and re-render — layout rebuild is the slow part, so decide
from the preview PNG before iterating again.

## Clustering (HDBSCAN, per layer)

The pipeline derives `min_cluster_size` per layer from row count (see
`layer_min_cluster_sizes()` in the script):

- 3 layers: ~n/25 (coarse), ~n/80 (mid), ~n/250 (fine)
- 2 layers: ~n/30, ~n/150

Symptoms and fixes:

- **Too much noise (>35% unlabelled):** layout is diffuse. First try `--umap-min-dist 0.05`
  (tighter blobs cluster better). If still noisy, drop to `--layers 2` — the fine layer is
  usually the noisy one.
- **One mega-cluster swallowing everything:** the corpus may genuinely have one dominant
  topic. Check whether embeddings differentiate (TF-IDF fallback on very short texts often
  doesn't — see troubleshooting.md). Otherwise reduce coarse min size by using more layers.
- **Hundreds of tiny fine clusters:** fine for the map (labels self-organize by zoom), but
  labeling burden explodes — use `--auto-labels-fine` (see labeling.md scaling section).
- Clustering runs on the 2D layout, not the high-dim embeddings, deliberately: labels then
  always sit on visually coherent blobs. If the user asks to cluster in embedding space,
  explain the tradeoff (semantically purer clusters that can look scattered on the map).

## Embeddings

| `--embedder` | What | Notes |
|---|---|---|
| `auto` (default) | sentence-transformers if importable, else TF-IDF+SVD | ST downloads ~90MB model on first use; needs network. |
| `st` | force sentence-transformers | Fails loudly if unavailable. |
| `tfidf` | force TF-IDF + TruncatedSVD(256) | Deterministic, no downloads, fine for topical separation; weaker on short texts and fine nuance. |

`--embeddings file.npy` beats all of the above — if the user can produce embeddings from a
better model (OpenAI, Cohere, a domain model), the map quality follows the embeddings.
Must be row-aligned with the raw data file (before `--sample`; sampling is applied to both).

## Scale guidance

| Rows | Approach |
|---|---|
| < 2k | Defaults, `--umap-neighbors 10`, 2 layers |
| 2k–50k | Defaults |
| 50k–200k | TF-IDF embed is fine; UMAP takes minutes — run under nohup; 3 layers |
| > 200k | Discuss `--sample 100000` with the user first. A 100k sample almost always shows the same structure, builds 5–10x faster, and renders far lighter. Record in the deliverable subtitle that it's a sample. |

## datamapplot render knobs (stock mode)

The script passes these; add more via editing the render call if the user asks:
`darkmode`, `title`, `sub_title`, `enable_search`, `noise_label`, `inline_data`/
`offline_data_prefix` (sidecar), `on_click` (URL template), `extra_point_data`,
`marker_color_array`, `histogram_data`. The `_call_dropping_unknown_kwargs` wrapper drops
kwargs an older installed datamapplot doesn't support rather than failing — check the log
lines for `dropping it` notes to know what got skipped.
