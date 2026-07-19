# Troubleshooting

## Install problems

- **numba/llvmlite build failures** (umap-learn's heaviest deps): almost always a Python
  version mismatch — numba lags new Python releases. Check `pip download numba` output; if
  no wheel exists for the Python in use, create a venv on an older Python (3.10/3.11 are
  safest) rather than compiling.
- **`pip install` blocked / externally-managed environment:** add `--break-system-packages`.
- **datamapplot import error about fonts or requests:** datamapplot fetches Google Fonts at
  render time; in a no-network environment pass no `font_family` (default) and it falls
  back safely. If it still errors, use `--mode custom` (zero network).
- **sentence-transformers won't install or model download fails:** don't fight it — the
  TF-IDF fallback (`--embedder tfidf`) produces good topical maps, or ask the user for
  precomputed embeddings (`--embeddings`). This is the expected path in sandboxes.

## Bad-looking maps

- **Single undifferentiated blob:** (a) embeddings carry no signal — very short texts + the
  TF-IDF fallback is the common cause; try sentence-transformers or real embeddings;
  (b) `--umap-neighbors` too high for a small dataset — try 8–10.
- **Confetti / no macro structure:** `--umap-neighbors` too low; try 30–50.
- **Everything is "Unlabelled" / huge noise fraction:** layout too diffuse for HDBSCAN.
  Tighten with `--umap-min-dist 0.05`, or reduce `--layers`. Check
  `cluster_samples.json` → `noise_fraction` per layer to see which layer is the problem.
- **Labels pile up in the center / overlap badly:** too many clusters labeled at the coarse
  layer. That layer's clustering was too fine — rebuild with fewer layers, or (stock mode)
  it's usually fine once zooming; check in the browser before tuning.
- **Preview PNG looks different from the interactive map:** expected — the PNG uses only the
  coarse layer and matplotlib's own label placement. It's a preview, not a screenshot.

## Runtime problems

- **UMAP very slow / appears hung:** first call JIT-compiles numba kernels (1–2 min silent).
  For n>100k, expect several minutes more. Run under `nohup python ... > build.log 2>&1 &`
  and poll the log; never sit on a 45s shell timeout waiting for it.
- **Memory blowups on big corpora:** the TF-IDF matrix is the spike. Reduce
  `max_features` in `embed_texts()`, or `--sample` down.
- **`render` says clusters are missing labels:** labels.json keys must be *strings* of the
  cluster IDs shown in cluster_samples.json for that layer, under keys `layer_0`,
  `layer_1`, .... IDs are per-layer; don't reuse layer_0 IDs in layer_1.
- **Windows/host vs sandbox paths:** run the pipeline where the deps are installed (the
  Linux sandbox), with sandbox-visible paths. The workdir travels fine between runs.

## datamapplot API drift

The interactive API gains/renames kwargs across versions. The script's
`_call_dropping_unknown_kwargs` wrapper drops unsupported kwargs and logs
`note: installed datamapplot doesn't support 'X'`. If a *feature the user asked for* got
dropped (e.g. histogram on an old version), upgrade: `pip install -U datamapplot
--break-system-packages`, or fall back to delivering without that feature and say so.

If `create_interactive_plot` fails outright with a TypeError not about kwargs (positional
signature change), check `python -c "import datamapplot, inspect;
print(inspect.signature(datamapplot.create_interactive_plot))"` and adapt the call in
`render_stock()` — label layer vectors are passed positionally after coords, coarse first.

## Sanity check everything at once

`python scripts/datamap_pipeline.py selftest --workdir /tmp/dm_selftest` — if that passes,
the environment and pipeline are fine and the problem is data- or parameter-specific.
