# File Size & Publishing

Interactive datamaps balloon fast: every point carries coordinates + hover text + metadata,
and inline builds embed all of it in one HTML file. A 500k-point map with generous hover
text can pass 200 MB and crash browser tabs. The pipeline already quantizes coordinates
(3 decimals) and truncates hover payloads; this file covers the rest.

## Size levers, in order of impact

1. **Hover payload** — the usual culprit. `--hover-max-chars 150` and fewer `--hover-cols`
   can halve a file. Position already encodes content; hover only needs identity.
2. **Sampling** — `--sample 100000` at build time. Structure survives; size drops linearly.
3. **Sidecar mode** — `--sidecar`: point data goes to separate files next to the HTML
   (stock mode uses datamapplot's offline-data mechanism). The HTML stays small; the data
   files load lazily. Required tradeoff: the map is no longer a single portable file — it
   must be served over HTTP (file:// blocks the fetch in most browsers) and the sidecar
   files must travel with it.
4. **Drop unused metadata** — every `--url-col` / `--color-col` / `--histogram-col` adds
   per-point bytes. Only wire up what the user will use.

The render step logs final size and warns above 40 MB. Rough guide: <15 MB is comfortable
everywhere; 15–40 MB is fine on desktop; >40 MB needs sidecar or sampling.

## Publishing to GitHub Pages (the standard workflow)

Single-file inline builds under ~50 MB can just be committed; GitHub hard-caps files at
100 MB and warns at 50. For anything bigger, use `--sidecar`. Recipe:

```bash
cd my-datamap-repo
cp map.html map_preview.png .            # plus *_point_data*.json / sidecar files if any
git add -A && git commit -m "datamap $(date +%F)"
git push
# then: repo Settings -> Pages -> deploy from branch (main, / root)
# map serves at https://<user>.github.io/<repo>/map.html
```

Notes:
- Pages serves over HTTP, so sidecar builds work there even though they fail from file://.
  For local preview of a sidecar build: `python -m http.server` in the directory.
- Include the preview PNG in the README (`![preview](map_preview.png)`) so the repo page
  shows the map at a glance.
- Soft limits: Pages sites ~1 GB. Fine for maps; don't commit the embeddings cache.

## Versioning convention (dated drafts)

Following the pattern of dating map drafts (e.g. `...-datamap-July-18`):

- Name deliverables with ISO dates: `internet_asn_datamap_2026-07-18.html`.
- Commit `manifest.json` and `labels.json` alongside the HTML — together they make any
  draft reproducible and make label diffs between drafts reviewable.
- Do NOT commit `cache/` (can be hundreds of MB, fully regenerable) or
  `data_frame.parquet` if the source data is private. A sensible `.gitignore`:

```
cache/
data_frame.parquet
data_frame.pkl
__pycache__/
```

- When the user iterates ("same map but new week's data"), keep the same workdir: the
  manifest hash detects the new data automatically and only recomputes what changed, and
  labels.json carries over — you only need to label clusters that are new.
