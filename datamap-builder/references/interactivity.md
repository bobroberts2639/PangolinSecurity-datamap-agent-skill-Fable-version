# Interactivity & Metadata

Metadata is what turns a pretty scatter into a working tool. During the Step-0 interview,
push (gently) for at least hover fields and one of color/click/histogram — most users don't
know these are cheap to add.

## Hover tooltips — `--hover-cols`

Comma-separated column list. Rendered as `col: value | col: value`, truncated at
`--hover-max-chars` (default 300 — keep it tight; hover payload is usually the single
biggest contributor to file size). If omitted, the text column itself is the tooltip.

Choosing hover fields: identity first (name/title), then 1–2 discriminating attributes
(category, date, score). Avoid dumping long body text into hover — the map already encodes
content by position.

## Click-through — `--url-col`

A column of URLs; clicking a point opens it. This single flag turns the map into a browsing
interface (e.g. every point in an AS map opens that ASN's page). In stock mode it uses
datamapplot's `on_click`; in custom mode the bundled template handles it natively.
Rows with empty/`nan` URLs are simply not clickable.

## Color by category — `--color-col`

Categorical column → tab20 palette. Most effective when categories are 2–20 and
*cross-cut* the cluster structure (e.g. clusters = topics, color = year or source). If
color would just re-encode the clusters, skip it — labels already carry that.

## Histogram / time filter — `--histogram-col` (stock mode only)

A date or numeric column; datamapplot renders a brushable histogram that filters points.
Excellent for "how did this corpus shift over time" questions. If the column is a date
string, convert to datetime in the dataframe before build (pandas `to_datetime`), or
datamapplot may treat it as strings.

## Search

Enabled by default in both modes; searches hover text (custom mode also searches fine
labels). No flag needed. Tell the user it exists — it's the most-missed feature.

## Beyond the flags (stock mode)

datamapplot accepts more than the script exposes: `font_family` (Google Fonts name),
`custom_css`, `custom_html` (logo/branding block), `cluster_boundary_polygons=True`,
`initial_zoom_fraction`, `point_size`. For a one-off request, edit `render_stock()` and add
the kwarg — the version-drift wrapper will drop it safely if the installed datamapplot is
too old. For branding-heavy requests, consider `--mode custom` instead
(see custom-template.md).

## Custom-mode notes

The bundled template supports: pan/zoom, zoom-dependent label layers with collision
dropping, hover tooltips, click-through URLs, live search dimming, dark/light mode, title
block. It does NOT have the histogram filter or lasso selection — if those matter, use
stock mode.
