# Custom Template Mode (`--mode custom`)

Stock datamapplot output is excellent and should be the default. Custom mode exists for
when the user wants their *own* viewer — branding, custom styling, guaranteed-offline
single file, or a base to hack on (the pattern of maintaining a hand-rolled
`*_template.html` like an asmap template).

## What the bundled template is

`assets/custom_template.html` — a single-file, zero-dependency canvas renderer. No CDN, no
network calls, works from file:// on any machine. Features: pan/zoom, zoom-dependent label
layers with collision-based dropping, hover tooltips (spatial-grid lookup, fast at 100k+
points), click-through URLs, live search with dimming, dark/light mode, title/subtitle
block, reset-view button.

The render step injects a single JSON payload at the `/*__DATAMAP_DATA__*/null` marker:

```
{
  title, subtitle, darkmode,
  points: [[x,y], ...],
  hover:  ["tooltip text", ...],
  fine_labels: ["finest-layer label per point", ...],   // searched along with hover
  label_layers: [ {"Label": {x, y, n}}, ... ],          // coarse -> fine, medoid positions
  colors: ["#hex", ...] | null,
  urls:   ["https://...", ...] | null
}
```

## When to prefer custom over stock

- Branding/styling control: edit the CSS variables at the top of the template (`--bg`,
  `--fg`, `--accent`, fonts) or add a logo block to `#header`. Stock mode's custom_css can
  do some of this but fights the built-in theme.
- Guaranteed offline/air-gapped viewing: stock datamapplot HTML pulls fonts/JS from CDNs;
  the custom template has zero external references.
- The user wants to own and extend the viewer (add a legend, keyboard shortcuts, custom
  filter logic) — plain canvas + ~200 lines of readable JS is much easier to hack than
  datamapplot's generated deck.gl bundle.

## When stock is the right answer

- Histogram/time filtering, lasso selection, cluster boundary polygons — the template
  doesn't have them.
- Very large maps: the template redraws all visible points per frame on a 2D canvas. Smooth
  to ~150k points on a normal laptop; beyond that stock mode's WebGL rendering wins.
- The user doesn't care about the viewer internals — stock looks more polished out of the box.

## Extending the template for a user

Typical asks and where to make the change:

- **Legend for `--color-col`:** the palette is built in `_categorical_palette()` in the
  pipeline; pass it into the payload (add a `"legend"` key in `render_custom()`) and render
  a fixed-position div from it in the template.
- **Different label zoom thresholds:** the `z<2.2 ? 0 : z<5 ? 1 : 2` line in `draw()`.
- **Point size / alpha:** `pointRadius()` and `baseAlpha`.
- **Fonts:** the `font-family` in the CSS and the `ctx.font` line in `draw()`.

Keep customizations in a copy of the template inside the user's project (not in the skill),
and note in the manifest which template file was used.
