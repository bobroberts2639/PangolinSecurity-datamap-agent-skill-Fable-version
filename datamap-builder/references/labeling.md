# Hierarchical Cluster Labeling Guide

Labeling is the highest-leverage step in the whole pipeline. The layout is computed by
machines; the labels are the only place human (or Claude) understanding enters the map, and
they're what a viewer actually reads. Budget real attention here.

## Why hierarchical labels matter

A good datamap reads like a map at every zoom level: zoomed out you see continents
("Networking & Infrastructure"), mid-zoom you see countries ("CDN / Edge Networks",
"Regional ISPs"), zoomed in you see cities ("Southeast Asian mobile carriers"). One flat
layer of labels forces a single zoom level to carry everything, which is why flat maps feel
like scatter plots with captions. Layer 0 (coarsest) renders when zoomed out; deeper layers
appear as the viewer zooms in.

## Workflow

1. Read `<workdir>/cluster_samples.json`. Structure:
   - `layers[]`, coarse → fine; each has `n_clusters`, `noise_fraction`, and `clusters[]`
   - each cluster: `cluster_id`, `n_points`, `keywords` (c-TF-IDF hints), `sample_texts`
     (the ~8 points nearest the cluster centroid — ground truth)
2. For each layer, walk every cluster and write a label. Work coarse-first: coarse labels
   establish the vocabulary; fine labels then differentiate *within* that vocabulary.
3. Write `labels.json` next to the workdir:

```json
{
  "layer_0": {"0": "Networking & Infrastructure", "1": "Food & Cooking"},
  "layer_1": {"0": "BGP & Routing Incidents", "1": "Home Baking", "2": "Restaurant Recipes"},
  "layer_2": {"0": "Route Leaks", "1": "Sourdough", "2": "..."}
}
```

Keys are cluster IDs *within that layer* (layers are independent clusterings; IDs don't
correspond across layers).

## Quality bar for labels

- **Read the samples, trust the samples.** Keywords are token statistics; they surface
  distinctive vocabulary but routinely mislead (usernames, boilerplate, format artifacts).
  If keywords say "ltd, gmbh, inc" the cluster is probably "Corporate registrations", not
  "Ltd Gmbh Inc".
- **Length discipline:** layer 0 → 2–4 words, thematic. Deeper layers → up to ~6 words,
  specific. Labels render on the map; long labels collide and get dropped.
- **Siblings must contrast.** If two fine clusters would get the same label, either find the
  actual distinction in their samples or give them one honest shared label plus a
  differentiator ("Sourdough — techniques" / "Sourdough — troubleshooting").
- **Child ≠ parent.** A fine label that repeats its coarse parent adds nothing at zoom-in.
  Push one level more specific.
- **Be honest about mixed clusters.** HDBSCAN sometimes merges neighbors. "Mixed: cloud
  billing & devops tooling" beats a confidently wrong label. Never leave clusters out of
  labels.json (render will refuse unless auto-label flags are set).
- **Match the corpus register.** Technical corpus → technical labels ("AS-path prepending");
  general corpus → plain labels ("Internet routing"). Labels in title case read best.

## Scaling strategies

- **≤ ~60 clusters per layer:** label everything yourself from samples. This is the default
  and the quality ceiling.
- **60–150 fine clusters:** still feasible; batch by coarse parent — read all fine clusters
  under one coarse cluster together, which makes contrasts obvious and halves the effort.
- **> 150 fine clusters:** label coarse + mid layers yourself; pass `--auto-labels-fine` so
  keyword labels fill the finest layer. Then spot-check ~10 auto labels against samples and
  hand-fix any that are nonsense (put fixes in labels.json — explicit entries win over auto).

## Noise points

Points HDBSCAN calls noise (-1) render as "Unlabelled" in muted color. That's correct
behavior, not a bug — do not invent a cluster for them. If `noise_fraction` for a layer is
above ~0.35, the clustering is too strict for this layout; see `parameters.md` (lower
min_samples, or rebuild with fewer layers).

## Worked example

Cluster with keywords `["prefix", "announcement", "bgp", "leak", "upstream"]` and samples
about specific routing incidents:

- Bad: "Bgp Prefix Announcement" (keyword regurgitation, wrong register)
- Okay: "BGP Announcements"
- Good (fine layer): "BGP Route Leaks & Hijacks" — specific, contrasts with a sibling
  "Peering & IXP Operations", and a viewer instantly knows what's in the blob.
