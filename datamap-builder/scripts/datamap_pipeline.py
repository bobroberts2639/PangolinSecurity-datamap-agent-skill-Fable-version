#!/usr/bin/env python3
"""
datamap_pipeline.py — two-phase datamap builder (DataMapPlot-style).

Phases:
  build    : data -> embeddings -> UMAP 2D layout -> hierarchical HDBSCAN clusters
             -> cluster_samples.json (for Claude to label) + manifest.json + caches
  render   : labels.json + cached layout -> interactive HTML + static preview PNG
  validate : structural checks on a finished workdir
  selftest : full build->render->validate on a bundled synthetic dataset

Dependencies:
  pip install --break-system-packages datamapplot umap-learn hdbscan scikit-learn pandas
  (pyarrow only needed for parquet input; sentence-transformers optional)

Design notes:
- Content-addressed caching: every expensive stage is keyed by a hash of its inputs
  (data hash + relevant params), so re-runs skip work and parameter changes invalidate
  exactly the right stages.
- Reproducibility: fixed seeds everywhere; manifest.json records data hash, all params,
  library versions, and timings.
- Claude labels clusters between build and render. Keyword auto-labels exist as a
  fallback (--auto-labels / --auto-labels-fine) but human/Claude labels are better.
"""

import argparse
import datetime
import hashlib
import json
import os
import sys
import time

import numpy as np

# ----------------------------------------------------------------------------- utils

def log(msg):
    print(f"[datamap {datetime.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path, extra=b""):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    h.update(extra)
    return h.hexdigest()


def param_hash(*parts):
    return hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:16]


def load_manifest(workdir):
    p = os.path.join(workdir, "manifest.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return {}


def save_manifest(workdir, manifest):
    p = os.path.join(workdir, "manifest.json")
    with open(p, "w") as f:
        json.dump(manifest, f, indent=2, default=str)


def lib_versions():
    out = {"python": sys.version.split()[0]}
    for mod in ("numpy", "pandas", "sklearn", "umap", "hdbscan", "datamapplot"):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "unknown")
        except Exception:
            out[mod] = "not-installed"
    return out


# ----------------------------------------------------------------------------- data loading

def load_table(path):
    import pandas as pd
    ext = os.path.splitext(path)[1].lower()
    if ext in (".csv",):
        return pd.read_csv(path)
    if ext in (".tsv",):
        return pd.read_csv(path, sep="\t")
    if ext in (".jsonl", ".ndjson"):
        return pd.read_json(path, lines=True)
    if ext in (".json",):
        return pd.read_json(path)
    if ext in (".parquet", ".pq"):
        return pd.read_parquet(path)
    raise SystemExit(f"Unsupported data format: {ext} (use csv/tsv/json/jsonl/parquet)")


def load_embeddings_file(path, n_expected):
    if path.endswith(".npz"):
        z = np.load(path)
        key = list(z.keys())[0]
        emb = z[key]
    else:
        emb = np.load(path)
    emb = np.asarray(emb, dtype=np.float32)
    if emb.ndim != 2 or emb.shape[0] != n_expected:
        raise SystemExit(
            f"Embeddings shape {emb.shape} doesn't match {n_expected} data rows. "
            "Embeddings must be row-aligned with the (pre-sampling) data file."
        )
    return emb


# ----------------------------------------------------------------------------- engine detection

def detect_engine(requested="auto"):
    """'full' = sklearn+umap+hdbscan(+datamapplot). 'lite' = numpy-only fallback for
    restricted environments (no PyPI access). Lite trades layout quality (PCA-based
    instead of UMAP) for zero dependencies beyond numpy/pandas/matplotlib."""
    if requested in ("full", "lite"):
        return requested
    try:
        import sklearn, umap, hdbscan  # noqa: F401
        return "full"
    except Exception:
        log("full engine deps unavailable (sklearn/umap/hdbscan) — using LITE engine. "
            "Layout will be PCA-based; install deps for UMAP-quality maps.")
        return "lite"


# ----------------------------------------------------------------------------- lite engine (numpy-only)

_TOKEN_STOP = set("""a an and are as at be but by for from has have if in into is it its of on
or that the their this to was were will with you your not can our i we they he she them us
""".split())


def _tokenize(text):
    out, cur = [], []
    for ch in str(text).lower():
        if ch.isalnum():
            cur.append(ch)
        else:
            if len(cur) > 2:
                out.append("".join(cur))
            cur = []
    if len(cur) > 2:
        out.append("".join(cur))
    return [t for t in out if t not in _TOKEN_STOP and not t.isdigit()]


def lite_vectorize(texts, max_vocab=20000):
    """Log-TF / IDF doc-term matrix with an explicit vocabulary (numpy + dicts only)."""
    from collections import Counter
    df_counter = Counter()
    tokenized = []
    for t in texts:
        toks = _tokenize(t)
        tokenized.append(toks)
        df_counter.update(set(toks))
    vocab = [w for w, _ in df_counter.most_common(max_vocab)]
    vidx = {w: i for i, w in enumerate(vocab)}
    n, v = len(texts), len(vocab)
    X = np.zeros((n, v), dtype=np.float32)
    for i, toks in enumerate(tokenized):
        for w in toks:
            j = vidx.get(w)
            if j is not None:
                X[i, j] += 1.0
    X = np.log1p(X)
    dfv = np.maximum((X > 0).sum(axis=0), 1)
    idf = np.log(1 + n / dfv).astype(np.float32)
    X *= idf
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X /= np.maximum(norms, 1e-9)
    return X, vocab


def lite_embed(texts, seed=42, dims=128):
    X, _ = lite_vectorize(texts)
    dims = min(dims, min(X.shape) - 1)
    # economical randomized SVD via numpy
    rng = np.random.default_rng(seed)
    P = rng.standard_normal((X.shape[1], dims + 10)).astype(np.float32)
    Y = X @ P
    for _ in range(2):  # power iterations sharpen the subspace
        Y = X @ (X.T @ Y)
    Q, _ = np.linalg.qr(Y)
    B = Q.T @ X
    _, _, Vt = np.linalg.svd(B, full_matrices=False)
    emb = X @ Vt[:dims].T
    emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)
    return emb.astype(np.float32), f"lite-tfidf-rsvd-{dims}"


def lite_layout(embeddings, seed=42, iterations=120):
    """PCA to 2D, then a short attraction/repulsion refinement so clusters separate
    visibly. Not UMAP quality, but honest and dependency-free."""
    emb = embeddings - embeddings.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(emb[: min(len(emb), 3000)], full_matrices=False)
    coords = emb @ Vt[:2].T
    coords = coords / (coords.std(axis=0, keepdims=True) + 1e-9) * 5.0
    rng = np.random.default_rng(seed)
    coords = coords + rng.standard_normal(coords.shape).astype(coords.dtype) * 0.05
    n = len(coords)
    k = min(10, n - 1)
    # kNN in embedding space (brute force, chunked)
    nbrs = np.zeros((n, k), dtype=np.int32)
    chunk = max(1, 20_000_000 // max(n, 1))
    for s in range(0, n, chunk):
        sims = embeddings[s:s + chunk] @ embeddings.T
        for r in range(sims.shape[0]):
            sims[r, s + r] = -np.inf
        nbrs[s:s + chunk] = np.argsort(-sims, axis=1)[:, :k]
    lr = 0.12
    for it in range(iterations):
        # attraction toward kNN mean
        target = coords[nbrs].mean(axis=1)
        coords += lr * (target - coords)
        # repulsion from random points
        ridx = rng.integers(0, n, size=n)
        delta = coords - coords[ridx]
        dist2 = (delta ** 2).sum(axis=1, keepdims=True) + 1e-6
        coords += lr * 2.0 * delta / dist2
        lr *= 0.985
    coords = coords / (coords.std(axis=0, keepdims=True) + 1e-9) * 5.0
    return coords.astype(np.float32)


def _kmeans(coords, k, seed=42, iters=60):
    rng = np.random.default_rng(seed)
    # k-means++ init
    centers = [coords[rng.integers(len(coords))]]
    for _ in range(k - 1):
        d2 = np.min([( (coords - c) ** 2).sum(axis=1) for c in centers], axis=0)
        probs = d2 / max(d2.sum(), 1e-12)
        centers.append(coords[rng.choice(len(coords), p=probs)])
    C = np.array(centers)
    for _ in range(iters):
        d = ((coords[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
        assign = d.argmin(axis=1)
        newC = np.array([coords[assign == j].mean(axis=0) if np.any(assign == j) else C[j]
                         for j in range(k)])
        if np.allclose(newC, C, atol=1e-5):
            C = newC
            break
        C = newC
    return assign.astype(np.int32)


def lite_hierarchical_clusters(coords, n_layers=3, seed=42):
    n = len(coords)
    ks = {1: [max(4, n // 60)],
          2: [max(4, n // 80), max(8, n // 25)],
          3: [max(4, n // 100), max(8, n // 40), max(12, n // 15)]}[max(1, min(3, n_layers))]
    ks = [min(k, n // 5) if n >= 25 else 3 for k in ks]
    layers = []
    for k in ks:
        labels = _kmeans(coords, int(max(2, k)), seed)
        log(f"  lite layer: k-means k={int(max(2, k))}")
        layers.append(labels)
    return layers, ks


def lite_ctfidf_keywords(texts, labels, top_k=10):
    from collections import Counter
    ids = sorted(set(labels) - {-1})
    if not ids:
        return {}
    counters = {i: Counter() for i in ids}
    for t, l in zip(texts, labels):
        if l in counters:
            counters[l].update(_tokenize(t))
    df = Counter()
    for i in ids:
        df.update(counters[i].keys())
    out = {}
    for i in ids:
        total = max(sum(counters[i].values()), 1)
        scored = [(cnt / total * np.log(1 + len(ids) / df[w]), w)
                  for w, cnt in counters[i].items()]
        scored.sort(reverse=True)
        out[i] = [w for _, w in scored[:top_k]]
    return out


# ----------------------------------------------------------------------------- embedding

def embed_texts(texts, embedder="auto", seed=42, svd_dims=256):
    """Return (embeddings float32 [n, d], method_name)."""
    if embedder in ("auto", "st"):
        try:
            from sentence_transformers import SentenceTransformer
            log("embedding with sentence-transformers (all-MiniLM-L6-v2)...")
            model = SentenceTransformer("all-MiniLM-L6-v2")
            emb = model.encode(list(texts), show_progress_bar=False,
                               batch_size=64, convert_to_numpy=True)
            return emb.astype(np.float32), "sentence-transformers/all-MiniLM-L6-v2"
        except Exception as e:
            if embedder == "st":
                raise SystemExit(f"sentence-transformers requested but unavailable: {e}")
            log(f"sentence-transformers unavailable ({type(e).__name__}); "
                "falling back to TF-IDF + SVD")
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import normalize
    log("embedding with TF-IDF + TruncatedSVD fallback...")
    vec = TfidfVectorizer(max_features=50000, sublinear_tf=True,
                          stop_words="english", strip_accents="unicode")
    X = vec.fit_transform([str(t) for t in texts])
    dims = min(svd_dims, min(X.shape) - 1)
    if dims < 2:
        raise SystemExit("Too little text variety to embed — need more/longer texts.")
    svd = TruncatedSVD(n_components=dims, random_state=seed)
    emb = svd.fit_transform(X)
    emb = normalize(emb).astype(np.float32)
    return emb, f"tfidf-svd-{dims}"


# ----------------------------------------------------------------------------- layout & clustering

def umap_layout(embeddings, n_neighbors=15, min_dist=0.1, seed=42, metric="cosine"):
    import umap
    n = embeddings.shape[0]
    n_neighbors = int(min(n_neighbors, max(2, n - 1)))
    log(f"UMAP: n={n}, n_neighbors={n_neighbors}, min_dist={min_dist}, metric={metric}")
    reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist,
                        n_components=2, metric=metric, random_state=seed)
    return reducer.fit_transform(embeddings).astype(np.float32)


def layer_min_cluster_sizes(n_points, n_layers):
    """Coarse -> fine min_cluster_size schedule, scaled to dataset size."""
    schedule = []
    divisors = {1: [30], 2: [15, 80], 3: [12, 45, 160]}[max(1, min(3, n_layers))]
    # divisors are n/div targets, listed fine->coarse; we build coarse->fine below
    for div in sorted(divisors):          # small divisor = big clusters = coarse
        size = max(5, n_points // {12: 60, 15: 40, 30: 25, 45: 140, 80: 200, 160: 400}.get(div, 100))
        schedule.append(size)
    # Simpler, robust schedule: coarse gets big min sizes, fine gets small
    if n_layers >= 3:
        schedule = [max(20, n_points // 25), max(10, n_points // 80), max(5, n_points // 250)]
    elif n_layers == 2:
        schedule = [max(20, n_points // 30), max(6, n_points // 150)]
    else:
        schedule = [max(10, n_points // 50)]
    # enforce strictly decreasing (coarse > fine) and sane bounds
    out = []
    prev = None
    for s in schedule:
        s = int(min(s, max(5, n_points // 3)))
        if prev is not None and s >= prev:
            s = max(5, prev - 1)
        out.append(s)
        prev = s
    return out


def hierarchical_clusters(coords, n_layers=3, seed=42):
    """Cluster the 2D layout at several granularities.

    Returns list of int arrays (coarse -> fine), -1 = noise.
    Clustering on the 2D layout (not the high-dim embeddings) keeps labels visually
    coherent with what the viewer sees — a label always sits on a blob that looks
    like a blob.
    """
    import hdbscan
    n = coords.shape[0]
    sizes = layer_min_cluster_sizes(n, n_layers)
    layers = []
    for mcs in sizes:
        cl = hdbscan.HDBSCAN(min_cluster_size=mcs,
                             min_samples=max(3, mcs // 5),
                             cluster_selection_method="eom")
        labels = cl.fit_predict(coords)
        k = len(set(labels)) - (1 if -1 in labels else 0)
        noise = float(np.mean(labels == -1))
        log(f"  layer (min_cluster_size={mcs}): {k} clusters, {noise:.0%} noise")
        layers.append(labels.astype(np.int32))
    return layers, sizes


# ----------------------------------------------------------------------------- cluster summarization

def ctfidf_keywords(texts, labels, top_k=10):
    """Class-based TF-IDF keywords per cluster. Cheap, decent hints for labeling."""
    from sklearn.feature_extraction.text import CountVectorizer
    ids = sorted(set(labels) - {-1})
    if not ids:
        return {}
    docs = {i: [] for i in ids}
    for t, l in zip(texts, labels):
        if l != -1:
            docs[l].append(str(t))
    joined = [" ".join(docs[i])[:2_000_000] for i in ids]
    try:
        vec = CountVectorizer(stop_words="english", max_features=30000,
                              ngram_range=(1, 2), strip_accents="unicode")
        X = vec.fit_transform(joined)
    except ValueError:
        return {i: [] for i in ids}
    X = X.astype(np.float64)
    tf = X / np.maximum(X.sum(axis=1), 1)
    df = np.asarray((X > 0).sum(axis=0)).ravel()
    idf = np.log(1 + len(ids) / np.maximum(df, 1))
    scores = np.asarray(tf) * idf
    vocab = np.array(vec.get_feature_names_out())
    out = {}
    for row, cid in enumerate(ids):
        top = np.argsort(scores[row])[::-1][:top_k]
        out[cid] = [vocab[j] for j in top if scores[row][j] > 0]
    return out


def representative_samples(texts, coords, labels, per_cluster=8, max_chars=400):
    """Points nearest the cluster centroid — ground truth for labeling."""
    out = {}
    for cid in sorted(set(labels) - {-1}):
        idx = np.where(labels == cid)[0]
        center = coords[idx].mean(axis=0)
        d = np.linalg.norm(coords[idx] - center, axis=1)
        nearest = idx[np.argsort(d)[:per_cluster]]
        out[cid] = [str(texts[i])[:max_chars] for i in nearest]
    return out


# ----------------------------------------------------------------------------- build

def keywords_for(texts, labels, engine, top_k=10):
    if engine == "lite":
        return lite_ctfidf_keywords(texts, labels, top_k)
    return ctfidf_keywords(texts, labels, top_k)


def cmd_build(args):
    import pandas as pd
    t0 = time.time()
    engine = detect_engine(getattr(args, "engine", "auto"))
    os.makedirs(args.workdir, exist_ok=True)
    cache = os.path.join(args.workdir, "cache")
    os.makedirs(cache, exist_ok=True)

    df = load_table(args.data)
    if args.text_col not in df.columns:
        raise SystemExit(f"--text-col '{args.text_col}' not in columns: {list(df.columns)}")
    df = df.reset_index(drop=True)
    df["_row_id"] = df.index
    n_original = len(df)

    data_hash = sha256_file(args.data, extra=args.text_col.encode())

    emb_from_file = None
    if args.embeddings:
        emb_from_file = load_embeddings_file(args.embeddings, n_original)
        data_hash = param_hash(data_hash, sha256_file(args.embeddings))

    rng = np.random.default_rng(args.seed)
    if args.sample and args.sample < n_original:
        keep = np.sort(rng.choice(n_original, size=args.sample, replace=False))
        df = df.iloc[keep].reset_index(drop=True)
        if emb_from_file is not None:
            emb_from_file = emb_from_file[keep]
        log(f"sampled {len(df)} of {n_original} rows (seed={args.seed})")
    df = df[df[args.text_col].notna()].reset_index(drop=True)
    texts = df[args.text_col].astype(str).tolist()
    n = len(df)
    if n < 30:
        raise SystemExit(f"Only {n} usable rows — too few for a meaningful datamap.")

    # --- embeddings (cached) ---
    emb_key = param_hash(data_hash, args.sample, args.seed, args.embedder, engine, "emb-v1")
    emb_path = os.path.join(cache, f"embeddings_{emb_key}.npz")
    if emb_from_file is not None:
        embeddings, emb_method = emb_from_file.astype(np.float32), "precomputed"
        np.savez_compressed(emb_path, embeddings=embeddings)
    elif os.path.exists(emb_path):
        embeddings = np.load(emb_path)["embeddings"]
        emb_method = "cache"
        log(f"embeddings: cache hit ({emb_path})")
    elif engine == "lite":
        embeddings, emb_method = lite_embed(texts, args.seed)
        np.savez_compressed(emb_path, embeddings=embeddings)
    else:
        embeddings, emb_method = embed_texts(texts, args.embedder, args.seed)
        np.savez_compressed(emb_path, embeddings=embeddings)

    # --- layout (cached) ---
    lay_key = param_hash(emb_key, args.umap_neighbors, args.umap_min_dist, args.seed,
                         engine, "layout-v1")
    lay_path = os.path.join(cache, f"layout_{lay_key}.npz")
    if os.path.exists(lay_path):
        coords = np.load(lay_path)["coords"]
        log(f"layout: cache hit ({lay_path})")
    elif engine == "lite":
        log("lite layout: PCA + neighbor refinement...")
        coords = lite_layout(embeddings, args.seed)
        np.savez_compressed(lay_path, coords=coords)
    else:
        coords = umap_layout(embeddings, args.umap_neighbors, args.umap_min_dist, args.seed)
        np.savez_compressed(lay_path, coords=coords)

    # --- hierarchical clustering (cached) ---
    cl_key = param_hash(lay_key, args.layers, engine, "cluster-v1")
    cl_path = os.path.join(cache, f"clusters_{cl_key}.npz")
    if os.path.exists(cl_path):
        z = np.load(cl_path)
        layer_labels = [z[f"layer_{i}"] for i in range(args.layers)]
        log(f"clusters: cache hit ({cl_path})")
    elif engine == "lite":
        layer_labels, sizes = lite_hierarchical_clusters(coords, args.layers, args.seed)
        np.savez_compressed(cl_path, sizes=np.array(sizes),
                            **{f"layer_{i}": l for i, l in enumerate(layer_labels)})
    else:
        layer_labels, sizes = hierarchical_clusters(coords, args.layers, args.seed)
        np.savez_compressed(cl_path, sizes=np.array(sizes),
                            **{f"layer_{i}": l for i, l in enumerate(layer_labels)})

    # --- cluster samples for labeling ---
    log("summarizing clusters for labeling...")
    samples_doc = {"n_points": n, "engine": engine, "layers": []}
    for li, labels in enumerate(layer_labels):
        kw = keywords_for(texts, labels, engine)
        reps = representative_samples(texts, coords, labels)
        clusters = []
        for cid in sorted(set(labels) - {-1}):
            clusters.append({
                "cluster_id": int(cid),
                "n_points": int(np.sum(labels == cid)),
                "keywords": kw.get(cid, []),
                "sample_texts": reps.get(cid, []),
            })
        noise_frac = float(np.mean(labels == -1))
        samples_doc["layers"].append({
            "layer": li,
            "note": "layer 0 = coarsest (visible zoomed out); higher = finer",
            "n_clusters": len(clusters),
            "noise_fraction": round(noise_frac, 3),
            "clusters": clusters,
        })
    with open(os.path.join(args.workdir, "cluster_samples.json"), "w") as f:
        json.dump(samples_doc, f, indent=2)

    # --- persist frame + pointers ---
    df.to_parquet(os.path.join(args.workdir, "data_frame.parquet")) \
        if _has_parquet() else df.to_pickle(os.path.join(args.workdir, "data_frame.pkl"))

    manifest = load_manifest(args.workdir)
    manifest.update({
        "created": manifest.get("created", datetime.datetime.now().isoformat()),
        "updated": datetime.datetime.now().isoformat(),
        "data_file": os.path.abspath(args.data),
        "data_hash": data_hash,
        "n_rows_original": n_original,
        "n_rows_used": n,
        "text_col": args.text_col,
        "embedding_method": emb_method,
        "engine": engine,
        "build_params": {
            "seed": args.seed, "sample": args.sample, "layers": args.layers,
            "embedder": args.embedder,
            "umap_neighbors": args.umap_neighbors, "umap_min_dist": args.umap_min_dist,
        },
        "cache_keys": {"embeddings": emb_key, "layout": lay_key, "clusters": cl_key},
        "lib_versions": lib_versions(),
        "build_seconds": round(time.time() - t0, 1),
    })
    save_manifest(args.workdir, manifest)
    log(f"build done in {manifest['build_seconds']}s. "
        f"Now label clusters: read {args.workdir}/cluster_samples.json, "
        f"write labels.json, then run `render`.")


def _has_parquet():
    try:
        import pyarrow  # noqa: F401
        return True
    except Exception:
        return False


def _load_frame(workdir):
    import pandas as pd
    pq = os.path.join(workdir, "data_frame.parquet")
    if os.path.exists(pq):
        return pd.read_parquet(pq)
    return pd.read_pickle(os.path.join(workdir, "data_frame.pkl"))


def _load_build(workdir):
    manifest = load_manifest(workdir)
    if not manifest.get("cache_keys"):
        raise SystemExit(f"No completed build found in {workdir} — run `build` first.")
    cache = os.path.join(workdir, "cache")
    ck = manifest["cache_keys"]
    coords = np.load(os.path.join(cache, f"layout_{ck['layout']}.npz"))["coords"]
    z = np.load(os.path.join(cache, f"clusters_{ck['clusters']}.npz"))
    n_layers = manifest["build_params"]["layers"]
    layer_labels = [z[f"layer_{i}"] for i in range(n_layers)]
    return manifest, coords, layer_labels


# ----------------------------------------------------------------------------- labels

def auto_label_layer(texts, labels, engine="full"):
    kw = keywords_for(texts, labels, engine, top_k=4)
    return {str(cid): ", ".join(words[:3]).title() if words else f"Cluster {cid}"
            for cid, words in kw.items()}


def resolve_labels(args, manifest, texts, layer_labels):
    """Merge labels.json with auto-label fallbacks. Returns list of dicts cid->label."""
    provided = {}
    if args.labels and os.path.exists(args.labels):
        with open(args.labels) as f:
            provided = json.load(f)
    out = []
    for li, labels in enumerate(layer_labels):
        key = f"layer_{li}"
        layer_map = {str(k): str(v) for k, v in provided.get(key, {}).items()}
        missing = [cid for cid in sorted(set(labels) - {-1})
                   if str(cid) not in layer_map]
        is_finest = (li == len(layer_labels) - 1)
        if missing:
            if args.auto_labels or (args.auto_labels_fine and is_finest):
                auto = auto_label_layer(texts, labels, manifest.get("engine", "full"))
                for cid in missing:
                    layer_map[str(cid)] = auto.get(str(cid), f"Cluster {cid}")
                log(f"layer {li}: auto-labeled {len(missing)} clusters")
            else:
                raise SystemExit(
                    f"layer_{li} is missing labels for clusters {missing[:20]}"
                    f"{'...' if len(missing) > 20 else ''}. Label them in labels.json, "
                    "or pass --auto-labels / --auto-labels-fine.")
        out.append(layer_map)
    return out


def label_vectors(layer_labels, label_maps, noise_label="Unlabelled"):
    """Per-point string label arrays, coarse -> fine."""
    vectors = []
    for labels, lmap in zip(layer_labels, label_maps):
        vec = np.array([lmap.get(str(l), noise_label) if l != -1 else noise_label
                        for l in labels], dtype=object)
        vectors.append(vec)
    return vectors


# ----------------------------------------------------------------------------- render

def build_hover_text(df, hover_cols, text_col, max_chars):
    if hover_cols:
        cols = [c.strip() for c in hover_cols.split(",") if c.strip() in df.columns]
    else:
        cols = []
    if not cols:
        return df[text_col].astype(str).str.slice(0, max_chars).tolist()
    parts = []
    for _, row in df.iterrows():
        chunk = " | ".join(f"{c}: {row[c]}" for c in cols if str(row[c]) != "nan")
        parts.append(chunk[:max_chars])
    return parts


def cmd_render(args):
    t0 = time.time()
    manifest, coords, layer_labels = _load_build(args.workdir)
    df = _load_frame(args.workdir)
    texts = df[manifest["text_col"]].astype(str).tolist()

    label_maps = resolve_labels(args, manifest, texts, layer_labels)
    vectors = label_vectors(layer_labels, label_maps)

    # quantize coords for payload size (0.001 in UMAP units is sub-pixel)
    coords_q = np.round(coords.astype(np.float64), 3).astype(np.float32)
    hover = build_hover_text(df, args.hover_cols, manifest["text_col"], args.hover_max_chars)

    out_html = os.path.abspath(args.out)
    out_png = os.path.splitext(out_html)[0] + "_preview.png"

    if args.mode == "stock":
        try:
            import datamapplot  # noqa: F401
        except Exception:
            log("datamapplot not installed — falling back to --mode custom "
                "(bundled zero-dependency template)")
            args.mode = "custom"

    if args.mode == "custom":
        render_custom(args, manifest, coords_q, vectors, hover, df, out_html)
    else:
        render_stock(args, manifest, coords_q, vectors, hover, df, out_html)

    render_preview_png(args, coords_q, vectors[0], out_png)

    size_mb = os.path.getsize(out_html) / 1e6 if os.path.exists(out_html) else 0
    manifest.update({
        "updated": datetime.datetime.now().isoformat(),
        "render_params": {
            "mode": args.mode, "title": args.title, "darkmode": args.darkmode,
            "hover_cols": args.hover_cols, "color_col": args.color_col,
            "url_col": args.url_col, "histogram_col": args.histogram_col,
            "sidecar": args.sidecar, "labels_file": args.labels,
        },
        "outputs": {"html": out_html, "html_mb": round(size_mb, 1), "preview_png": out_png},
        "render_seconds": round(time.time() - t0, 1),
    })
    save_manifest(args.workdir, manifest)
    log(f"wrote {out_html} ({size_mb:.1f} MB) and {out_png}")
    if size_mb > 40 and not args.sidecar:
        log("WARNING: HTML > 40 MB. Consider --sidecar (separate data files) and see "
            "references/size-and-publishing.md for hosting guidance.")


def render_stock(args, manifest, coords, vectors, hover, df, out_html):
    import datamapplot
    kwargs = dict(
        hover_text=hover,
        noise_label="Unlabelled",
        title=args.title or "Datamap",
        sub_title=args.subtitle or f"n={len(hover):,} · {datetime.date.today().isoformat()}",
        darkmode=args.darkmode,
        enable_search=True,
        inline_data=not args.sidecar,
    )
    if args.sidecar:
        kwargs["offline_data_prefix"] = os.path.splitext(os.path.basename(out_html))[0]
    if args.url_col and args.url_col in df.columns:
        kwargs["on_click"] = "window.open(`{" + args.url_col + "}`)"
    extra_cols = []
    for c in (args.url_col, args.color_col, args.histogram_col):
        if c and c in df.columns:
            extra_cols.append(c)
    if extra_cols:
        kwargs["extra_point_data"] = df[extra_cols].reset_index(drop=True)
    if args.color_col and args.color_col in df.columns:
        # give datamapplot a color mapping over the categorical column
        cats = df[args.color_col].astype(str).fillna("unknown")
        palette = _categorical_palette(sorted(cats.unique()))
        kwargs["marker_color_array"] = cats.map(palette).tolist()
    if args.histogram_col and args.histogram_col in df.columns:
        kwargs["histogram_data"] = df[args.histogram_col]

    plot = _call_dropping_unknown_kwargs(
        datamapplot.create_interactive_plot, coords, *vectors, **kwargs)
    plot.save(out_html)


def _call_dropping_unknown_kwargs(fn, *args, **kwargs):
    """datamapplot's interactive API has evolved across versions; drop kwargs the
    installed version doesn't know rather than failing the whole render."""
    while True:
        try:
            return fn(*args, **kwargs)
        except TypeError as e:
            msg = str(e)
            dropped = None
            for k in list(kwargs):
                if f"'{k}'" in msg and "unexpected keyword" in msg:
                    dropped = k
                    kwargs.pop(k)
                    log(f"note: installed datamapplot doesn't support '{k}', dropping it")
                    break
            if dropped is None:
                raise


def _categorical_palette(categories):
    import matplotlib
    import matplotlib.colors as mcolors
    cmap = matplotlib.colormaps["tab20"]
    return {c: mcolors.to_hex(cmap(i % 20)) for i, c in enumerate(categories)}


def render_preview_png(args, coords, coarse_vector, out_png):
    try:
        import datamapplot
        import matplotlib
        matplotlib.use("Agg")
        fig, ax = datamapplot.create_plot(
            coords, list(coarse_vector),
            noise_label="Unlabelled",
            title=args.title or "Datamap",
            sub_title=args.subtitle or "",
            darkmode=args.darkmode,
        )
        fig.savefig(out_png, dpi=150, bbox_inches="tight")
        log(f"preview PNG written: {out_png}")
        return
    except ImportError:
        pass
    except Exception as e:
        log(f"note: datamapplot preview failed ({type(e).__name__}: {e}); "
            "using matplotlib fallback")
    _preview_png_matplotlib(args, coords, coarse_vector, out_png)


def _preview_png_matplotlib(args, coords, coarse_vector, out_png):
    """Dependency-light preview: matplotlib scatter + labels at cluster medians."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        dark = bool(args.darkmode)
        bg, fg = ("#10101a", "#e8e8f0") if dark else ("#ffffff", "#1a1a2e")
        labels = np.asarray(coarse_vector, dtype=object)
        uniq = [l for l in dict.fromkeys(labels) if l != "Unlabelled"]
        cmap = plt.get_cmap("tab20")
        color_of = {l: cmap(i % 20) for i, l in enumerate(sorted(uniq))}
        fig, ax = plt.subplots(figsize=(12, 9), facecolor=bg)
        ax.set_facecolor(bg)
        pt_colors = [color_of.get(l, (0.5, 0.5, 0.5, 1.0)) for l in labels]
        size = max(0.5, min(8, 40000 / max(len(coords), 1)))
        ax.scatter(coords[:, 0], coords[:, 1], s=size, c=pt_colors,
                   alpha=0.6, linewidths=0)
        for l in uniq:
            idx = np.where(labels == l)[0]
            cx, cy = np.median(coords[idx, 0]), np.median(coords[idx, 1])
            ax.text(cx, cy, str(l), ha="center", va="center", fontsize=11,
                    fontweight="bold", color=fg,
                    path_effects=None, zorder=5,
                    bbox=dict(boxstyle="round,pad=0.25", fc=bg, ec="none", alpha=0.65))
        ax.set_title(args.title or "Datamap", color=fg, fontsize=16, fontweight="bold")
        ax.axis("off")
        fig.savefig(out_png, dpi=150, bbox_inches="tight", facecolor=bg)
        plt.close(fig)
        log(f"preview PNG written (matplotlib fallback): {out_png}")
    except Exception as e:
        log(f"WARNING: static preview failed ({type(e).__name__}: {e}). "
            "Interactive HTML is unaffected; see references/troubleshooting.md")


def render_custom(args, manifest, coords, vectors, hover, df, out_html):
    """Fill the bundled deck.gl template with an inline JSON payload."""
    template_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                 "assets", "custom_template.html")
    with open(template_path, encoding="utf-8") as f:
        template = f.read()

    cats = None
    palette = {}
    if args.color_col and args.color_col in df.columns:
        cats = df[args.color_col].astype(str).fillna("unknown").tolist()
        palette = _categorical_palette(sorted(set(cats)))
    urls = df[args.url_col].astype(str).tolist() if args.url_col and args.url_col in df.columns else None

    label_layers = []
    for vec, raw in zip(vectors, [None] * len(vectors)):
        entries = {}
        for lbl in set(vec):
            if lbl == "Unlabelled":
                continue
            idx = np.where(vec == np.array(lbl, dtype=object))[0]
            if len(idx) == 0:
                continue
            cx, cy = float(np.median(coords[idx, 0])), float(np.median(coords[idx, 1]))
            entries[lbl] = {"x": round(cx, 3), "y": round(cy, 3), "n": int(len(idx))}
        label_layers.append(entries)

    payload = {
        "title": args.title or "Datamap",
        "subtitle": args.subtitle or f"n={len(hover):,} · {datetime.date.today().isoformat()}",
        "darkmode": bool(args.darkmode),
        "points": [[float(x), float(y)] for x, y in coords],
        "hover": hover,
        "fine_labels": list(vectors[-1]),
        "label_layers": label_layers,
        "colors": [palette.get(c, "#8888aa") for c in cats] if cats else None,
        "urls": urls,
    }
    html = template.replace("/*__DATAMAP_DATA__*/null", json.dumps(payload))
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)


# ----------------------------------------------------------------------------- validate

def cmd_validate(args):
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("  PASS  " if cond else "  FAIL  ") + msg)
        ok = ok and bool(cond)

    manifest = load_manifest(args.workdir)
    check(bool(manifest), "manifest.json exists")
    check("cache_keys" in manifest, "build stage recorded in manifest")
    try:
        _, coords, layer_labels = _load_build(args.workdir)
        check(np.isfinite(coords).all(), "layout coordinates all finite")
        check(coords.std(axis=0).min() > 1e-6, "layout is not degenerate (points not collapsed)")
        for i, l in enumerate(layer_labels):
            k = len(set(l)) - (1 if -1 in l else 0)
            check(k >= 1, f"layer {i} has >=1 cluster ({k} found)")
    except SystemExit as e:
        check(False, str(e))

    outputs = manifest.get("outputs", {})
    html = outputs.get("html")
    if html and os.path.exists(html):
        with open(html, encoding="utf-8", errors="ignore") as f:
            content = f.read(50_000_000)
        check(len(content) > 10_000, f"HTML output is non-trivial ({len(content):,} chars)")
        sidecar = bool(manifest.get("render_params", {}).get("sidecar"))
        if not sidecar:
            check(("deck" in content.lower() or "datamap" in content.lower()),
                  "HTML contains renderer code")
        png = outputs.get("preview_png")
        check(png and os.path.exists(png) and os.path.getsize(png) > 5000,
              "preview PNG exists and is non-trivial")
    else:
        check(False, "rendered HTML exists (run `render` first)")
    print("VALIDATION " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


# ----------------------------------------------------------------------------- selftest

SELFTEST_TOPICS = {
    "networking": ["bgp route leak detected on transit provider", "ISP peering agreement at IXP",
                   "fiber backbone latency between data centers", "autonomous system announces new prefix",
                   "DNS resolver anycast deployment", "packet loss on submarine cable route"],
    "cooking":    ["slow roasted tomato pasta with garlic", "sourdough starter feeding schedule",
                   "grilled salmon with miso glaze recipe", "how to caramelize onions properly",
                   "braised short ribs in red wine", "crispy roast potatoes with duck fat"],
    "astronomy":  ["exoplanet transit observed by space telescope", "supernova remnant in nearby galaxy",
                   "asteroid flyby closest approach tonight", "dark matter halo simulation results",
                   "radio burst from distant magnetar", "lunar eclipse visible this weekend"],
    "finance":    ["quarterly earnings beat analyst estimates", "bond yields rise on inflation data",
                   "startup raises series B funding round", "central bank holds interest rates steady",
                   "merger approved by competition regulator", "index funds see record inflows"],
    "gardening":  ["pruning tomato suckers for bigger fruit", "compost bin carbon nitrogen balance",
                   "raised bed soil mix for root vegetables", "overwintering dahlias in cold climates",
                   "companion planting basil with peppers", "drip irrigation setup for herb garden"],
    "ml":         ["transformer attention head visualization", "gradient descent learning rate warmup",
                   "fine tuning language model on domain data", "embedding space nearest neighbor search",
                   "overfitting reduced with dropout layers", "contrastive loss for image retrieval"],
}


def cmd_selftest(args):
    import pandas as pd
    rng = np.random.default_rng(0)
    rows = []
    for topic, seeds in SELFTEST_TOPICS.items():
        for i in range(60):
            base = seeds[i % len(seeds)]
            words = base.split()
            rng.shuffle(words)
            extra = seeds[(i + 1) % len(seeds)].split()[:3]
            rows.append({"text": " ".join(words + extra),
                         "topic": topic,
                         "url": f"https://example.com/{topic}/{i}",
                         "year": int(2018 + (i % 8))})
    df = pd.DataFrame(rows).sample(frac=1, random_state=0).reset_index(drop=True)
    os.makedirs(args.workdir, exist_ok=True)
    data_path = os.path.join(args.workdir, "selftest_data.csv")
    df.to_csv(data_path, index=False)

    ns = argparse.Namespace(
        data=data_path, text_col="text", workdir=args.workdir, embeddings=None,
        embedder="tfidf", engine="auto", layers=2, sample=None, seed=42,
        umap_neighbors=15, umap_min_dist=0.1)
    cmd_build(ns)

    ns2 = argparse.Namespace(
        workdir=args.workdir, labels=None, out=os.path.join(args.workdir, "selftest_map.html"),
        title="Selftest Datamap", subtitle="synthetic 6-topic corpus", darkmode=True,
        hover_cols="topic,year", color_col="topic", url_col="url", histogram_col="year",
        mode=args.mode, sidecar=False, hover_max_chars=300,
        auto_labels=True, auto_labels_fine=False)
    cmd_render(ns2)

    ns3 = argparse.Namespace(workdir=args.workdir)
    rc = cmd_validate(ns3)
    log("SELFTEST " + ("PASSED" if rc == 0 else "FAILED"))
    return rc


# ----------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="embed, layout, cluster; emit cluster_samples.json")
    b.add_argument("--data", required=True)
    b.add_argument("--text-col", required=True)
    b.add_argument("--workdir", required=True)
    b.add_argument("--embeddings", default=None,
                   help=".npy/.npz row-aligned precomputed embeddings")
    b.add_argument("--embedder", default="auto", choices=["auto", "st", "tfidf"])
    b.add_argument("--engine", default="auto", choices=["auto", "full", "lite"],
                   help="full=UMAP+HDBSCAN (default when installed); "
                        "lite=numpy-only fallback for restricted environments")
    b.add_argument("--layers", type=int, default=3, choices=[1, 2, 3])
    b.add_argument("--sample", type=int, default=None)
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--umap-neighbors", type=int, default=15)
    b.add_argument("--umap-min-dist", type=float, default=0.1)
    b.set_defaults(func=cmd_build)

    r = sub.add_parser("render", help="labels + cached build -> HTML + preview PNG")
    r.add_argument("--workdir", required=True)
    r.add_argument("--labels", default=None, help="labels.json from Claude labeling step")
    r.add_argument("--out", required=True)
    r.add_argument("--title", default=None)
    r.add_argument("--subtitle", default=None)
    r.add_argument("--darkmode", action="store_true")
    r.add_argument("--hover-cols", default=None)
    r.add_argument("--color-col", default=None)
    r.add_argument("--url-col", default=None)
    r.add_argument("--histogram-col", default=None)
    r.add_argument("--mode", default="stock", choices=["stock", "custom"])
    r.add_argument("--sidecar", action="store_true",
                   help="write point data as separate files instead of inline")
    r.add_argument("--hover-max-chars", type=int, default=300)
    r.add_argument("--auto-labels", action="store_true",
                   help="keyword-label any cluster missing from labels.json")
    r.add_argument("--auto-labels-fine", action="store_true",
                   help="keyword-label only the finest layer's missing clusters")
    r.set_defaults(func=cmd_render)

    v = sub.add_parser("validate", help="structural checks on a finished workdir")
    v.add_argument("--workdir", required=True)
    v.set_defaults(func=cmd_validate)

    s = sub.add_parser("selftest", help="full pipeline on bundled synthetic data")
    s.add_argument("--workdir", required=True)
    s.add_argument("--mode", default="stock", choices=["stock", "custom"])
    s.set_defaults(func=cmd_selftest)

    args = p.parse_args()
    rc = args.func(args)
    sys.exit(rc or 0)


if __name__ == "__main__":
    main()
