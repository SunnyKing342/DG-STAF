"""Benchmark construction for DG-STAF.

Two sub-commands (run from the repository root):

  python scripts/synchronize_data.py candidates   # GPS (5 m) + time-window candidate pairs,
                                                  # to be manually verified
  python scripts/synchronize_data.py build        # graphs, features, distance inputs, splits

Input files (CSV, UTF-8; see README for the schema)
  data/bjtt/entities.csv       id,name,lat,lon[,spatial_ctx,temporal_ctx,timestamp]
  data/bjtt/edges.csv          src,dst                      (road topology of G_S)
  data/dair-v2x/entities.csv   id,name,lat,lon[,timestamp]   (name = RSU / sensor tag string)
  data/dair-v2x/frames.csv     frame_id,entity_id,lat,lon,image_path[,timestamp]
                               (image_path relative to data/dair-v2x/; entity_id may be empty)
  data/synchronized/pairs.csv  src_id,tgt_id                 (manually verified ground truth)
Output: data/synchronized/benchmark.pt
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import BallTree

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data import load_config, apply_overrides, set_seed  # noqa: E402
from utils.distance import normalized_levenshtein_matrix  # noqa: E402

EARTH_RADIUS_M = 6371000.0


def _tree(lat, lon):
    return BallTree(np.radians(np.stack([lat, lon], axis=1)), metric="haversine")


def _rad(meters):
    return meters / EARTH_RADIUS_M


# --------------------------------------------------------------------------- candidates
def cmd_candidates(cfg):
    dc = cfg["data"]
    src = pd.read_csv(os.path.join(dc["bjtt_dir"], "entities.csv"))
    tgt = pd.read_csv(os.path.join(dc["dair_dir"], "entities.csv"))
    tree = _tree(tgt["lat"].values, tgt["lon"].values)
    ind, dist = tree.query_radius(np.radians(src[["lat", "lon"]].values), r=_rad(dc["gt_radius_m"]),
                                  return_distance=True)
    use_time = "timestamp" in src.columns and "timestamp" in tgt.columns
    if use_time:
        ts_s, ts_t = pd.to_datetime(src["timestamp"]), pd.to_datetime(tgt["timestamp"])
    else:
        print("warning: no timestamp column in both tables; time-window filter skipped")
    rows = []
    for i, (js, ds) in enumerate(zip(ind, dist)):
        for j, dd in zip(js, ds):
            if use_time and abs((ts_s[i] - ts_t[j]).total_seconds()) > dc["time_window_s"]:
                continue
            rows.append((src["id"][i], tgt["id"][j], round(float(dd) * EARTH_RADIUS_M, 2)))
    out = os.path.join(dc["dir"], "candidate_pairs.csv")
    os.makedirs(dc["dir"], exist_ok=True)
    pd.DataFrame(rows, columns=["src_id", "tgt_id", "distance_m"]).to_csv(out, index=False)
    print(f"{len(rows)} candidate pairs written to {out}. Verify them manually, then save the "
          f"accepted ones as {os.path.join(dc['dir'], 'pairs.csv')} (columns src_id,tgt_id).")


# --------------------------------------------------------------------------- features
def extract_text_features(texts, cfg, device):
    """BERT [CLS] vectors (768-d), max `bert_max_len` tokens."""
    from transformers import AutoModel, AutoTokenizer
    dc = cfg["data"]
    tok = AutoTokenizer.from_pretrained(dc["bert_name"])
    bert = AutoModel.from_pretrained(dc["bert_name"]).to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), dc["extract_batch"]):
            enc = tok(list(texts[i:i + dc["extract_batch"]]), padding="max_length", truncation=True,
                      max_length=dc["bert_max_len"], return_tensors="pt").to(device)
            out.append(bert(**enc).last_hidden_state[:, 0].cpu())
    return torch.cat(out).float()


DEGRADE = {"mild": (0.6, 2.0), "moderate": (0.35, 5.0), "severe": (0.15, 10.0)}   # (brightness factor, Gaussian-blur radius in px)


def degrade(img):
    """Controlled visual degradation (env VIS_DEGRADE = mild | moderate | severe): darken, then blur. Unset = identity."""
    lvl = os.environ.get("VIS_DEGRADE", "")
    if not lvl:
        return img
    from PIL import ImageEnhance, ImageFilter
    b, r = DEGRADE[lvl]
    return ImageEnhance.Brightness(img).enhance(b).filter(ImageFilter.GaussianBlur(r))


FALLBACK = {}      # basename -> low-resolution path, used when a high-resolution download is missing or corrupt


def open_rgb(p):
    from PIL import Image
    try:
        return Image.open(p).convert("RGB")
    except Exception:
        fb = FALLBACK.get(os.path.basename(p))
        if fb and os.path.isfile(fb):
            return Image.open(fb).convert("RGB")
        raise


def extract_image_features(paths, cfg, device):
    """ImageNet-pretrained ResNet-152 global-average-pooled features (2048-d)."""
    import torchvision
    from PIL import Image
    vm = os.environ.get("VIS_MODEL", "")
    if vm.startswith("dinov2"):                                      # place-recognition-grade features: DINOv2 (CLS || mean patch), L2-normalised parts
        from transformers import AutoModel
        import torchvision.transforms as T
        net = AutoModel.from_pretrained("facebook/" + vm).to(device).eval()
        h = int(os.environ.get("VIS_RES", "224"))
        w = int(round(h * 4 / 3 / 14)) * 14                          # keep the 4:3 frame (no centre crop), sizes are multiples of the patch size 14
        prep = T.Compose([T.Resize((h, w)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        out, bs = [], cfg["data"]["extract_batch"]
        with torch.no_grad():
            for i in range(0, len(paths), bs):
                batch = torch.stack([prep(open_rgb(p)) for p in paths[i:i + bs]]).to(device)
                hs = net(pixel_values=batch).last_hidden_state
                f = torch.cat([torch.nn.functional.normalize(hs[:, 0], dim=-1),
                               torch.nn.functional.normalize(hs[:, 1:].mean(1), dim=-1)], dim=-1)
                out.append(f.cpu())
        return torch.cat(out).float()
    weights = torchvision.models.ResNet152_Weights.IMAGENET1K_V2
    net = torchvision.models.resnet152(weights=weights)
    net.fc = torch.nn.Identity()
    net = net.to(device).eval()
    prep = weights.transforms()
    res = int(os.environ.get("VIS_RES", "0"))                       # e.g. 448: feed higher-resolution input to ResNet-152
    if res:
        from torchvision.transforms._presets import ImageClassification
        prep = ImageClassification(crop_size=res, resize_size=int(res * 1.14), mean=prep.mean, std=prep.std)
    out, bs = [], cfg["data"]["extract_batch"]
    with torch.no_grad():
        for i in range(0, len(paths), bs):
            batch = torch.stack([prep(degrade(open_rgb(p))) for p in paths[i:i + bs]])
            out.append(net(batch.to(device)).cpu())
    return torch.cat(out).float()


# --------------------------------------------------------------------------- graphs
def structural_features(edges, n):
    """Graph-only node descriptors (no GPS): log-degree, mean neighbour degree, clustering
    coefficient, 2-hop neighbourhood size; z-scored within the graph."""
    a = np.zeros((n, n), dtype=np.float32)
    if len(edges):
        a[edges[:, 0], edges[:, 1]] = 1
        a[edges[:, 1], edges[:, 0]] = 1
    np.fill_diagonal(a, 0)
    deg = a.sum(1)
    nbr = (a @ deg) / np.maximum(deg, 1)
    tri = ((a @ a) * a).sum(1)
    clus = tri / np.maximum(deg * (deg - 1), 1)
    two = ((a @ a) > 0).sum(1).astype(np.float32)
    f = np.stack([np.log1p(deg), np.log1p(nbr), clus, np.log1p(two)], axis=1)
    return ((f - f.mean(0)) / (f.std(0) + 1e-6)).astype(np.float32)


def proximity_edges(lat, lon, radius_m):
    ind = _tree(lat, lon).query_radius(np.radians(np.stack([lat, lon], 1)), r=_rad(radius_m))
    return np.array([(i, j) for i, js in enumerate(ind) for j in js if j > i], dtype=np.int64).reshape(-1, 2)


def split_pairs(pairs, ratios, seed):
    """Entity-level split: pairs sharing a source or target entity stay in the same partition."""
    parent = list(range(len(pairs)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    first = {}
    for i, (s, t) in enumerate(pairs.tolist()):
        for key in (("s", s), ("t", t)):
            if key in first:
                parent[find(i)] = find(first[key])
            else:
                first[key] = i
    groups = {}
    for i in range(len(pairs)):
        groups.setdefault(find(i), []).append(i)
    keys = list(groups)
    rng = np.random.RandomState(seed)
    rng.shuffle(keys)
    n = len(pairs)
    cut = [ratios[0] * n, (ratios[0] + ratios[1]) * n]
    parts, count = ([], [], []), 0
    for k in keys:
        which = 0 if count < cut[0] else (1 if count < cut[1] else 2)
        parts[which].extend(groups[k])
        count += len(groups[k])
    return [torch.tensor(sorted(p), dtype=torch.long) for p in parts]


def fold_ids(pairs, k, seed):
    """Entity-level k-fold assignment: pairs sharing a source or target stay in one fold. Returns (n_pairs,) long."""
    parent = list(range(len(pairs)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    first = {}
    for i, (s_, t_) in enumerate(pairs.tolist()):
        for key in (("s", s_), ("t", t_)):
            if key in first:
                parent[find(i)] = find(first[key])
            else:
                first[key] = i
    groups = {}
    for i in range(len(pairs)):
        groups.setdefault(find(i), []).append(i)
    keys = list(groups)
    np.random.RandomState(seed).shuffle(keys)
    out = np.zeros(len(pairs), dtype=np.int64)
    sizes = np.zeros(k)
    for key in sorted(keys, key=lambda q: -len(groups[q])):      # largest first, into the emptiest fold
        f = int(sizes.argmin())
        out[groups[key]] = f
        sizes[f] += len(groups[key])
    return torch.from_numpy(out)


def fold_ids_geo(pairs, src, k, seed, cell_m):
    """Geography-disjoint k-fold: pairs in the same grid cell (cell_m wide, clean source centroid) or sharing an entity stay in one fold,
    so no test road has a training road in its cell."""
    lat = (src["lat_clean"] if "lat_clean" in src else src["lat"]).values.astype(float)
    lon = (src["lon_clean"] if "lon_clean" in src else src["lon"]).values.astype(float)
    dy = cell_m / 111320.0
    dx = cell_m / (111320.0 * np.cos(np.radians(lat.mean())))
    parent = list(range(len(pairs)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    first = {}
    for i, (s_, t_) in enumerate(pairs.tolist()):
        for key in (("s", s_), ("t", t_), ("c", (int(lat[s_] // dy), int(lon[s_] // dx)))):
            if key in first:
                parent[find(i)] = find(first[key])
            else:
                first[key] = i
    groups = {}
    for i in range(len(pairs)):
        groups.setdefault(find(i), []).append(i)
    keys = list(groups)
    np.random.RandomState(seed).shuffle(keys)
    out = np.zeros(len(pairs), dtype=np.int64)
    sizes = np.zeros(k)
    for key in sorted(keys, key=lambda q: -len(groups[q])):
        f = int(sizes.argmin())
        out[groups[key]] = f
        sizes[f] += len(groups[key])
    print("geography-disjoint folds: group count", len(groups), "fold sizes", sizes.tolist())
    return torch.from_numpy(out)


def split_pairs_geo(pairs, src, ratios, seed, cell_m):
    """Geography-disjoint split: whole grid cells (cell_m wide, on the CLEAN source centroid) go to one partition,
    so no test road has a train road within the same cell (spatial block hold-out, Roberts et al. 2017)."""
    lat = (src["lat_clean"] if "lat_clean" in src else src["lat"]).values.astype(float)
    lon = (src["lon_clean"] if "lon_clean" in src else src["lon"]).values.astype(float)
    dy = cell_m / 111320.0
    dx = cell_m / (111320.0 * np.cos(np.radians(lat.mean())))
    cell = {}
    for i, (s_, _) in enumerate(pairs.tolist()):
        cell.setdefault((int(lat[s_] // dy), int(lon[s_] // dx)), []).append(i)
    keys = sorted(cell)
    rng = np.random.RandomState(seed)
    rng.shuffle(keys)
    n = len(pairs)
    cut = [ratios[0] * n, (ratios[0] + ratios[1]) * n]
    parts, count = ([], [], []), 0
    for k in keys:
        which = 0 if count < cut[0] else (1 if count < cut[1] else 2)
        parts[which].extend(cell[k])
        count += len(cell[k])
    return [torch.tensor(sorted(p), dtype=torch.long) for p in parts]


# --------------------------------------------------------------------------- build
def cmd_build(cfg):
    dc = cfg["data"]
    set_seed(dc["split_seed"])
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")
    src = pd.read_csv(os.path.join(dc["bjtt_dir"], "entities.csv"))
    EDGES_NAME = os.environ.get("EDGES_NAME", "edges.csv")            # e.g. edges_b2.csv = bridged connectivity (rebuild_edges.py)
    edges_df = pd.read_csv(os.path.join(dc["bjtt_dir"], EDGES_NAME))
    tgt = pd.read_csv(os.path.join(dc["dair_dir"], "entities.csv"))
    frames = pd.read_csv(os.path.join(dc["dair_dir"], "frames.csv"))
    pairs_df = pd.read_csv(os.path.join(dc["dir"], "pairs.csv"))
    for name, df in (("bjtt entities", src), ("dair entities", tgt)):
        assert df["id"].is_unique, f"duplicate ids in {name}"
    s_index = {k: i for i, k in enumerate(src["id"])}
    t_index = {k: i for i, k in enumerate(tgt["id"])}
    n_s, n_t = len(src), len(tgt)

    pairs = np.array([(s_index[s], t_index[t]) for s, t in zip(pairs_df["src_id"], pairs_df["tgt_id"])
                      if s in s_index and t in t_index], dtype=np.int64)
    missing = len(pairs_df) - len(pairs)
    if missing:
        print(f"warning: {missing} pairs reference unknown ids and were dropped")

    # structural graphs
    s_edges = np.array([(s_index[a], s_index[b]) for a, b in zip(edges_df["src"], edges_df["dst"])
                        if a in s_index and b in s_index], dtype=np.int64).reshape(-1, 2)
    t_edges_f = os.path.join(dc["dair_dir"], EDGES_NAME)
    if os.path.isfile(t_edges_f):          # real target topology (GPS-free), e.g. OSM connectivity
        te = pd.read_csv(t_edges_f)
        t_edges = np.array([(t_index[a], t_index[b]) for a, b in zip(te["src"], te["dst"])
                            if a in t_index and b in t_index], dtype=np.int64).reshape(-1, 2)
    else:                                  # paper's proxy graph from GPS proximity
        t_edges = proximity_edges(tgt["lat"].values, tgt["lon"].values, dc["proxy_radius_m"])
    s_struct, t_struct = structural_features(s_edges, n_s), structural_features(t_edges, n_t)

    # contexts for STAF
    def vocab(col):
        if col not in src.columns:
            return ["<none>"], np.zeros(n_s, dtype=np.int64)
        v = sorted(src[col].astype(str).unique())
        return v, src[col].astype(str).map({k: i for i, k in enumerate(v)}).values

    sp_vocab, sp_ids = vocab("spatial_ctx")
    tm_vocab, tm_ids = vocab("temporal_ctx")

    # visual features
    src_frames_f = os.path.join(dc["bjtt_dir"], "frames.csv")
    pooled = os.path.isfile(src_frames_f)          # separate image pools for source and target
    img_override = os.environ.get("VIS_IMG_DIR")                    # e.g. ./data/bench2/img1024 (files looked up by basename)
    def full(dirn, df):
        if img_override:
            for p in df["image_path"]:
                FALLBACK[os.path.basename(p)] = os.path.normpath(os.path.join(dirn, p))
            return [os.path.normpath(os.path.join(img_override, os.path.basename(p))) for p in df["image_path"]]
        return [os.path.normpath(os.path.join(dirn, p)) for p in df["image_path"]]
    paths = full(dc["dair_dir"], frames)
    s_frames = pd.read_csv(src_frames_f) if pooled else None
    paths_s = full(dc["bjtt_dir"], s_frames) if pooled else []
    uniq = sorted(set(paths) | set(paths_s))
    miss = [p for p in uniq if not os.path.isfile(p) and not os.path.isfile(FALLBACK.get(os.path.basename(p), ""))]
    if miss:
        raise FileNotFoundError(f"{len(miss)} image files not found, e.g. {miss[0]}")
    cache_f = os.environ.get("VIS_CACHE") or dc.get("feature_cache")
    cache = {os.path.basename(k): v for k, v in torch.load(cache_f).items()} if cache_f and os.path.isfile(cache_f) else {}  # keyed by file name so builds in different folders share it
    todo = [p for p in uniq if os.path.basename(p) not in cache]
    print(f"ResNet-152 features: {len(uniq)} images, {len(todo)} to extract (rest cached)")
    if todo:
        new = extract_image_features(todo, cfg, device)
        for p, v in zip(todo, new):
            cache[os.path.basename(p)] = v
        if cache_f:
            os.makedirs(os.path.dirname(os.path.abspath(cache_f)), exist_ok=True)
            torch.save(cache, cache_f)
    vis_dim = next(iter(cache.values())).numel()

    def pool_visual(fr, fpaths, ents, index, k):
        """Per entity: mean feature of its k frames nearest (by the given, possibly noisy, GPS) to the entity."""
        vis, mask = torch.zeros(len(ents), vis_dim), torch.zeros(len(ents), dtype=torch.bool)
        eidx = fr["entity_id"].map(index).values
        lat, lon = ents["lat"].values, ents["lon"].values
        for j, rows in pd.Series(np.arange(len(fr))).groupby(eidx):
            if np.isnan(j):
                continue
            j, rows = int(j), rows.to_numpy()
            if k:
                d = np.hypot((fr["lon"].values[rows] - lon[j]) * 85000.0, (fr["lat"].values[rows] - lat[j]) * 111000.0)
                rows = rows[np.argsort(d)[:k]]
            vis[j] = torch.stack([cache[os.path.basename(fpaths[r])] for r in rows]).mean(0)
            mask[j] = True
        return vis, mask

    if pooled:
        k = dc["image_k"]
        t_vis, t_mask = pool_visual(frames, paths, tgt, t_index, k)
        s_vis, s_mask = pool_visual(s_frames, paths_s, src, s_index, k)
    else:
        f_feat = torch.stack([cache[os.path.basename(p)] for p in paths])
        t_vis, t_mask = pool_visual(frames, paths, tgt, t_index, None)
        gold = {}
        for s_, t_ in pairs.tolist():
            gold.setdefault(s_, set()).add(t_)
        ent = frames["entity_id"].map(t_index)
        ftree = _tree(frames["lat"].values, frames["lon"].values)
        ind, dist = ftree.query_radius(np.radians(src[["lat", "lon"]].values),
                                       r=_rad(dc["image_radius_m"]), return_distance=True)
        s_vis = torch.zeros(n_s, vis_dim)
        s_mask = torch.zeros(n_s, dtype=torch.bool)
        ent_np = ent.values
        for i, (js, ds) in enumerate(zip(ind, dist)):
            js = js[np.argsort(ds)]
            if dc["exclude_matched_frames"] and i in gold:
                js = np.array([j for j in js if ent_np[j] not in gold[i]], dtype=np.int64)
            js = js[:dc["image_k"]]
            if len(js):
                s_vis[i] = f_feat[js].mean(0)
                s_mask[i] = True
    drop = float(os.environ.get("VIS_DROP", "0"))                 # missing-modality control: remove the visual evidence of a random fraction of entities
    if drop > 0:
        rng = np.random.RandomState(7)
        for vis_, mask_ in ((s_vis, s_mask), (t_vis, t_mask)):
            kill = torch.from_numpy(rng.rand(len(mask_)) < drop)
            mask_[kill] = False
            vis_[kill] = 0
    print(f"entities without visual evidence: source {int((~s_mask).sum())}/{n_s}, "
          f"target {int((~t_mask).sum())}/{n_t}")

    # text and literal features
    print("extracting BERT features ...")
    s_text = extract_text_features(src["name"].astype(str).tolist(), cfg, device)
    t_text = extract_text_features(tgt["name"].astype(str).tolist(), cfg, device)
    m_lit = normalized_levenshtein_matrix(src["name"].astype(str), tgt["name"].astype(str))

    xy0 = np.array([src["lon"].mean() * 85000.0, src["lat"].mean() * 111000.0], dtype=np.float32)   # local metric frame
    if dc.get("split_mode", "random") == "geo":
        tr, va, te = split_pairs_geo(pairs, src, dc["split"], dc["split_seed"], dc.get("geo_cell_m", 3000))
    else:
        tr, va, te = split_pairs(pairs, dc["split"], dc["split_seed"])
    bench = {
        "s_struct": torch.from_numpy(s_struct), "t_struct": torch.from_numpy(t_struct),
        "s_edges": torch.from_numpy(s_edges.T.copy()), "t_edges": torch.from_numpy(t_edges.T.copy()),
        "s_text": s_text, "t_text": t_text, "s_vis": s_vis, "t_vis": t_vis,
        "s_vis_mask": s_mask, "t_vis_mask": t_mask, "m_lit": torch.from_numpy(m_lit),
        "s_xy": torch.from_numpy(np.stack([src["lon"].values * 85000.0, src["lat"].values * 111000.0], 1).astype(np.float32) - xy0),
        "t_xy": torch.from_numpy(np.stack([tgt["lon"].values * 85000.0, tgt["lat"].values * 111000.0], 1).astype(np.float32) - xy0),
        "s_ctx": torch.from_numpy(np.stack([sp_ids, tm_ids], 1).astype(np.int64)),
        "pairs": torch.from_numpy(pairs), "fold_idx": (fold_ids_geo(pairs, src, 5, dc["split_seed"], dc.get("geo_cell_m", 3000)) if os.environ.get("GEO_FOLDS") else fold_ids(pairs, 5, dc["split_seed"])), "split_train": tr, "split_val": va, "split_test": te,
        "spatial_vocab": sp_vocab, "temporal_vocab": tm_vocab,
        "s_ids": [str(x) for x in src["id"]], "t_ids": [str(x) for x in tgt["id"]],
    }
    out = os.path.join(dc["dir"], dc.get("bench_name", "benchmark.pt"))
    torch.save(bench, out)
    print(f"{n_s} source / {n_t} target entities, {len(pairs)} pairs "
          f"(train {len(tr)}, val {len(va)}, test {len(te)}) -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["candidates", "build"])
    ap.add_argument("--config", default="configs/dgstaf.yaml")
    ap.add_argument("--data_dir", default=None, help="override data.dir (e.g. data/synchronized_s1)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VAL",
                    help="config overrides, e.g. --set model.use_dcg=false train.epochs=50")
    args = ap.parse_args()
    cfg = apply_overrides(load_config(args.config), args.set)
    if args.data_dir:
        cfg["data"]["dir"] = args.data_dir
    {"candidates": cmd_candidates, "build": cmd_build}[args.command](cfg)


if __name__ == "__main__":
    main()
