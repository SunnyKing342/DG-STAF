import os
import random

import numpy as np
import torch
import yaml


def _merge(base, over):
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path):
    """Load a config; keys missing from it (added to the repository defaults later) are filled from configs/dgstaf.yaml."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    default = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "dgstaf.yaml")
    if os.path.isfile(default) and os.path.abspath(default) != os.path.abspath(path):
        with open(default, "r", encoding="utf-8") as f:
            cfg = _merge(yaml.safe_load(f), cfg)
    return cfg


def apply_overrides(cfg, items):
    """Apply `section.key=value` overrides (values parsed as YAML), e.g. model.use_dcg=false."""
    for it in items or []:
        key, val = it.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node[p]
        if parts[-1] not in node:
            raise KeyError(f"unknown config key: {key}")
        node[parts[-1]] = yaml.safe_load(val)
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _dense_adj(edges, n, device):
    adj = torch.eye(n, dtype=torch.bool)
    if edges.numel() > 0:
        adj[edges[0], edges[1]] = True
        adj[edges[1], edges[0]] = True
    return adj.to(device)


def load_benchmark(path, device="cpu", fold=-1, anchors=0, anchor_frac=0.3, anchor_hops=6, anchor_seed=0):
    """Load the benchmark written by scripts/synchronize_data.py and move it to `device`."""
    if os.path.isdir(path):
        path = os.path.join(path, "benchmark.pt")
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"{path} not found. Download the datasets into data/ and run "
            "`python scripts/synchronize_data.py build` first (see README).")
    raw = torch.load(path, map_location="cpu", weights_only=True)
    d = {}
    for k, v in raw.items():
        d[k] = v.to(device) if torch.is_tensor(v) else v
    if fold is not None and fold >= 0 and "fold_idx" in raw:        # 5-fold cross-validation: test = fold, val = next fold
        fi = raw["fold_idx"]
        k = int(fi.max().item()) + 1
        d["split_test"] = (fi == fold).nonzero().squeeze(1).to(device)
        d["split_val"] = (fi == (fold + 1) % k).nonzero().squeeze(1).to(device)
        d["split_train"] = ((fi != fold) & (fi != (fold + 1) % k)).nonzero().squeeze(1).to(device)
    d["s_adj"] = _dense_adj(raw["s_edges"], raw["s_struct"].size(0), device)
    d["t_adj"] = _dense_adj(raw["t_edges"], raw["t_struct"].size(0), device)
    d["n_s"], d["n_t"] = raw["s_struct"].size(0), raw["t_struct"].size(0)
    if anchors and anchors > 0 and "split_train" in d:
        add_anchor_features(d, int(anchors), float(anchor_frac), int(anchor_hops), int(anchor_seed))
    return d


def _hop_features(adj, nodes, hmax):
    """Hop distance from every node to each anchor node (undirected BFS by boolean propagation), mapped to 1/(1+hops);
    nodes farther than `hmax` hops get 1/(2+hmax). Returns (N, K) float."""
    n, k = adj.size(0), len(nodes)
    a = (adj | adj.t()).float()
    reached = torch.zeros(n, k, device=adj.device)
    reached[nodes, torch.arange(k, device=adj.device)] = 1.0
    dist = torch.full((n, k), float(hmax + 1), device=adj.device)
    dist[reached > 0] = 0.0
    for h in range(1, hmax + 1):
        new = ((a @ reached) > 0) & (reached == 0)
        dist[new] = float(h)
        reached = reached + new.float()
    return 1.0 / (1.0 + dist)


def add_anchor_features(d, k, frac, hmax, seed):
    """GPS-free topological position: concatenate hop-distance-to-anchor features to the structural node features.
    Anchors are pairs drawn from the TRAINING pairs only (never validation/test); a source node and its target use the same
    anchor column. Anchor pairs are removed from the supervised training set so that a training pair cannot read its own
    answer off its own anchor column."""
    tr = d["split_train"].cpu()
    g = torch.Generator().manual_seed(seed)
    n_anchor = min(k, max(1, int(round(frac * len(tr)))))
    pick = tr[torch.randperm(len(tr), generator=g)[:n_anchor]]
    pairs = d["pairs"][pick.to(d["pairs"].device)]
    sf = _hop_features(d["s_adj"], pairs[:, 0], hmax)
    tf = _hop_features(d["t_adj"], pairs[:, 1], hmax)
    if n_anchor < k:                                              # fixed width k: zero-pad missing anchor columns
        pad = k - n_anchor
        sf = torch.cat([sf, torch.zeros(sf.size(0), pad, device=sf.device)], 1)
        tf = torch.cat([tf, torch.zeros(tf.size(0), pad, device=tf.device)], 1)
    d["s_struct"] = torch.cat([d["s_struct"], sf], 1)
    d["t_struct"] = torch.cat([d["t_struct"], tf], 1)
    keep = torch.ones(len(d["pairs"]), dtype=torch.bool)
    keep[pick] = False
    d["split_train"] = d["split_train"][keep[d["split_train"].cpu()].to(d["split_train"].device)]
    d["anchor_pairs"] = pairs


def iterate_batches(pair_idx, batch_size, shuffle, generator=None, min_size=2):
    """Yield index tensors over `pair_idx`; a trailing batch smaller than `min_size` is dropped."""
    idx = pair_idx[torch.randperm(len(pair_idx), generator=generator)] if shuffle else pair_idx
    for i in range(0, len(idx), batch_size):
        b = idx[i:i + batch_size]
        if len(b) >= min_size:
            yield b
