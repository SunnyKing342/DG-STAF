import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.distance import trbc_matrix
from utils.metrics import ranking_metrics, reciprocal_metrics
from .alignment import similarity_matrix, topk_smoothing, sinkhorn_log, reciprocal_matches
from .encoders import StructuralEncoder, TextEncoder, VisualEncoder
from .gated_fusion import DynamicConfidenceGating, ReliabilityGate, LearnedReliabilityGate, row_zscore
from .spatio_temporal import SpatioTemporalAdaptiveFusion

MODALITIES = ("s", "w", "v", "l", "g")  # structural, semantic (BERT), visual, literal (Levenshtein), g = position (optional)


class DGSTAF(nn.Module):
    """DG-STAF: TR-BC distance matrices -> DCG -> STAF -> (smoothing, Sinkhorn OT, reciprocal check).

    Encoders are shared between the source and target graphs. Embeddings are mapped into
    (0, 1) with a sigmoid so that Bray-Curtis is well defined and the maximum variance of
    x - y in TR-BC is 1.
    """

    def __init__(self, cfg, n_spatial, n_temporal):
        super().__init__()
        m = cfg["model"]
        self.m = m
        self.struct_enc = StructuralEncoder(m["struct_in"], m["gat_hidden"], m["gat_layers"],
                                            m["gat_heads"], m["dropout"])
        self.text_enc = TextEncoder(m["text_in"], m["text_dim"])
        self.vis_enc = VisualEncoder(m["vis_in"], m["vis_hidden"], m["vis_dim"], m["dropout"])
        self.active = [MODALITIES.index(x) for x in m["modalities"]]   # ablation: modality subset
        self.dcg = DynamicConfidenceGating(m["dcg_tau"], m["dcg_var_scale"])
        self.rgate = ReliabilityGate(m.get("gate", "agree") if m.get("gate", "dcg") in ("agree", "margin") else "agree",
                                     m.get("gate_tau", 0.1), m.get("gate_temp", 0.5))
        if m.get("gate", "dcg") == "dprime":                                      # discriminability-calibrated gate: EMA of d' per modality
            self.register_buffer("dprime", torch.zeros(len(self.active)))
        if m.get("gate", "dcg") == "learned":                                   # parameters only when used (keeps old checkpoints loadable)
            self.lgate = LearnedReliabilityGate(len(self.active), m.get("gate_temp", 0.5))
        self.log_temp = nn.Parameter(torch.tensor(float(m.get("init_log_temp", 2.0))))   # listwise logit scale
        self.staf = SpatioTemporalAdaptiveFusion(n_spatial, n_temporal, len(self.active),
                                                 m["staf_ctx_dim"], m["staf_d_k"], m["staf_d_e"])

    # ------------------------------------------------------------------ embeddings
    def encode(self, d):
        emb = {}
        for side in ("s", "t"):
            emb[side] = {
                "s": torch.sigmoid(self.struct_enc(d[f"{side}_struct"], d[f"{side}_adj"])),
                "w": torch.sigmoid(self.text_enc(d[f"{side}_text"])),
                "v": torch.sigmoid(self.vis_enc(d[f"{side}_vis"])),
            }
        return emb

    # ------------------------------------------------------------------ distance matrices
    def modal_matrices(self, emb, src_idx, tgt_idx, m_lit, d=None):
        """Distance matrices (len(src_idx), len(tgt_idx)) for the active modalities (order s, w, v, l).
        Returns (mats, valids); valids[i] is None, or a bool matrix marking pairs that have evidence
        (the visual modality needs images on both sides)."""
        m = self.m
        mats, valids = [], []
        for i in self.active:
            k = MODALITIES[i]
            valid = None
            if k == "l":
                mats.append(m_lit[src_idx.unsqueeze(1), tgt_idx.unsqueeze(0)])
            elif k == "g":                                   # position evidence: log distance between centroids (metres)
                mats.append(torch.log1p(torch.cdist(d["s_xy"][src_idx], d["t_xy"][tgt_idx]) / 50.0))
            else:
                mats.append(trbc_matrix(emb["s"][k][src_idx], emb["t"][k][tgt_idx], m["trbc_lambda"],
                                        m["trbc_eps"], m["trbc_sigma2_max"], m["dist_chunk"]))
                if k == "v" and d is not None and "s_vis_mask" in d:
                    valid = d["s_vis_mask"][src_idx].unsqueeze(1) & d["t_vis_mask"][tgt_idx].unsqueeze(0)
            valids.append(valid)
        return mats, valids

    def fuse(self, mats, spatial_ids, temporal_ids, valids=None, gold=None):
        """Normalisation, gate (DCG or reliability gate), STAF. `use_dcg` / `use_staf` = false give uniform ablations."""
        m = self.m
        n = len(mats)
        norm = m.get("norm", "none")
        gate = m.get("gate", "dcg")
        fracs = None
        if norm == "row_z":
            zs = [row_zscore(x, (valids[i] if valids else None)) for i, x in enumerate(mats)]
            mats, fracs = [z for z, _ in zs], [f for _, f in zs]
        if not m["use_dcg"] or gate == "uniform":
            sigma2 = torch.stack([x.var(unbiased=False) for x in mats])
            omega = torch.full((n,), 1.0 / n, device=mats[0].device)
            gated = [omega[i] * x for i, x in enumerate(mats)]
        elif gate == "dprime":
            if fracs is None:
                raise ValueError("gate dprime needs model.norm=row_z")
            if gold is not None and self.training:                                # measure d' on the labelled training pairs
                self._update_dprime(mats, valids, gold)
            omega = torch.softmax(self.dprime.clamp_min(0.0) / m.get("gate_tau", 0.5), dim=0)
            sigma2 = self.dprime.clamp_min(0.0)
            gated = [omega[i] * x for i, x in enumerate(mats)]
        elif gate == "peak":                                                      # peak-confidence gate: how far the best match of query i stands out in modality m
            if fracs is None:
                raise ValueError("gate peak needs model.norm=row_z")
            conf = []
            for i, z in enumerate(mats):
                v = valids[i] if (valids and valids[i] is not None) else None
                zz = z if v is None else torch.where(v, z, torch.full_like(z, 1e4))
                conf.append((-zz.min(1).values).clamp_min(0.0) * (fracs[i] > 0).float())
            C = torch.stack(conf, 1).detach()                                    # (B, M), z-scored peak = (row mean - best distance) / row std
            cs = (C - C.mean(0, keepdim=True)) / (C.std(0, keepdim=True) + 1e-6)  # calibrated across queries, label-free
            omega = torch.softmax(cs / m.get("gate_tau", 1.0), dim=1)
            sigma2 = C.mean(0)
            gated = [omega[:, i:i + 1] * x for i, x in enumerate(mats)]
        elif gate in ("agree", "margin", "learned"):
            if fracs is None:
                raise ValueError("gate agree/margin/learned needs model.norm=row_z")
            omega = self.lgate(mats, fracs) if gate == "learned" else self.rgate(mats, fracs)   # (B, M)
            sigma2 = torch.stack([x.var(unbiased=False) for x in mats])
            gated = [omega[:, i:i + 1] * x for i, x in enumerate(mats)]
        else:
            gated, omega, sigma2 = self.dcg(mats)
        if m["use_staf"]:
            unified, w = self.staf(gated, spatial_ids, temporal_ids, omega)
        else:
            w = torch.full((mats[0].size(0), n), 1.0 / n, device=mats[0].device)
            unified = sum(w[:, i:i + 1] * g for i, g in enumerate(gated))
        om = omega if omega.dim() == 1 else omega.mean(0)
        return unified, w, om, sigma2

    @torch.no_grad()
    def _update_dprime(self, zmats, valids, gold):
        """d'_m = (mean z of non-matching candidates - mean z of the gold candidate) / pooled std, over the batch, valid
        entries only. A modality whose distances barely separate the gold candidate from the rest (relative to its
        own within-class variance) has d' ~ 0 and is gated out; EMA keeps the statistic stable across batches."""
        b = zmats[0].size(0)
        rows = torch.arange(b, device=zmats[0].device)
        ema = float(self.m.get("gate_ema", 0.9))
        for i, z in enumerate(zmats):
            v = valids[i].float() if (valids is not None and valids[i] is not None) else torch.ones_like(z)
            gm = torch.zeros_like(z, dtype=torch.bool)
            gm[rows, gold] = True
            pv, nv = gm & (v > 0), (~gm) & (v > 0)
            if pv.sum() < 3 or nv.sum() < 3:
                continue
            zp, zn = z[pv], z[nv]
            sd = (0.5 * (zp.var(unbiased=False) + zn.var(unbiased=False))).clamp_min(1e-6).sqrt()
            dp = ((zn.mean() - zp.mean()) / sd).clamp_min(0.0)
            self.dprime[i] = dp if float(self.dprime[i]) == 0.0 else ema * self.dprime[i] + (1 - ema) * dp

    # ------------------------------------------------------------------ training
    def training_loss(self, d, pair_src, pair_tgt, gamma, mu, num_neg=1):
        emb = self.encode(d)
        if self.m.get("loss", "hinge") == "listwise":
            return self._listwise_loss(d, emb, pair_src, pair_tgt, mu)
        mats, valids = self.modal_matrices(emb, pair_src, pair_tgt, d["m_lit"], d)          # B x B each
        ctx = d["s_ctx"][pair_src]
        unified, w, omega, _ = self.fuse(mats, ctx[:, 0], ctx[:, 1], valids, gold=torch.arange(len(pair_src), device=pair_src.device))
        b = unified.size(0)
        pos = unified.diagonal()
        # random in-batch negatives j != i (a negative equal to the gold target is masked out)
        r = torch.randint(0, b - 1, (b, num_neg), device=unified.device)
        j = r + (r >= torch.arange(b, device=unified.device).unsqueeze(1)).long()
        neg = unified.gather(1, j)
        valid = (pair_tgt[j] != pair_tgt.unsqueeze(1)).float()
        hinge = F.relu(gamma + pos.unsqueeze(1) - neg) * valid
        l_align = hinge.sum() / valid.sum().clamp_min(1.0)
        l_reg = -(w * torch.log(w + 1e-12)).sum(dim=-1).mean()                  # entropy of w
        return l_align + mu * l_reg, {"align": l_align.item(), "reg": l_reg.item(),
                                      "omega": omega.detach().cpu().tolist()}

    def _listwise_loss(self, d, emb, pair_src, pair_tgt, mu):
        """Softmax cross-entropy over a candidate list = the batch targets + random targets drawn from ALL
        target entities (distractors included) + the `n_hard` targets with the smallest name distance to each
        anchor (the confusable ways). Matches the evaluation, which ranks against every target."""
        m = self.m
        dev = pair_src.device
        n_t = d["n_t"]
        parts = [pair_tgt, torch.randint(0, n_t, (int(m.get("n_cand", 256)),), device=dev)]
        nh = int(m.get("n_hard", 0))
        if nh > 0:
            lit = d["m_lit"][pair_src].clone()
            lit.scatter_(1, pair_tgt.unsqueeze(1), float("inf"))
            parts.append(lit.topk(nh, dim=1, largest=False).indices.reshape(-1))
        cand = torch.unique(torch.cat(parts))
        gold = torch.searchsorted(cand, pair_tgt)
        mats, valids = self.modal_matrices(emb, pair_src, cand, d["m_lit"], d)
        ctx = d["s_ctx"][pair_src]
        unified, w, omega, _ = self.fuse(mats, ctx[:, 0], ctx[:, 1], valids, gold=gold)
        logits = -unified * self.log_temp.exp()
        l_align = F.cross_entropy(logits, gold)
        l_reg = -(w * torch.log(w + 1e-12)).sum(dim=-1).mean()
        return l_align + mu * l_reg, {"align": l_align.item(), "reg": l_reg.item(),
                                      "omega": omega.detach().cpu().tolist()}

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def unified_matrix(self, d):
        """Full M_unified over all source x all target entities; DCG statistics are global."""
        emb = self.encode(d)
        all_s = torch.arange(d["n_s"], device=d["s_ctx"].device)
        all_t = torch.arange(d["n_t"], device=d["s_ctx"].device)
        mats, valids = self.modal_matrices(emb, all_s, all_t, d["m_lit"], d)
        unified, w, omega, sigma2 = self.fuse(mats, d["s_ctx"][:, 0], d["s_ctx"][:, 1], valids)
        return unified, {"omega": omega.cpu().tolist(), "sigma2": sigma2.cpu().tolist(),
                         "mean_w": w.mean(0).cpu().tolist()}

    @torch.no_grad()
    def evaluate(self, d, pair_idx, use_ot=True):
        """Hits@1/10 and MRR on `pair_idx` ranking over the FULL target set."""
        self.eval()
        m = self.m
        unified, info = self.unified_matrix(d)
        smooth = topk_smoothing(similarity_matrix(unified), m["topk_K"], m["topk_beta"])
        pairs = d["pairs"][pair_idx]
        src, tgt = pairs[:, 0], pairs[:, 1]
        res = ranking_metrics(smooth[src], tgt)
        if use_ot:
            plan = sinkhorn_log(smooth, m["ot_eps"], m["ot_iters"])
            ot = ranking_metrics(plan[src], tgt)
            res.update({f"ot_{k}": v for k, v in ot.items()})
            res.update(reciprocal_metrics(reciprocal_matches(plan), pairs))
        res.update(info)
        return res

