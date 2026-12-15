import torch
import torch.nn as nn
import torch.nn.functional as F


class DynamicConfidenceGating(nn.Module):
    """Dynamic Confidence Gating (DCG), Eqs. global_var, gate_weight, gate_recalibrate.

    Parameter-free. For every modality distance matrix M_m it computes the global variance
    sigma_m^2 over all entries, then omega = softmax(sigma^2 / tau) and M_hat_m = omega_m M_m.
    """

    def __init__(self, tau=0.5, var_scale=1.0):
        super().__init__()
        self.tau = tau
        # var_scale = 1.0 is the paper formula. The raw variances of distances in [0, ~1] are
        # tiny, so with tau = 0.5 the softmax is close to uniform; see README ("DCG scale").
        self.var_scale = var_scale

    def forward(self, mats, stats_mats=None):
        """mats: list of M x (rows, cols) matrices (order s, w, v, l).
        stats_mats: optional matrices used only to compute sigma^2 (e.g. the full matrix at
        inference). Returns (list of gated matrices, omega of shape (M,), sigma2 of shape (M,)).
        """
        ref = mats if stats_mats is None else stats_mats
        sigma2 = torch.stack([m.var(unbiased=False) for m in ref])
        omega = torch.softmax(self.var_scale * sigma2 / self.tau, dim=0)
        gated = [omega[i] * m for i, m in enumerate(mats)]
        return gated, omega, sigma2


def row_zscore(mat, valid=None, eps=1e-6):
    """Per-row standardisation of a distance matrix over its valid candidates.
    Returns (z, frac) where z has 0 at invalid entries and frac is the valid fraction per row."""
    if valid is None:
        mean = mat.mean(1, keepdim=True)
        var = ((mat - mean) ** 2).mean(1, keepdim=True)
        return (mat - mean) / (var + 1e-8).sqrt(), torch.ones(mat.size(0), device=mat.device)
    v = valid.float()
    cnt = v.sum(1, keepdim=True).clamp_min(1.0)
    mean = (mat * v).sum(1, keepdim=True) / cnt
    var = (((mat - mean) ** 2) * v).sum(1, keepdim=True) / cnt
    z = (mat - mean) / (var + 1e-8).sqrt() * v          # +1e-8 inside the root keeps the gradient finite for empty rows
    return z, (cnt / mat.size(1)).squeeze(1)


class ReliabilityGate(nn.Module):
    """Query-adaptive modality reliability (replaces the global-variance rule).

    Inputs are row-standardised distance matrices z_m (B, N). Per query i and modality m:
      'agree' : r_m(i) = cosine( softmax(-z_m/T), mean_{m' != m} softmax(-z_m'/T) )
                -> a modality is trusted when its candidate ranking agrees with the others
      'margin': r_m(i) = (second-best z) - (best z)  -> trusted when it separates its top candidate
    omega(i, :) = softmax(r(i, :) / tau). Modalities with fewer than `min_frac` valid candidates get weight 0.
    The reliability statistic is computed without gradient (a measurement, not a learned score).
    """

    def __init__(self, mode="agree", tau=0.1, temp=0.5, min_frac=0.5):
        super().__init__()
        self.mode, self.tau, self.temp, self.min_frac = mode, tau, temp, min_frac

    @torch.no_grad()
    def forward(self, zmats, fracs):
        M = len(zmats)
        if self.mode == "margin":
            r = []
            for z in zmats:
                two = (-z).topk(min(2, z.size(1)), dim=1).values            # largest of -z = smallest z
                r.append(two[:, 0] - two[:, 1] if two.size(1) > 1 else torch.zeros_like(two[:, 0]))
            r = torch.stack(r, 1)
        else:
            p = [torch.softmax(-z / self.temp, dim=1) for z in zmats]
            tot = sum(p)
            r = []
            for m in range(M):
                c = (tot - p[m]) / max(M - 1, 1)
                r.append(F.cosine_similarity(p[m], c, dim=1))
            r = torch.stack(r, 1)
        miss = torch.stack([f < self.min_frac for f in fracs], 1)
        r = r.masked_fill(miss, -1e4)
        omega = torch.softmax(r / self.tau, dim=1)
        return omega.masked_fill(miss, 0.0)


class LearnedReliabilityGate(nn.Module):
    """Learned, query-adaptive modality gate (model.gate=learned).
    Per query i and modality m, four detached reliability features computed on the row-standardised distances:
      f1 = valid fraction - 1 (<= 0), f2 = top-1 / top-2 margin of z, f3 = agreement with the other modalities
      (cosine of softmax(-z/T) with the mean of the others, minus 0.5), f4 = depth of the best match (-min z).
    logit_{i,m} = b_m + sum_k W_{m,k} f_{i,m,k};  omega(i,:) = softmax(logit(i,:)); missing modalities get weight 0.
    b and W are learned end to end through the (listwise) alignment loss; zero initialisation = uniform weights.
    Only M + 4M parameters, so it cannot memorise individual queries."""

    def __init__(self, n_mod, temp=0.5, min_frac=0.5):
        super().__init__()
        self.temp, self.min_frac = temp, min_frac
        self.b = nn.Parameter(torch.zeros(n_mod))
        self.W = nn.Parameter(torch.zeros(n_mod, 4))

    @torch.no_grad()
    def features(self, zmats, fracs):
        M = len(zmats)
        p = [torch.softmax(-z / self.temp, dim=1) for z in zmats]
        tot = sum(p)
        feats = []
        for m, z in enumerate(zmats):
            two = (-z).topk(min(2, z.size(1)), dim=1).values
            margin = (two[:, 0] - two[:, 1]).clamp(0, 5) / 2 if two.size(1) > 1 else torch.zeros_like(two[:, 0])
            agree = F.cosine_similarity(p[m], (tot - p[m]) / max(M - 1, 1), dim=1) - 0.5
            depth = (-z).amax(dim=1).clamp(0, 6) / 3
            feats.append(torch.stack([fracs[m] - 1.0, margin, agree, depth], 1))
        return torch.stack(feats, 1)                                  # (B, M, 4)

    def forward(self, zmats, fracs):
        f = self.features(zmats, fracs)
        logit = self.b.unsqueeze(0) + (self.W.unsqueeze(0) * f).sum(-1)
        miss = torch.stack([fr < self.min_frac for fr in fracs], 1)
        logit = logit.masked_fill(miss, -1e4)
        return torch.softmax(logit, dim=1).masked_fill(miss, 0.0)
