"""Pooled 5-fold CV per-query comparison with paired bootstrap CIs.
For each fold k (test = fold k): per-query pessimistic-tie reciprocal rank of
  gps_nn, name_only, gps_plus_name (weight tuned on that fold's validation split) and every requested design
(seed-averaged). Pools the 5 test folds -> every entity is a test query exactly once. Paired bootstrap over queries.
Usage: BENCH_TAG=bench2 python scripts/cv_paired.py --variant n0,out20,dgcj --designs pos_rz_unif,pos_rz_dcg [--ref pos_rz_unif]"""
import argparse, glob, os, sys
import numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from models import DGSTAF                                           # noqa: E402
from models.alignment import topk_smoothing, similarity_matrix, sinkhorn_log   # noqa: E402
from utils.data import load_benchmark                              # noqa: E402
TAG = os.environ.get("BENCH_TAG", "bench2")
SYNC_NAME = os.environ.get("SYNC_NAME", "synchronized_cv2")
RES_NAME = os.environ.get("RES_NAME", "cv2")
OT = bool(os.environ.get("OT"))      # rank by the Sinkhorn plan instead of the smoothed similarity
ENS = bool(os.environ.get("ENS"))    # average the smoothed similarity of all seeds before ranking (seed ensemble)

def pess_rank(dist, gold):
    g = dist[np.arange(len(gold)), gold][:, None]
    return (dist <= g).sum(1).astype(float)

def boot_ci(x, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n, len(x)))
    m = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="n0")
    ap.add_argument("--designs", default="pos_rz_unif,pos_rz_dcg")
    ap.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    designs = a.designs.split(",")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for variant in a.variant.split(","):
        sync = os.path.join(ROOT, "data", TAG, variant, SYNC_NAME)
        per = {k: [] for k in ["gps_nn", "name_only", "gps_plus_name"] + designs}
        h1 = {k: [] for k in per}; h10 = {k: [] for k in per}
        fold_mrr = {k: [] for k in per}
        for fold in a.folds:
            d = load_benchmark(sync, dev, fold)
            sxy, txy = d["s_xy"].cpu().numpy(), d["t_xy"].cpu().numpy()
            lit = d["m_lit"].cpu().numpy()
            P = d["pairs"].cpu().numpy()
            def dist(ix):
                q = P[ix, 0]
                return np.sqrt(((sxy[q][:, None, :] - txy[None]) ** 2).sum(-1)), lit[q], P[ix, 1]
            gv, nv, gtv = dist(d["split_val"].cpu().numpy())
            gt, nt, gtt = dist(d["split_test"].cpu().numpy())
            best, bw = -1, 0.0
            for w in (0.0, 10, 30, 100, 300, 1000, 3000, 10000):
                m = (1.0 / pess_rank(gv + w * nv, gtv)).mean()
                if m > best:
                    best, bw = m, w
            r = {"gps_nn": pess_rank(gt, gtt), "name_only": pess_rank(nt, gtt), "gps_plus_name": pess_rank(gt + bw * nt, gtt)}
            rk = {k: v for k, v in r.items()}
            for des in designs:
                cks = sorted(glob.glob(os.path.join(ROOT, "results", TAG, variant, RES_NAME, f"{des}_f{fold}", "checkpoints", "seed*.pth")))
                rr, r1, r10, sms = [], [], [], []
                for p in cks:
                    ck = torch.load(p, map_location=dev, weights_only=False)
                    model = DGSTAF(ck["cfg"], ck["n_spatial"], ck["n_temporal"]).to(dev)
                    model.load_state_dict(ck["model"]); model.eval()
                    with torch.no_grad():
                        na = ck["cfg"]["data"].get("anchors", 0)
                        dd = load_benchmark(sync, dev, fold, anchors=na) if na else d
                        un, info = model.unified_matrix(dd)
                        sm = topk_smoothing(similarity_matrix(un), model.m["topk_K"], model.m["topk_beta"])
                        if OT:
                            sm = sinkhorn_log(sm, model.m["ot_eps"], model.m["ot_iters"])
                    q = torch.as_tensor(P[d["split_test"].cpu().numpy(), 0], device=dev)
                    sms.append(sm[q].cpu().numpy())
                    if not ENS:
                        rank_ = pess_rank(-sms[-1], gtt)
                        rr.append(1.0 / rank_); r1.append((rank_ <= 1).astype(float)); r10.append((rank_ <= 10).astype(float))
                    if len(rr) == 1:
                        try:
                            print(f"[{variant} f{fold} {des}] sigma2:", np.round(np.array(info["sigma2"], dtype=float), 4), flush=True)
                            print(f"[{variant} f{fold} {des}] omega (mean over queries):", np.round(np.mean(np.array(info["omega"], dtype=float).reshape(-1, np.array(info["omega"]).shape[-1]), 0), 3), flush=True)
                        except Exception as e:
                            print("omega print skipped:", e)
                if ENS and sms:
                    rank_ = pess_rank(-np.mean(sms, 0), gtt)
                    rr, r1, r10 = [1.0 / rank_], [(rank_ <= 1).astype(float)], [(rank_ <= 10).astype(float)]
                r[des] = None if not rr else np.mean(rr, 0)    # seed-averaged reciprocal rank
                if rr:
                    rk[des] = (np.mean(r1, 0), np.mean(r10, 0))
            for k, v in r.items():
                if v is None:
                    continue
                rec = v if k in designs else 1.0 / v
                per[k].append(rec); fold_mrr[k].append(float(rec.mean()))
                a1, a10 = rk[k] if k in designs else ((rk[k] <= 1).astype(float), (rk[k] <= 10).astype(float))
                h1[k].append(a1); h10[k].append(a10)
        lines = [f"# CV pooled test comparison, variant {variant} ({TAG}) -- reconstruction benchmark", "",
                 "| method | pooled MRR [95% CI] | per-fold MRR |", "|---|---|---|"]
        pooled = {k: np.concatenate(v) for k, v in per.items() if v}
        for k, v in pooled.items():
            m, lo, hi = boot_ci(v)
            lines.append(f"| {k} | {m:.3f} [{lo:.3f},{hi:.3f}] | {' '.join(f'{x:.3f}' for x in fold_mrr[k])} |")
        lines += ["", "| method | Hits@1 [95% CI] | Hits@10 [95% CI] |", "|---|---|---|"]
        for k in pooled:
            x1, x10 = np.concatenate(h1[k]), np.concatenate(h10[k])
            m1, l1, u1 = boot_ci(x1); m2, l2, u2 = boot_ci(x10)
            lines.append(f"| {k} | {m1:.3f} [{l1:.3f},{u1:.3f}] | {m2:.3f} [{l2:.3f},{u2:.3f}] |")
        lines += ["", "Paired difference in MRR (A - B), bootstrap over queries:", "", "| A | B | diff [95% CI] |", "|---|---|---|"]
        names = list(pooled)
        pairs = [(x, y) for x in designs if x in pooled for y in ["gps_nn", "gps_plus_name", "name_only"]]
        pairs += [(x, y) for i, x in enumerate(designs) for y in designs[:i] if x in pooled and y in pooled]
        for x, y in pairs:
            m, lo, hi = boot_ci(pooled[x] - pooled[y])
            lines.append(f"| {x} | {y} | {m:+.3f} [{lo:+.3f},{hi:+.3f}] |")
        out = os.path.join(ROOT, "results", TAG, f"cv_paired_{variant}{'' if RES_NAME == 'cv2' else '_' + RES_NAME}{'_ot' if OT else ''}{'_ens' if ENS else ''}.md")
        open(out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
        print("\n".join(lines), flush=True)

if __name__ == "__main__":
    main()
