"""5-fold cross-validated design search (test = fold k, val = fold k+1, train = rest) on one benchmark variant.
Every design is trained on every fold (default 3 seeds) and evaluated on val AND test. Design choice must use the pooled
VALIDATION metrics only. Resumable. Usage: BENCH_TAG=bench2 python scripts/cv_runner.py --designs base,lw_rz_agree [--variant n0]"""
import argparse, json, os, shutil, subprocess, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAG = os.environ.get("BENCH_TAG", "bench2")
SYNC_NAME = os.environ.get("SYNC_NAME", "synchronized_cv2")
RES_NAME = os.environ.get("RES_NAME", "cv2")
PY = sys.executable
RZ = ["model.norm=row_z"]
LW = ["model.loss=listwise", "model.n_cand=256", "model.n_hard=8"]
GF = ["model.modalities=[s,w,l]"]
DESIGNS = {
    "base": [],
    "rz_unif": RZ + ["model.gate=uniform"],
    "rz_dcg": RZ + ["model.gate=dcg"],
    "lw_unif": LW + ["model.use_dcg=false"],
    "lw_rz_unif": LW + RZ + ["model.gate=uniform"],
    "lw_rz_dcg": LW + RZ + ["model.gate=dcg"],
    "lw_rz_agree": LW + RZ + ["model.gate=agree"],
    "lw_rz_margin": LW + RZ + ["model.gate=margin", "model.gate_tau=1.0"],
    "lw_rz_agree_nostaf": LW + RZ + ["model.gate=agree", "model.use_staf=false"],
    "lw_rz_unif_nostaf": LW + RZ + ["model.gate=uniform", "model.use_staf=false"],
}
POS = ["model.modalities=[s,w,v,l,g]"]
for k in ("lw_rz_unif", "lw_rz_agree", "lw_rz_margin", "lw_rz_dcg"):          # position as an explicit modality inside the model
    DESIGNS["pos_" + k[3:]] = DESIGNS[k] + POS
DESIGNS["pos_rz_learned"] = DESIGNS["lw_rz_unif"] + ["model.gate=learned"] + POS
DESIGNS["pos_rz_learned_nostaf"] = DESIGNS["pos_rz_learned"] + ["model.use_staf=false"]
DP = ["model.gate=dprime", "model.gate_tau=0.5"]                                       # discriminability (d') gate
DESIGNS["rz_dprime"] = LW + RZ + DP                                                      # paper inputs (s,w,v,l), no position
DESIGNS["pos_rz_dprime"] = LW + RZ + DP + POS                                            # + position modality
DESIGNS["pos_rz_dprime_nostaf"] = DESIGNS["pos_rz_dprime"] + ["model.use_staf=false"]
for _n, _mods in {"m_v": "v", "m_g": "g", "m_gv": "g,v", "m_gl": "g,l", "m_glv": "g,l,v", "m_gwl": "g,w,l", "m_gwlv": "g,w,l,v", "m_wl": "w,l", "m_wlv": "w,l,v"}.items():
    DESIGNS[_n] = LW + RZ + ["model.gate=uniform", f"model.modalities=[{_mods}]"]       # modality-subset diagnostics (does visual add anything?)
POS4 = ["model.modalities=[s,w,l,g]"]                                                  # position, no visual modality
DESIGNS["pos4_rz_dcg"] = DESIGNS["lw_rz_dcg"] + POS4
DESIGNS["pos4_rz_dcg_nostaf"] = DESIGNS["pos4_rz_dcg"] + ["model.use_staf=false"]      # does STAF still help without the visual modality?
DESIGNS["pos4_rz_unif"] = DESIGNS["lw_rz_unif"] + POS4
DESIGNS["pos_rz_dcg_v4"] = DESIGNS["pos_rz_dcg"] + ["model.dcg_var_scale=4.0"]       # stronger visual discount
DESIGNS["pos_rz_dcg_v16"] = DESIGNS["pos_rz_dcg"] + ["model.dcg_var_scale=16.0"]
DESIGNS["pos_rz_dcg_nostaf"] = DESIGNS["lw_rz_dcg"] + POS + ["model.use_staf=false"]   # STAF ablation with position
for k in list(DESIGNS):                                    # GPS-free twin of every design (no visual modality)
    DESIGNS[k + "_gf"] = DESIGNS[k] + GF
ANC = ["data.anchors=32", "model.struct_in=36"]                                         # GPS-free topological position (hop distance to 32 training anchors)
FOUR = ["model.modalities=[s,w,v,l]"]                                                   # the paper's four modalities, no position
for _n, _mods in {"m_s": "s", "m_sw": "s,w", "m_sl": "s,l"}.items():
    DESIGNS[_n] = LW + RZ + ["model.gate=uniform", f"model.modalities=[{_mods}]"]       # structure-only diagnostics (is the graph informative?)
DESIGNS["anc_rz_unif"] = DESIGNS["lw_rz_unif"] + ANC
DESIGNS["anc_rz_dcg"] = DESIGNS["lw_rz_dcg"] + ANC
DESIGNS["anc_rz_unif_nostaf"] = DESIGNS["anc_rz_unif"] + ["model.use_staf=false"]
DESIGNS["anc_rz_unif_novis"] = DESIGNS["anc_rz_unif"] + ["model.modalities=[s,w,l]"]   # anchors, no visual
DESIGNS["anc_rz_dcg_novis"] = DESIGNS["anc_rz_dcg"] + ["model.modalities=[s,w,l]"]
DESIGNS["anc_pos_rz_dcg"] = DESIGNS["anc_rz_dcg"] + POS                                 # anchors + position modality
DESIGNS["raw_dcg"] = LW + ["model.gate=dcg"]                                            # paper-faithful: raw distances, global-variance DCG, 4 paper modalities
DESIGNS["raw_unif"] = LW + ["model.gate=uniform"]                                       # same, uniform weights
PK = ["model.gate=peak", "model.gate_tau=1.0"]                                          # peak-confidence gate (per-query, label-free)
PK5 = ["model.gate=peak", "model.gate_tau=0.5"]
DESIGNS["peak_rz"] = LW + RZ + PK                                                       # paper's four modalities
DESIGNS["peak_rz_t05"] = LW + RZ + PK5
DESIGNS["peak_rz_nostaf"] = DESIGNS["peak_rz"] + ["model.use_staf=false"]
DESIGNS["pos_peak_rz"] = LW + RZ + PK + POS                                             # + position as fifth modality
DESIGNS["pos_peak_rz_t05"] = LW + RZ + PK5 + POS
DESIGNS["pos_peak_rz_nostaf"] = DESIGNS["pos_peak_rz"] + ["model.use_staf=false"]
LOG = os.path.join(ROOT, "results", TAG, "cv_log.txt")

def say(m):
    line = time.strftime("%H:%M:%S ") + m
    print(line, flush=True)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    open(LOG, "a", encoding="utf-8").write(line + "\n")

def run(args):
    p = subprocess.run([PY] + args, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode:
        say("FAILED rc=%d: %s" % (p.returncode, " ".join(args)[:200]))
        for l in (p.stdout + p.stderr).strip().splitlines()[-8:]:
            say("   " + l)
    return p.returncode == 0

def build_cv(variant):
    vd = os.path.join(ROOT, "data", TAG, variant)
    sync = os.path.join(vd, SYNC_NAME)
    if os.path.isfile(os.path.join(sync, "benchmark.pt")):
        return True
    os.makedirs(sync, exist_ok=True)
    shutil.copy(os.path.join(vd, "synchronized/pairs.csv"), os.path.join(sync, "pairs.csv"))
    return run(["scripts/synchronize_data.py", "build", "--config", f"data/{TAG}/{variant}/config.yaml", "--set",
                f"data.dir=./data/{TAG}/{variant}/{SYNC_NAME}"])

def one(variant, design, fold, seeds):
    out = f"results/{TAG}/{variant}/{RES_NAME}/{design}_f{fold}"
    if os.path.isfile(os.path.join(ROOT, out, "logs/test_test.json")) and os.path.isfile(os.path.join(ROOT, out, "logs/test_val.json")):
        return True
    ov = [f"train.save_dir=./{out}/checkpoints", f"train.log_dir=./{out}/logs", f"data.fold={fold}"] + DESIGNS[design] + os.environ.get("CV_EXTRA", "").split()
    base = ["--config", f"data/{TAG}/{variant}/config.yaml", "--data_dir", f"./data/{TAG}/{variant}/{SYNC_NAME}"]
    ok = run(["train.py"] + base + ["--seeds"] + [str(s) for s in seeds] + ["--set"] + ov)
    for sp in ("val", "test"):
        ok = ok and run(["test.py"] + base + ["--split", sp, "--no_ot", "--set"] + ov)
    return ok

def summarize(variant):
    res = {}
    root = os.path.join(ROOT, "results", TAG, variant, RES_NAME)
    if not os.path.isdir(root):
        return
    for name in sorted(os.listdir(root)):
        design, _, f = name.rpartition("_f")
        r = res.setdefault(design, {"val": [], "test": []})
        for sp in ("val", "test"):
            fn = os.path.join(root, name, "logs", f"test_{sp}.json")
            if os.path.isfile(fn):
                s = json.load(open(fn))["summary"]
                r[sp].append({k: s[k]["mean"] for k in ("hits@1", "hits@10", "mrr")})
    out = {}
    for design, r in res.items():
        out[design] = {sp: {"folds": len(v), **{k: float(np.mean([x[k] for x in v])) for k in ("hits@1", "hits@10", "mrr")},
                            "mrr_fold_sd": float(np.std([x["mrr"] for x in v]))} for sp, v in r.items() if v}
    json.dump(out, open(os.path.join(ROOT, "results", TAG, f"cv_summary2_{variant}{'' if RES_NAME == 'cv2' else '_' + RES_NAME}.json"), "w"), indent=1)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--designs", default="base,rz_unif,lw_unif,lw_rz_unif,lw_rz_agree,lw_rz_margin,lw_rz_dcg")
    ap.add_argument("--variant", default="n0", help="comma list of variants, e.g. n0,n50,out20,dgcj")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    for variant in a.variant.split(","):
        if not build_cv(variant):
            continue
        for design in a.designs.split(","):
            for fold in a.folds:
                say(f"== {variant}/{design} fold {fold}")
                one(variant, design, fold, a.seeds)
            s = summarize(variant)
            if s and design in s:
                say(f"   {variant}/{design}: val MRR {s[design].get('val', {}).get('mrr', float('nan')):.4f}  test MRR {s[design].get('test', {}).get('mrr', float('nan')):.4f}")
        summarize(variant)
    say("CV DONE")

if __name__ == "__main__":
    main()
