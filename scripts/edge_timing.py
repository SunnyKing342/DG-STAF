"""Inference latency and peak memory of a trained DG-STAF checkpoint on one benchmark fold (all source x all target distance matrices,
fusion, top-K smoothing, ranking of the test queries). Usage: BENCH_TAG=bench2 python scripts/edge_timing.py"""
import glob, json, os, sys, time
import numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from models import DGSTAF                      # noqa: E402
from utils.data import load_benchmark          # noqa: E402
TAG = os.environ.get("BENCH_TAG", "bench2")
SYNC, RES, DESIGN, FOLD = "synchronized_e2", "cv2e2", "rz_unif", 0

def run(device, use_ot, reps):
    d = load_benchmark(os.path.join(ROOT, "data", TAG, "n0", SYNC), device, FOLD)
    ck = torch.load(sorted(glob.glob(os.path.join(ROOT, "results", TAG, "n0", RES, f"{DESIGN}_f{FOLD}", "checkpoints", "seed*.pth")))[0], map_location=device, weights_only=False)
    model = DGSTAF(ck["cfg"], ck["n_spatial"], ck["n_temporal"]).to(device)
    model.load_state_dict(ck["model"]); model.eval()
    idx = d["split_test"].to(device)
    model.evaluate(d, idx, use_ot=use_ot)                       # warm-up
    if device.type == "cuda":
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); res = model.evaluate(d, idx, use_ot=use_ot)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    mem = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else float("nan")
    return {"device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "threads": torch.get_num_threads(),
            "sinkhorn": use_ot, "latency_s_median": float(np.median(ts)), "latency_s_min": float(np.min(ts)), "peak_gpu_mem_gb": mem,
            "n_source": int(d["n_s"]), "n_target": int(d["n_t"]), "test_queries": int(len(idx)),
            "hits@1": float(res["ot_hits@1"] if use_ot else res["hits@1"]), "mrr": float(res["ot_mrr"] if use_ot else res["mrr"]),
            "params_m": sum(p.numel() for p in model.parameters()) / 1e6}

if __name__ == "__main__":
    out = []
    for dev, ot, reps in ((torch.device("cuda"), False, 20), (torch.device("cuda"), True, 10), (torch.device("cpu"), False, 5)):
        r = run(dev, ot, reps); print(r, flush=True); out.append(r)
    json.dump(out, open(os.path.join(ROOT, "results", "edge_timing.json"), "w"), indent=1)
