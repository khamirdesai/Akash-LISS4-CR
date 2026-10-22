"""Crushed-to-black measure (archive definition, liss4_eval37.py: a pixel is black when its darkest
band is below 0.02; 'crush' is the excess over the exact target) for the release (R44) and the
warm-start (R35 Stage A) on the fixed benchmark, same inputs/composite as benchmark.py.
Checkpoints are read with weights_only=True."""
import os, sys, json, time, argparse
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); H = os.path.join(HERE, "hfdl")
sys.path.insert(0, os.path.join(H, "05_isro_experiments/experiments"))
import r35_core as R35, liss4_ft as FT
ap = argparse.ArgumentParser(); ap.add_argument("--model"); ap.add_argument("--n", type=int, default=1024)
ap.add_argument("--threads", type=int, default=2); a = ap.parse_args()
torch.set_num_threads(a.threads)
CK = {"release": "05_isro_experiments/experiments/MODELS/stage1_cloud_R44_coarsesar.pt",
      "warmstart": "04_models_and_runs/runs/R35_SOTA/stage_a/best.pt"}
T = os.path.join(HERE, "testset")
X = np.load(f"{T}/cloudy.npy", mmap_mode="r"); Y = np.load(f"{T}/target.npy", mmap_mode="r")
M = np.load(f"{T}/cloudmask.npy", mmap_mode="r"); SAR = np.load(f"{T}/sar.npy", mmap_mode="r")
DEM = np.load(f"{T}/dem.npy", mmap_mode="r"); META = json.load(open(f"{T}/meta.json"))
idx = np.arange(len(META)) if a.n <= 0 else np.unique(np.linspace(0, len(META) - 1, a.n).round().astype(int))
net = FT.build_stage_a(os.path.join(H, CK[a.model]), aux_ch=8, ffc_blocks=6, device="cpu").eval()
rows = []; t0 = time.time()
with torch.no_grad():
    for i in idx:
        x = torch.from_numpy(np.asarray(X[i], np.float32))[None]; y = torch.from_numpy(np.asarray(Y[i], np.float32))[None]
        cm = torch.from_numpy(np.asarray(M[i], np.float32))[None, None]
        sar = torch.from_numpy(np.asarray(SAR[i], np.float32))[None]; dem = torch.from_numpy(np.asarray(DEM[i], np.float32))[None]
        aux = torch.cat([torch.zeros_like(x[:, :1]).repeat(1, 4, 1, 1), dem, sar], 1)
        p = R35.composite(R35.forward_padded(net, x, aux, cm), x, cm)[0].clamp(0, 1)
        bp = (p.min(1)[0] < 0.02).float(); bt = (y.min(1)[0] < 0.02).float(); c = (cm[:, 0] > 0.5).float()
        nc = float(c.sum())
        rows.append({"i": int(i), "regime": META[i]["regime"],
                     "spk": float(bp.mean()), "spk_gt": float(bt.mean()),
                     "crush": max(0.0, float(bp.mean() - bt.mean())),
                     "cloud_px": nc,
                     "black_cloud": float((bp * c).sum() / nc) if nc > 0 else None,
                     "black_cloud_gt": float((bt * c).sum() / nc) if nc > 0 else None})
        if len(rows) % 128 == 0: print(a.model, len(rows), f"{time.time()-t0:.0f}s", flush=True)
json.dump({"model": a.model, "n": len(rows), "rows": rows}, open(os.path.join(HERE, f"black_{a.model}.json"), "w"))
for rg in ("thin", "ordinary", "opaque", "all"):
    rr = [r for r in rows if rg == "all" or r["regime"] == rg]
    bc = [r["black_cloud"] for r in rr if r["black_cloud"] is not None]; bg = [r["black_cloud_gt"] for r in rr if r["black_cloud_gt"] is not None]
    print(f"{a.model:9s} {rg:8s} n={len(rr):4d} crush(frame)={np.mean([r['crush'] for r in rr]):.4f} "
          f"spk={np.mean([r['spk'] for r in rr]):.4f} spk_gt={np.mean([r['spk_gt'] for r in rr]):.4f} "
          f"black-in-cloud pred={np.mean(bc):.4f} gt={np.mean(bg):.4f}", flush=True)
