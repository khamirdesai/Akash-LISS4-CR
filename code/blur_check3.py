"""Blurred / flat copies of the exact target scored with the RELEASED scoring code (tools/score.py:
psnr, ssim, detail_ratio), i.e. the same functions that produced the paper's tables."""
import os, sys, json, importlib.util, numpy as np
from multiprocessing import Pool
from scipy.ndimage import gaussian_filter
S = os.environ.get("AKASH_WORK", ".")   # working folder holding the benchmark arrays and result files
spec = importlib.util.spec_from_file_location("score", f"{S}/release/akash-liss4-cr/tools/score.py")
SC = importlib.util.module_from_spec(spec); spec.loader.exec_module(SC)
import torch
SIG = (1, 2, 4, 8, 16)

def one(i):
    torch.set_num_threads(1)
    Y = np.load(f"{S}/testset/target.npy", mmap_mode="r"); y = np.asarray(Y[i], np.float32)
    fills = {"flat": np.broadcast_to(y.mean(axis=(1, 2), keepdims=True), y.shape).copy()}
    for s in SIG: fills[f"blur{s}"] = gaussian_filter(y, sigma=(0, s, s), mode="reflect")
    t = torch.from_numpy(y)[None]; out = {}
    for k, f in fills.items():
        p = torch.from_numpy(np.ascontiguousarray(f, np.float32))[None]
        out[k] = (float(SC.psnr(p, t)), float(SC.ssim(p, t)), float(SC.detail_ratio(p, t).mean()))
    return out

if __name__ == "__main__":
    n = len(np.load(f"{S}/testset/target.npy", mmap_mode="r"))
    with Pool(4) as p: R = p.map(one, range(n), chunksize=16)
    rep = {k: dict(zip(("psnr", "ssim", "detail"), np.mean([r[k] for r in R], axis=0).round(4).tolist())) for k in R[0]}
    for f in ("Cloudy_input", "Inpainting_(Telea)", "Mean-colour_floor", "R35_Stage_A", "R44_(shipped)"):
        rows = json.load(open(f"{S}/bench/{f}.json"))["rows"]
        rep[f] = {m: round(float(np.nanmean([r[m] for r in rows])), 4) for m in ("psnr", "ssim", "detail")}
    json.dump(rep, open(f"{S}/blur_check3.json", "w"), indent=1); print(json.dumps(rep, indent=1))
