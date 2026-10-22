"""Score methods on GENUINE cloud: curated acquisition-disjoint test pairs, coherent tiles only,
reference = clear partner harmonised to the cloudy date (per-tile gain/bias from QC), cloud mask =
max(alpha, spectral detector) -- the archive's own VAL real route. Same methods, composite and
metric code as benchmark.py. Writes one JSON per method to realbench/."""
import os, sys, json, time, argparse, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); H = os.path.join(HERE, "hfdl")
os.environ["LISS4_SAR_STORE"] = os.path.join(H, "04_models_and_runs/r34/sar_store")
os.environ["LISS4_DEM_STORE"] = os.path.join(H, "03_liss4_dem/dem_store")
src = open(os.path.join(HERE, "benchmark.py")).read().split("def metrics")[0]
ap = argparse.ArgumentParser(); ap.add_argument("--methods", required=True); ap.add_argument("--threads", type=int, default=4)
args = ap.parse_args()
sys.argv = ["benchmark.py", "--methods", "all", "--threads", str(args.threads)]
globals()["__file__"] = os.path.join(HERE, "benchmark.py"); exec(compile(src, "benchmark.py", "exec"), globals())
import liss4_chhaya as CH
CH.CL, CH.CA, CH.CS = [os.path.join(H, f"03_liss4_dem/cache/chhaya_{c}.npy") for c in "LAS"]
import r34_data as RD, liss4_data as LD, liss4_realfix24 as RF24
V3 = os.path.join(H, "04_models_and_runs/r34/patches_v3/pairs_val")
RS = os.path.join(HERE, "realset"); XC = np.load(f"{RS}/cloudy_u16.npy", mmap_mode="r"); AL = np.load(f"{RS}/alpha.npy", mmap_mode="r")
RM = json.load(open(f"{RS}/meta.json")); OUT = os.path.join(HERE, "realbench"); os.makedirs(OUT, exist_ok=True)
CL = np.load(f"{RS}/clear_u16.npy", mmap_mode="r")          # clear partners, extracted once
def tile(j):
    m = RM[j]
    R = LD.refl(np.asarray(CL[j])); x = LD.refl(np.asarray(XC[j]))
    h = np.asarray(m["hab"], np.float32); Rh = np.clip(h[:, 0][:, None, None] * R + h[:, 1][:, None, None], 0, 1)
    cm = np.clip(np.maximum(np.asarray(AL[j], np.float32), RF24.detector(x)), 0, 1)
    dem, sar = RD.terrain_aux(m["sid"], np.asarray(m["yx"]), True, True, None, 0.0, 0.0, size=256)
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a, np.float32))[None]
    return T(x), T(Rh), T(cm)[None] if cm.ndim == 2 else T(cm), T(sar), T(dem)
def metrics(pred, tgt, cm, x):
    out = {"psnr": S.psnr(pred, tgt).item(), "psnr_cloud": S.psnr_masked(pred, tgt, cm).item(),
           "ssim": S.ssim(pred, tgt).item(), "sam": S.sam_deg(pred, tgt).item(),
           "sam_cloud": S.sam_deg(pred, tgt, cm).item(), "ndvi_cloud": S.ndvi_mae(pred, tgt, cm).item(),
           "detail": float(R35.detail_ratio(pred, tgt).mean())}
    # structural agreement inside cloud, invariant to the reference's gain/offset: Pearson
    # correlation of gradient magnitude (band-averaged) over the eroded cloud interior
    g = lambda z: ((z[..., 1:, :-1] - z[..., :-1, :-1]) ** 2 + (z[..., :-1, 1:] - z[..., :-1, :-1]) ** 2).sqrt().mean(1)[0].numpy()
    mk = cv2.erode((cm[0, 0].numpy() > 0.5).astype(np.uint8), np.ones((7, 7), np.uint8))[:-1, :-1] > 0
    if mk.sum() > 500:
        a_, b_ = g(pred)[mk], g(tgt)[mk]
        out["edge_cloud"] = float(np.corrcoef(a_, b_)[0, 1]) if a_.std() > 1e-6 else 0.0
    # placement of structure (rivers, field blocks) at ~17 m: Pearson correlation of Gaussian-smoothed
    # (sigma 3 px) NIR between output and reference, inside the eroded cloud and on visible ground
    lp = lambda z: cv2.GaussianBlur(np.ascontiguousarray(z[0, 2].numpy(), np.float32), (0, 0), 3.0)
    P_, T_ = lp(pred), lp(tgt); cmn = cm[0, 0].numpy()
    for key, msk in (("lp_corr_cloud", cv2.erode((cmn > 0.5).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0),
                     ("lp_corr_visible", cv2.erode((cmn < 0.1).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)):
        if msk.sum() > 500:
            a_, b_ = P_[msk], T_[msk]
            out[key] = float(np.corrcoef(a_, b_)[0, 1]) if a_.std() > 1e-6 and b_.std() > 1e-6 else 0.0
    # reference-free, on genuine cloud: residual cloud (deployed detector on the output, share of the tile),
    # boundary seam (gradient on a 3-px band around the mask edge / gradient on visible ground), and
    # chroma of the fill relative to the surrounding visible ground (the paper's chroma test)
    o = pred[0].numpy(); out["resid_cloud"] = float((RF24.detector(o) > 0.5).mean())
    gm = lambda z: (np.abs(np.diff(z.mean(0), axis=0))[:, :-1] + np.abs(np.diff(z.mean(0), axis=1))[:-1, :])
    m5 = (cmn > 0.5).astype(np.uint8); band = (cv2.dilate(m5, np.ones((3, 3), np.uint8)) - cv2.erode(m5, np.ones((3, 3), np.uint8)))[:-1, :-1] > 0
    visg = cv2.erode((cmn < 0.1).astype(np.uint8), np.ones((5, 5), np.uint8))[:-1, :-1] > 0
    G = gm(o)
    if band.sum() > 100 and visg.sum() > 500: out["seam"] = float(G[band].mean() / (G[visg].mean() + 1e-6))
    sat = lambda z: (z.max(0) - z.min(0)) / (z.max(0) + 1e-6)
    fill, gr = cmn > 0.5, cv2.erode((cmn < 0.1).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if fill.sum() > 500 and gr.sum() > 500: out["chroma_ratio"] = float(sat(o)[fill].mean() / (sat(x[0].numpy())[gr].mean() + 1e-6))
    vis = (cm < 0.1).float()
    if float(vis.mean()) > 0.02:
        d = (((pred - tgt) ** 2) * vis).sum() / (vis.sum() * pred.shape[1]); out["psnr_visible"] = float(10 * torch.log10(1.0 / (d + 1e-9)))
    return out
for name in [m.strip() for m in args.methods.split(";")]:
    fn = os.path.join(OUT, name.replace("/", "_").replace(" ", "_") + ".json")
    if os.path.exists(fn): print("skip", name); continue
    t0 = time.time(); run = None if name == "Mean-colour floor" else METHODS[name](); rows = []
    with torch.no_grad():
        for j in range(len(RM)):
            x, y, cm, sar, dem = tile(j)
            pred = y.mean((2, 3), keepdim=True).expand_as(y) if run is None else run(x, sar, dem, cm)
            r = metrics(pred.clamp(0, 1), y, cm, x); r["i"] = j
            if run is None: r["detail"] = 0.0
            rows.append(r)
    json.dump({"method": name, "n": len(rows), "sec": time.time() - t0, "rows": rows}, open(fn, "w"))
    mm = {k: float(np.nanmean([r.get(k, np.nan) for r in rows])) for k in ("psnr", "psnr_cloud", "ssim", "sam_cloud", "detail")}
    print(f"{name:28s} n={len(rows)} {time.time()-t0:5.0f}s PSNR {mm['psnr']:.2f} cPSNR {mm['psnr_cloud']:.2f} SSIM {mm['ssim']:.3f} cSAM {mm['sam_cloud']:.2f} detail {mm['detail']:.2f}", flush=True)
