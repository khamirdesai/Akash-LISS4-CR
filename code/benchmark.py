"""Score every method on the fixed Akash-LISS4-CR exact-GT test set, per tile.

All methods receive the same cloudy tile, the same radar/DEM and the same REFERENCE cloud mask,
and every output passes through the same composite (clear pixels = input), so differences are
reconstruction only. Metrics are the archive's own (crlib_sota / r35_core). Checkpoints are read
with torch.load(weights_only=True): tensors only, no code."""
import os, sys, json, time, argparse
import numpy as np, torch, cv2

HERE = os.path.dirname(os.path.abspath(__file__)); H = os.path.join(HERE, "hfdl")
EXP = os.path.join(H, "05_isro_experiments/experiments")
sys.path.insert(0, EXP)
import crlib_sota as S, r35_core as R35, liss4_ft as FT
sys.path.insert(0, os.path.join(H, "09_deliverables/main"))
import importlib.util
_spec = importlib.util.spec_from_file_location("B", os.path.join(H, "09_deliverables/main/sota_baselines.py"))
B = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(B)

ap = argparse.ArgumentParser()
ap.add_argument("--methods", default="all")
ap.add_argument("--n", type=int, default=0, help="0 = all tiles; else a strided subset")
ap.add_argument("--complement", type=int, default=0, help="score the tiles NOT in the --n strided subset")
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--shard", default="0/1", help="k/K: score every K-th tile starting at k")
ap.add_argument("--out", default=os.path.join(HERE, "bench"))
a = ap.parse_args()
torch.set_num_threads(a.threads); os.makedirs(a.out, exist_ok=True)

T = os.path.join(HERE, "testset")
X = np.load(f"{T}/cloudy.npy", mmap_mode="r"); Y = np.load(f"{T}/target.npy", mmap_mode="r")
M = np.load(f"{T}/cloudmask.npy", mmap_mode="r"); SAR = np.load(f"{T}/sar.npy", mmap_mode="r")
DEM = np.load(f"{T}/dem.npy", mmap_mode="r"); META = json.load(open(f"{T}/meta.json"))
idx = np.arange(len(META)) if a.n <= 0 else np.unique(np.linspace(0, len(META) - 1, a.n).round().astype(int))
if a.complement: idx = np.setdiff1d(np.arange(len(META)), idx)
_k, _K = map(int, a.shard.split("/")); idx = idx[_k::_K]

CK = {"R35 Stage A": "04_models_and_runs/runs/R35_SOTA/stage_a/best.pt",
      "R44 (shipped)": "05_isro_experiments/experiments/MODELS/stage1_cloud_R44_coarsesar.pt",
      "max-PSNR (d_ref)": "05_isro_experiments/experiments/MODELS/stage1_cloud_d_ref_maxPSNR.pt",
      "R46 chroma c10": "05_isro_experiments/experiments/MODELS/stage1_cloud_R46_chroma10.pt"}
ZS = {"DSen2-CR (S2, zero-shot)": "dsen2cr", "GLF-CR (S2, zero-shot)": "glfcr",
      "UnCRtainTS (S2, zero-shot)": "uncrtaints", "DiffCR (S2, zero-shot)": "diffcr",
      "FusionNet (S2, zero-shot)": "fusionnet"}


def sload(path):
    return torch.load(os.path.join(H, path), map_location="cpu", weights_only=True)


def liss(name, zero=()):
    net = FT.build_stage_a(os.path.join(H, CK[name]), aux_ch=8, ffc_blocks=6, device="cpu").eval()
    def run(x, sar, dem, cp):
        aux = torch.cat([torch.zeros_like(x[:, :1]).repeat(1, 4, 1, 1), dem, sar], 1)
        for c in zero: aux[:, c] = 0
        return R35.composite(R35.forward_padded(net, x, aux, cp), x, cp)[0]
    return run


def liss_bridge():
    a_run = liss("R35 Stage A")
    br = FT.build_bridge(aux_ch=8, base=96, init_ckpt=os.path.join(H, "04_models_and_runs/runs/R35_SOTA/bridge/best.pt"), device="cpu").eval()
    def run(x, sar, dem, cp):
        pa = a_run(x, sar, dem, cp)
        aux = torch.cat([torch.zeros_like(x[:, :1]).repeat(1, 4, 1, 1), dem, sar], 1)
        mean, _ = br.sample(pa, S.DiffusionBridge.make_cond(pa, x, aux, cp), steps=10, n_samples=1)
        g = R35.soft_gate(cp)
        return g * mean + (1 - g) * x
    return run


_SOLD = None
def _old_crlib():
    """The SEN12MS-CR FusionNet predates the LISS-IV widening (4-ch stem, no harmonisation head);
    build it from the deliverable's own crlib_sota so the checkpoint loads exactly."""
    global _SOLD
    if _SOLD is None:
        sp = importlib.util.spec_from_file_location("crlib_sota_s2", os.path.join(H, "09_deliverables/main/crlib_sota.py"))
        _SOLD = importlib.util.module_from_spec(sp); sp.loader.exec_module(_SOLD)
    return _SOLD


def zeroshot(name):
    if name == "fusionnet":
        net = _old_crlib().FusionNet(opt_ch=3, encoder="convnext_small", pretrained=False, cloud_head=True)
    else:
        net, _ = B.build_model(name, opt_ch=3, pretrained=False)
    net.load_state_dict(sload(f"09_deliverables/main/runs__{name}__best.pt")); net.eval()
    def run(x, sar, dem, cp):
        cpn = S.cloud_prob_channel(x)                         # the input channel it was trained on
        if name == "diffcr":
            out = B.diffcr_reconstruct(net, x, sar, cpn, steps=6, n_samples=1)
        elif hasattr(net, "reconstruct"):
            out = net.reconstruct(x, sar, cpn)
        else:
            out = S.recon_of(net(x, sar, cpn))
        return R35.composite(out.clamp(0, 1), x, cp, use_head=False)[0]   # same reference-mask composite
    return run


FTN = {"DSen2-CR (LISS-IV ft)": "dsen2cr", "GLF-CR (LISS-IV ft)": "glfcr", "UnCRtainTS (LISS-IV ft)": "uncrtaints",
       "DiffCR (LISS-IV ft)": "diffcr", "FusionNet (LISS-IV ft)": "fusionnet"}


def finetuned(name):
    """A SEN12MS-CR model after the equal-budget LISS-IV adaptation (finetune.py). Trained with the
    reference cloud mask as its cloud channel, so it is scored with it, exactly like our models."""
    if name == "fusionnet":
        net = _old_crlib().FusionNet(opt_ch=3, encoder="convnext_small", pretrained=False, cloud_head=True)
    else:
        net, _ = B.build_model(name, opt_ch=3, pretrained=False)
    net.load_state_dict(torch.load(os.path.join(HERE, "ft_runs", f"{name}.pt"), map_location="cpu", weights_only=True)); net.eval()
    def run(x, sar, dem, cp):
        if name == "diffcr":
            out = B.diffcr_reconstruct(net, x, sar, cp, steps=6, n_samples=1)
        elif hasattr(net, "reconstruct"):
            out = net.reconstruct(x, sar, cp)
        else:
            out = S.recon_of(net(x, sar, cp))
        return R35.composite(out.clamp(0, 1), x, cp, use_head=False)[0]
    return run


def telea(x, sar, dem, cp):
    xs = x[0].numpy(); m = (cv2.dilate((cp[0, 0].numpy() > 0.5).astype(np.uint8), np.ones((3, 3), np.uint8)))
    out = np.stack([cv2.inpaint((np.clip(b, 0, 1) * 65535).astype(np.uint16), m, 5, cv2.INPAINT_TELEA)
                    .astype(np.float32) / 65535 for b in xs])   # cv2's float32 path is unstable; use 16-bit
    return R35.composite(torch.from_numpy(out)[None].clamp(0, 1), x, cp, use_head=False)[0]


METHODS = {"Cloudy input": lambda: (lambda x, s, d, cp: x),
           "Mean-colour floor": None,
           "Inpainting (Telea)": lambda: telea}
METHODS.update({k: (lambda v=v: zeroshot(v)) for k, v in ZS.items()})
METHODS.update({k: (lambda v=v: finetuned(v)) for k, v in FTN.items()})
METHODS.update({k: (lambda k=k: liss(k)) for k in CK})
METHODS["R35 Stage A + CloudBridge"] = liss_bridge
METHODS["R44 no radar"] = lambda: liss("R44 (shipped)", zero=(6, 7))
METHODS["R44 no DEM"] = lambda: liss("R44 (shipped)", zero=(4, 5))
METHODS["R44 no radar, no DEM"] = lambda: liss("R44 (shipped)", zero=(4, 5, 6, 7))
sel = list(METHODS) if a.methods == "all" else [m.strip() for m in a.methods.split(";")]


def metrics(pred, tgt, cm):
    out = {"psnr": S.psnr(pred, tgt).item(), "psnr_cloud": S.psnr_masked(pred, tgt, cm).item(),
           "ssim": S.ssim(pred, tgt).item(), "sam": S.sam_deg(pred, tgt).item(),
           "sam_cloud": S.sam_deg(pred, tgt, cm).item(), "ndvi_cloud": S.ndvi_mae(pred, tgt, cm).item(),
           "detail": float(R35.detail_ratio(pred, tgt).mean())}
    vis = (cm <= 0.5).float()
    if float(vis.mean()) > 0.02:
        d = (((pred - tgt) ** 2) * vis).sum() / (vis.sum() * pred.shape[1])
        out["psnr_clear"] = float(10 * torch.log10(1.0 / (d + 1e-9)))
    return out


for name in sel:
    fn_out = os.path.join(a.out, name.replace("/", "_").replace(" ", "_") + (".comp" if a.complement else "") + ("" if _K == 1 else f".s{_k}of{_K}") + ".json")
    if os.path.exists(fn_out):
        print("skip (done):", name, flush=True); continue
    t0 = time.time()
    run = None if name == "Mean-colour floor" else METHODS[name]()
    part = fn_out + ".partial"                       # resumable: tiles already scored survive a restart
    rows = json.load(open(part))["rows"] if os.path.exists(part) else []
    done = {r["i"] for r in rows}
    if done: print(f"resume {name}: {len(done)} tiles already scored", flush=True)
    with torch.no_grad():
        for i in idx:
            if int(i) in done: continue
            x = torch.from_numpy(np.asarray(X[i], np.float32))[None]
            y = torch.from_numpy(np.asarray(Y[i], np.float32))[None]
            cm = torch.from_numpy(np.asarray(M[i], np.float32))[None, None]
            sar = torch.from_numpy(np.asarray(SAR[i], np.float32))[None]
            dem = torch.from_numpy(np.asarray(DEM[i], np.float32))[None]
            pred = y.mean((2, 3), keepdim=True).expand_as(y) if run is None else run(x, sar, dem, cm)
            r = metrics(pred.clamp(0, 1), y, cm); r["i"] = int(i)
            if run is None: r["detail"] = 0.0
            rows.append(r)
            if len(rows) % 64 == 0:
                json.dump({"rows": rows}, open(part + ".tmp", "w")); os.replace(part + ".tmp", part)
    rows.sort(key=lambda r: r["i"])
    json.dump({"method": name, "n": len(rows), "sec": time.time() - t0, "rows": rows}, open(fn_out, "w"))
    if os.path.exists(part): os.remove(part)
    m = {k: float(np.nanmean([r.get(k, np.nan) for r in rows])) for k in ("psnr", "psnr_cloud", "ssim", "sam", "detail")}
    print(f"{name:30s} n={len(rows)} {time.time()-t0:6.0f}s  PSNR {m['psnr']:.2f} cPSNR {m['psnr_cloud']:.2f} SSIM {m['ssim']:.3f} SAM {m['sam']:.2f} detail {m['detail']:.3f}", flush=True)
del sel
