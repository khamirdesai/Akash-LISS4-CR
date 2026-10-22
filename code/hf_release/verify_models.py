"""Load every checkpoint from the Hub through akash_cr and re-score benchmark tiles against the paper's per-tile scores.

    python verify.py <dir holding akash_cr/> <benchmark dir: akash/test from the dataset's tools/materialize.py>
                     <per-tile scores: the dataset's metadata/benchmark_scores/> verification.json

This is the script that wrote verification.json here: every stage-1 and baseline checkpoint reproduces the paper's
per-tile PSNR on tiles 0, 1003, 2006 and 3007 to four decimals."""
import json, os, shutil, sys, time
import numpy as np, torch
sys.path.insert(0, sys.argv[1]); import akash_cr as A
T, BS, OUT = sys.argv[2], sys.argv[3], sys.argv[4]
torch.set_num_threads(3)
X = np.load(f"{T}/cloudy.npy", mmap_mode="r"); Y = np.load(f"{T}/target.npy", mmap_mode="r")
M = np.load(f"{T}/cloudmask.npy", mmap_mode="r"); SAR = np.load(f"{T}/sar.npy", mmap_mode="r"); DEM = np.load(f"{T}/dem.npy", mmap_mode="r")
REF = {"release/stage1_fusionnet_R44": "R44_(shipped)", "liss4/warmstart_R35": "R35_Stage_A", "liss4/dev_R46_texture": None,
       "liss4/dev_d_ref_psnr_optimal": None}
lab = {"dsen2cr": "DSen2-CR", "glfcr": "GLF-CR", "uncrtaints": "UnCRtainTS", "diffcr": "DiffCR", "fusionnet": "FusionNet"}
REF.update({f"liss4_equal_budget/{k}": f"{v}_(LISS-IV_ft)" for k, v in lab.items()})
REF.update({f"sen12mscr/{k}": f"{v}_(S2,_zero-shot)" for k, v in lab.items()})
TILES = [0, 1003, 2006, 3007]
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
t = lambda a, i: torch.from_numpy(np.asarray(a[i], np.float32))[None]
for name in A.MODELS:
    if name in res: continue
    t0 = time.time(); net = A.load(name); r = {"loaded_strict": True, "parameters": sum(p.numel() for p in net.parameters())}
    with torch.no_grad():
        if name in REF:
            ref = json.load(open(f"{BS}/{REF[name]}.json"))["rows"] if REF[name] else None
            r["tiles"] = []
            for i in TILES:
                torch.manual_seed(0)
                x, y, cm, sar, dem = t(X, i), t(Y, i), t(M, i)[:, None], t(SAR, i), t(DEM, i)
                p = A.reconstruct(net, x, sar, dem, cm)
                ps = float(10 * torch.log10(1 / ((p - y) ** 2).mean()))
                r["tiles"].append({"i": i, "psnr": round(ps, 4), "paper": None if ref is None else round(ref[i]["psnr"], 4)})
        elif name == "release/stage2_dehazenet2":
            s1 = A.load("release/stage1_fusionnet_R44"); i = 0
            x, y, cm, sar, dem = t(X, i), t(Y, i), t(M, i)[:, None], t(SAR, i), t(DEM, i)
            a, b, c = A.cascade(s1, net, x, sar, dem, cm)
            ps = lambda q: round(float(10 * torch.log10(1 / ((q - y) ** 2).mean())), 4)
            r["cascade_tile0"] = {"stage1": ps(a), "dehazed": ps(b), "levelled": ps(c)}
        elif name == "sen12mscr/cloudbridge":
            fa = A.load("sen12mscr/fusionnet"); i = 0; torch.manual_seed(0)
            x, y, cm, sar = t(X, i), t(Y, i), t(M, i)[:, None], t(SAR, i)
            mean, _ = A.bridge(fa, net, x, sar, cm)
            r["runs_tile0_psnr"] = round(float(10 * torch.log10(1 / ((mean - y) ** 2).mean())), 4)
        else:
            out = net(t(X, 0))
            r["runs"] = True
    r["sec"] = round(time.time() - t0, 1); res[name] = r; print(name, json.dumps(r), flush=True)
    json.dump(res, open(OUT, "w"), indent=1)
    if os.environ.get("AKASH_VERIFY_DROP_CACHE") == "1":            # small disks: drop each checkpoint once checked
        shutil.rmtree(os.environ["HF_HUB_CACHE"], ignore_errors=True)
print("done")
