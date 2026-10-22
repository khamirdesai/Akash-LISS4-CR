"""Re-score the LISS-IV exact-GT benchmark on validation tiles whose clear target acquisition
never appeared in training (CLEAN), and on the remaining tiles of the same shards (LEAKED) as a
reproduction control. Uses the archive's own code: R34ExactGT tile construction (real Chhaya cloud
transplanted onto the clear tile, seed 11) and train_r34.evaluate_r34 / baselines / floor."""
import os, sys, json, time, argparse
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
H = os.path.join(HERE, "hfdl")
sys.path.insert(0, os.path.join(H, "05_isro_experiments/experiments"))
os.environ["LISS4_SAR_STORE"] = os.path.join(H, "04_models_and_runs/r34/sar_store")
os.environ["LISS4_DEM_STORE"] = os.path.join(H, "03_liss4_dem/dem_store")
import liss4_chhaya as CH
CH.CL, CH.CA, CH.CS = [os.path.join(H, f"03_liss4_dem/cache/chhaya_{c}.npy") for c in "LAS"]
import r34_data as RD, liss4_ft as FT
from train_r34 import evaluate_r34, cloudy_baseline_r34, const_oracle_r34

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=768)
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--models", default="R35_stageA,R44")
ap.add_argument("--out", default=os.path.join(HERE, "regime_eval.json"))
a = ap.parse_args()
torch.set_num_threads(a.threads)
CK = {"R35_stageA": os.path.join(H, "04_models_and_runs/runs/R35_SOTA/stage_a/best.pt"),
      "R44": os.path.join(H, "05_isro_experiments/experiments/MODELS/stage1_cloud_R44_coarsesar.pt")}

cs = json.load(open(os.path.join(HERE, "clean_set.json")))
clean = set(cs["clean"])
VAL = os.path.join(H, "04_models_and_runs/r34/patches_v3/pairs_val")
fields = {}
rows = {"clean": [], "leaked": []}
for s in cs["shards"]:
    meta = json.load(open(os.path.join(VAL, f"{s}_meta.json")))
    fields[s] = {f: np.load(os.path.join(VAL, f"{s}_{f}.npy"), mmap_mode="r") for f in ("clear", "sid", "yx")}
    for k, name in enumerate(meta):
        rows["clean" if name in clean else "leaked"].append((s, k))


class Base:
    """Minimal stand-in for the R34Data base: rows + field accessor."""
    def __init__(self, r): self.rows = r
    def _get(self, j, f):
        s, k = j
        return fields[s][f][k]


REGIMES = {"thin": dict(thin_frac=1.0), "ordinary": dict(), "opaque": dict(opaque_frac=1.0, opaque_hard=0.5)}


class ExactGT(RD.R34ExactGT):
    def __init__(self, r, n, **kw):
        super().__init__(Base(r), n=n, **kw)   # seed 11, min_cover 0.15 as in r35_final


res = {"n_rows": {g: len(r) for g, r in rows.items()}, "groups": {}}
for g in [f"clean/{k}" for k in REGIMES]:
    ds = ExactGT(rows["clean"], a.n, **REGIMES[g.split("/")[1]])
    dl = torch.utils.data.DataLoader(ds, batch_size=8, num_workers=0)
    out = {"n_tiles": len(ds)}
    t = time.time()
    out["cloudy input"] = cloudy_baseline_r34(dl, "cpu")
    out["mean-colour floor"] = const_oracle_r34(dl, "cpu")
    for m in a.models.split(","):
        net = FT.build_stage_a(CK[m], aux_ch=8, ffc_blocks=6, device="cpu").eval()
        with torch.no_grad():
            out[m] = evaluate_r34(net, dl, "cpu")
        del net
        print(f"[{g}] {m} done ({time.time()-t:.0f}s)", flush=True)
    res["groups"][g] = out
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    for k, v in out.items():
        if isinstance(v, dict):
            print(f"  {g:7s} {k:18s} PSNR {v['psnr']:6.2f}  cPSNR {v['psnr_cloud']:6.2f}  SSIM {v['ssim']:.3f}  SAM {v['sam']:5.2f}  detail {v.get('detail', float('nan')):.3f}", flush=True)
print("wrote", a.out)
