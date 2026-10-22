import os, sys, json, numpy as np, torch, cv2
src = open("benchmark.py").read().split("def metrics")[0]
sys.argv_save = list(sys.argv); i = int(sys.argv[1]); OUT = sys.argv[2]
sys.argv = ["benchmark.py", "--methods", "all", "--threads", "4"]
globals()["__file__"] = os.path.abspath("benchmark.py"); exec(compile(src, "benchmark.py", "exec"), globals())
sys.path.insert(0, "."); import liss4_hazecg as HZ2
from fcc import fcc, stretch_from
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
os.makedirs(OUT, exist_ok=True)
x = torch.from_numpy(np.asarray(X[i], np.float32))[None]; y = torch.from_numpy(np.asarray(Y[i], np.float32))[None]
sar = torch.from_numpy(np.asarray(SAR[i], np.float32))[None]; dem = torch.from_numpy(np.asarray(DEM[i], np.float32))[None]
kap = S.cloud_prob_channel(x)                                  # derived from the tile, as deployed
net = FT.build_stage_a(os.path.join(H, CK["R44 (shipped)"]), aux_ch=8, ffc_blocks=6, device="cpu").eval()
aux = torch.cat([torch.zeros_like(x[:, :1]).repeat(1, 4, 1, 1), dem, sar], 1)
with torch.no_grad():
    st1 = R35.composite(R35.forward_padded(net, x, aux, kap), x, kap)[0].clamp(0, 1)
    dn = HZ2.DehazeNet2(base=48).eval()
    dn.load_state_dict(torch.load("hfdl/05_isro_experiments/experiments/MODELS/stage2_dehaze_cloudguided.pt", map_location="cpu", weights_only=True))
    hz = dn(st1, kap)[0].clamp(0, 1)
cp = kap[0, 0].numpy().astype(np.float32)
lv = R35.level_match(hz[0].numpy().copy(), x[0].numpy(), cp, valid=np.ones_like(cp, bool))
m = (cp > 0.5).astype(np.uint8); depth = cv2.distanceTransform(m, cv2.DIST_L2, 5) if m.max() else np.zeros_like(cp)
conf = np.where(m > 0, np.where(depth > 128, 2, 1), 0)
yy = y[0].numpy(); ps = lambda a: float(10 * np.log10(1 / np.mean((np.clip(a, 0, 1) - yy) ** 2)))
info = {"tile": i, "psnr_input": ps(x[0].numpy()), "psnr_stage1": ps(st1[0].numpy()), "psnr_dehaze": ps(hz[0].numpy()), "psnr_level": ps(lv),
        "trust_pct": [round(float((conf == k).mean()) * 100) for k in range(3)], "kappa_gt05": float(m.mean())}
print(info)
lh = stretch_from(yy)
def save(a, name): Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).save(f"{OUT}/{name}.png")
save(fcc(x[0].numpy(), lh), "st_cloudy"); save(fcc(st1[0].numpy(), lh), "st_stage1"); save(fcc(hz[0].numpy(), lh), "st_dehaze")
save(fcc(lv, lh), "st_level"); save(fcc(yy, lh), "st_clear"); save(np.repeat(cp[..., None], 3, 2), "st_mask")
col = np.array([[0.86, 0.91, 0.98], [0.79, 0.66, 0.95], [0.95, 0.63, 0.63]]); save(col[conf], "st_trust")
s0 = sar[0, 0].numpy(); lo, hi = np.percentile(s0, [1, 99]); save(np.repeat(((s0 - lo) / (hi - lo))[..., None], 3, 2), "tr_sar")
d0 = dem[0, 0].numpy(); lo, hi = np.percentile(d0, [1, 99]); save(plt.cm.terrain(np.clip((d0 - lo) / (hi - lo + 1e-6), 0, 1) * 0.85)[..., :3], "tr_dem")
json.dump(info, open(f"{OUT}/info.json", "w"))
