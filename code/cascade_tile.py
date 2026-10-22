import os, sys, json, numpy as np, torch, cv2
sys.path.insert(0, "hfdl/05_isro_experiments/experiments"); sys.path.insert(0, ".")
import liss4_hazecg as HZ2, r35_core as R35
from fcc import fcc, stretch_from
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
i = int(sys.argv[1]); OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
d = np.load(f"sel/t{i}.npz"); x = d["cloudy"]; y = d["target"]; cp = d["mask"].astype(np.float32); st1 = d["R44 (shipped)"]
dn = HZ2.DehazeNet2(base=48).eval()
dn.load_state_dict(torch.load("hfdl/05_isro_experiments/experiments/MODELS/stage2_dehaze_cloudguided.pt", map_location="cpu", weights_only=True))
with torch.no_grad():
    hz = dn(torch.from_numpy(st1[None]).float(), torch.from_numpy(cp[None, None]).float())[0][0].numpy()
lv = R35.level_match(hz.copy(), x, cp, valid=np.ones_like(cp, bool))
m = (cp > 0.5).astype(np.uint8); depth = cv2.distanceTransform(m, cv2.DIST_L2, 5) if m.max() else np.zeros_like(cp)
conf = np.where(m > 0, np.where(depth > 128, 2, 1), 0)
ps = lambda a: 10 * np.log10(1 / np.mean((np.clip(a, 0, 1) - y) ** 2))
print("PSNR stage1 %.2f dehaze %.2f level %.2f" % (ps(st1), ps(hz), ps(lv)), "trust", [round(float((conf == k).mean()) * 100) for k in range(3)])
lh = stretch_from(y)
def save(a, name): Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).save(f"{OUT}/{name}.png")
save(fcc(x, lh), "st_cloudy"); save(fcc(st1, lh), "st_stage1"); save(fcc(hz, lh), "st_dehaze"); save(fcc(lv, lh), "st_level")
save(fcc(y, lh), "st_clear"); save(np.repeat(cp[..., None], 3, 2), "st_mask")
col = np.array([[0.86, 0.91, 0.98], [0.79, 0.66, 0.95], [0.95, 0.63, 0.63]]); save(col[conf], "st_trust")
sar = d["sar"][0]; lo, hi = np.percentile(sar, [1, 99]); save(np.repeat(((sar - lo) / (hi - lo))[..., None], 3, 2), "tr_sar")
dem = d["dem"][0]; lo, hi = np.percentile(dem, [1, 99]); save(plt.cm.terrain(np.clip((dem - lo) / (hi - lo + 1e-6), 0, 1) * 0.85)[..., :3], "tr_dem")
json.dump({"tile": i, "trust": [float((conf == k).mean()) for k in range(3)], "psnr": [float(ps(st1)), float(ps(hz)), float(ps(lv))]}, open(f"{OUT}/info.json", "w"))
