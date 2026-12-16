"""Precompute every state of the live demo with the released code, for the free static replay.

Imports app.py (the tested Gradio demo) for its models and helpers, so the numbers and images are exactly
what the live demo produces. Writes replay/{bench,scenes}/... and replay/data.json.
"""
import itertools
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "space"))
os.chdir(os.path.join(HERE, "..", "space"))
import app as A                                                            # noqa: E402
import liss4_min as M                                                      # noqa: E402

OUT = os.path.join(HERE, "replay")
os.makedirs(os.path.join(OUT, "bench"), exist_ok=True)
os.makedirs(os.path.join(OUT, "scenes"), exist_ok=True)
torch.set_num_threads(os.cpu_count())


def save(path, rgb, q=92):
    ext = os.path.splitext(path)[1]
    params = [cv2.IMWRITE_JPEG_QUALITY, q] if ext == ".jpg" else [cv2.IMWRITE_WEBP_QUALITY, q] if ext == ".webp" else []
    cv2.imwrite(path, cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR), params)


data = {"bench": [], "scenes": [], "generated": time.strftime("%Y-%m-%d"),
        "models": "khamirdesai/Akash-LISS4-CR-models: release/stage1_fusionnet_R44 + release/stage2_dehazenet2",
        "torch": torch.__version__}

# ------------------------------------------------------------------ benchmark tiles
S = A.S
for m in A.BENCH:
    i = m["tile_index"]
    d = np.load(os.path.join(A.EX, f"bench_{i}.npz"))
    T = lambda k: torch.from_numpy(np.ascontiguousarray(d[k], np.float32))[None]   # noqa: E731
    x, sar0, dem0, y = T("cloudy"), T("radar"), T("terrain"), T("target")
    cm = T("cloud_opacity")[:, None]
    lohi = A.stretch_from(d["target"])
    pre = f"bench/{i}_"
    save(os.path.join(OUT, pre + "cloudy.png"), A.to_rgb(d["cloudy"], lohi))
    save(os.path.join(OUT, pre + "truth.png"), A.to_rgb(d["target"], lohi))
    save(os.path.join(OUT, pre + "alpha.png"), A.gray(d["cloud_opacity"], 0, 1))
    save(os.path.join(OUT, pre + "radar.png"), A.gray(d["radar"][0]))
    save(os.path.join(OUT, pre + "hillshade.png"), A.gray(d["terrain"][1]))
    thumb = A.bench_thumbs()[A.BENCH.index(m)][0]
    save(os.path.join(OUT, pre + "thumb.jpg"), thumb, 90)
    floor = y.mean((2, 3), keepdim=True).expand_as(y)
    entry = dict(m, floor_psnr=round(S.psnr(floor, y).item(), 4), input_psnr=round(S.psnr(x, y).item(), 4), runs={})
    for use_r, use_t in itertools.product([1, 0], [1, 0]):
        sar = sar0 if use_r else torch.zeros_like(sar0)
        dem = dem0 if use_t else torch.zeros_like(dem0)
        with torch.no_grad():
            pred = A.AC.reconstruct(A.STAGE1, x, sar, dem, cm)
        key = f"r{use_r}t{use_t}"
        cps = S.psnr_masked(pred, y, cm).item()
        entry["runs"][key] = dict(psnr=round(S.psnr(pred, y).item(), 4),
                                  psnr_cloud=round(cps, 4) if np.isfinite(cps) else None,
                                  ssim=round(S.ssim(pred, y).item(), 5), sam=round(S.sam_deg(pred, y).item(), 4))
        save(os.path.join(OUT, pre + f"{key}_pred.png"), A.to_rgb(pred[0].numpy(), lohi))
        err = np.abs(pred[0].numpy() - d["target"]).mean(0)
        save(os.path.join(OUT, pre + f"{key}_err.png"), A.gray(err, 0, 0.08, cmap=cv2.COLORMAP_INFERNO))
    print(i, m["regime"], {k: v["psnr"] for k, v in entry["runs"].items()}, "paper", m["paper_psnr"], flush=True)
    data["bench"].append(entry)

# ------------------------------------------------------------------ real scenes
for s in A.SCENES:
    p = os.path.join(A.EX, "scenes", s["file"])
    u16, prof = M.read_scene(p)
    r = M.refl(u16)
    cp = M.cloud_prob(r)
    t0 = time.time()
    with torch.no_grad():
        s1 = M.predict_scene(A.STAGE1, r, cp, tile=448, overlap=168, batch=4, device="cpu", dilate=9)
    t_s1 = time.time() - t0
    cl = (cp > 0.5).astype(np.uint8)
    dist = cv2.distanceTransform(cl, cv2.DIST_L2, 5)
    trust = np.where(cl == 0, 0, np.where(dist > A.TRUST_RELIABLE_PX, 2, 1)).astype(np.uint8)
    lohi = A.stretch_from(r, cp < 0.2)
    stem = os.path.splitext(s["file"])[0]
    pre = f"scenes/{stem}_"
    save(os.path.join(OUT, pre + "before.jpg"), A.to_rgb(r, lohi))
    save(os.path.join(OUT, pre + "cloud.jpg"), A.gray(cp, 0, 1))
    save(os.path.join(OUT, pre + "stage1.jpg"), A.to_rgb(s1, lohi))
    entry = dict(s, cloud_fraction=round(float(cl.mean()), 4), reconstructed=round(float((trust == 1).mean()), 4),
                 extrapolated=round(float((trust == 2).mean()), 4), seconds_stage1=round(t_s1, 1), runs={})
    with torch.no_grad():
        dh = M.apply_dehaze(A.STAGE2, s1, cp=cp, device="cpu")
    for use_d, use_l in itertools.product([1, 0], [1, 0]):
        out = dh if use_d else s1
        if use_l:
            out = M.level_match(out, cp)
        key = f"d{use_d}l{use_l}"
        after = A.to_rgb(out, lohi)
        save(os.path.join(OUT, pre + f"{key}_after.jpg"), after)
        entry["runs"][key] = dict(ndvi=round(M.ndvi(out), 4), fill_ground=round(float(M.fill_ratio(out, cp)), 3))
        if key == "d1l1":
            ov = after.astype(np.float32) * 0.55
            ov[trust == 1] = ov[trust == 1] * 0.35 + A.INK_RECON * 0.65
            ov[trust == 2] = ov[trust == 2] * 0.35 + A.INK_EXTRA * 0.65
            save(os.path.join(OUT, pre + "trust.jpg"), ov.clip(0, 255).astype(np.uint8))
            M.write_geotiff(os.path.join(OUT, pre + "cloudfree.tif"), out, u16, prof)
            import rasterio
            tp = dict(driver="GTiff", height=trust.shape[0], width=trust.shape[1], count=1, dtype="uint8", compress="deflate",
                      crs=prof["crs"], transform=prof["transform"])
            with rasterio.open(os.path.join(OUT, pre + "trustmap.tif"), "w", **tp) as ds:
                ds.write(trust[None])
                ds.update_tags(VALUES="0 observed, 1 reconstructed (<=128 px from clear ground), 2 extrapolated (>128 px)")
    print(s["title"], entry["cloud_fraction"], entry["reconstructed"], entry["extrapolated"], f"{t_s1:.0f}s", flush=True)
    data["scenes"].append(entry)

json.dump(data, open(os.path.join(OUT, "data.json"), "w"), indent=1)
print("done")
