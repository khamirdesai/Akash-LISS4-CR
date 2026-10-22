"""Accuracy of the maps the deployed cascade emits, on the fixed benchmark (true cloud known).
(1) cloud map: the deployed spectral detector vs the reference opacity, pixel precision/recall/IoU
    per regime, at the deployed threshold (0.5), against alpha>0.5 (cloud) and alpha>0.1 (incl. veil).
(2) trust map: run the release exactly as deployed (gate and trust classes from the DETECTOR, not the
    reference), then report the error of the output per trust class against the exact target."""
import os, sys, json, numpy as np, torch, cv2
src = open("benchmark.py").read().split("def metrics")[0]
sys.argv = ["benchmark.py", "--methods", "all", "--threads", os.environ.get("THREADS", "2"), "--n", os.environ.get("N", "1024")]
globals()["__file__"] = os.path.abspath("benchmark.py"); exec(compile(src, "benchmark.py", "exec"), globals())
import liss4_realfix24 as RF24
net = FT.build_stage_a(os.path.join(H, CK["R44 (shipped)"]), aux_ch=8, ffc_blocks=6, device="cpu").eval()
regs = ("thin", "ordinary", "opaque"); D = {r: {k: np.zeros(3) for k in ("a50", "a10")} for r in regs}
E = {r: {c: [0.0, 0.0, 0.0] for c in ("observed", "reconstructed", "extrapolated")} for r in regs + ("all",)}  # [sse_out, sse_floor, npix]
for i in idx:
    x = np.asarray(X[i], np.float32); y = np.asarray(Y[i], np.float32); al = np.asarray(M[i], np.float32); reg = META[i]["regime"]
    det = RF24.detector(x); pm = det > 0.5
    for k, thr in (("a50", 0.5), ("a10", 0.1)):
        gm = al > thr; D[reg][k] += [np.sum(pm & gm), np.sum(pm & ~gm), np.sum(~pm & gm)]
    xt = torch.from_numpy(x)[None]; cp = torch.from_numpy(det)[None, None]
    sar = torch.from_numpy(np.asarray(SAR[i], np.float32))[None]; dem = torch.from_numpy(np.asarray(DEM[i], np.float32))[None]
    aux = torch.cat([torch.zeros_like(xt[:, :1]).repeat(1, 4, 1, 1), dem, sar], 1)
    with torch.no_grad():
        out = R35.composite(R35.forward_padded(net, xt, aux, cp), xt, cp)[0].clamp(0, 1)[0].numpy()
    depth = cv2.distanceTransform(pm.astype(np.uint8), cv2.DIST_L2, 5) if pm.any() else np.zeros_like(det)
    conf = np.where(pm, np.where(depth > 128, 2, 1), 0)
    fl = y.mean((1, 2), keepdims=True)
    for c, name in enumerate(("observed", "reconstructed", "extrapolated")):
        mk = conf == c
        if not mk.any(): continue
        for r in (reg, "all"):
            E[r][name][0] += float(((out - y) ** 2)[:, mk].sum()); E[r][name][1] += float(((fl - y) ** 2)[:, mk].sum()); E[r][name][2] += 3 * int(mk.sum())
res = {"n_tiles": int(len(idx)), "detector": {}, "trust": {}}
for r in regs:
    for k in ("a50", "a10"):
        tp, fp, fn = D[r][k]; res["detector"][f"{r}/{k}"] = {"precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1), "iou": tp / max(tp + fp + fn, 1)}
tot = {k: sum(D[r][k] for r in regs) for k in ("a50", "a10")}
for k in ("a50", "a10"):
    tp, fp, fn = tot[k]; res["detector"][f"all/{k}"] = {"precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1), "iou": tp / max(tp + fp + fn, 1)}
for r, d in E.items():
    for c, (so, sf, n) in d.items():
        if n: res["trust"][f"{r}/{c}"] = {"psnr_out": 10 * np.log10(n / max(so, 1e-12)), "psnr_floor": 10 * np.log10(n / max(sf, 1e-12)), "pixel_share": n}
for r in list(E):
    tot_n = sum(v["pixel_share"] for kk, v in res["trust"].items() if kk.startswith(r + "/"))
    for kk, v in res["trust"].items():
        if kk.startswith(r + "/"): v["pixel_share"] = v["pixel_share"] / tot_n
json.dump(res, open("map_eval.json", "w"), indent=1); print(json.dumps(res, indent=1))
