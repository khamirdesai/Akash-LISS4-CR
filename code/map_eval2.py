"""Trust-map accuracy, two ways, on the fixed 512-tile strided benchmark subset (true cloud known).
(P) benchmark protocol: the release gated by the REFERENCE mask (as in Table 2); trust classes from
    the reference mask. Tells whether the trust levels order the error of the fill itself.
(D) deployed, blind mode with predict_zip's defaults: cloud map = RF24 detector, radar bil9-despeckled,
    stage 1 -> cloud-guided dehazer (atmosphere from the tile) -> level match; trust classes from the
    detector, exactly as the product writes them. Tells what a user of the deployed output gets.
Per class: pooled PSNR of the output and of the mean-colour floor over the class's pixels, and the
per-tile share of the class. Per tile (D): PSNR after each stage."""
import os, sys, json, numpy as np, torch, cv2
src = open("benchmark.py").read().split("def metrics")[0]
sys.argv = ["benchmark.py", "--methods", "all", "--threads", os.environ.get("THREADS", "1"), "--n", os.environ.get("N", "512")]
globals()["__file__"] = os.path.abspath("benchmark.py"); exec(compile(src, "benchmark.py", "exec"), globals())
import liss4_realfix24 as RF24, liss4_hazecg as HZ2, r34_data as RD
net = FT.build_stage_a(os.path.join(H, CK["R44 (shipped)"]), aux_ch=8, ffc_blocks=6, device="cpu").eval()
dn = HZ2.DehazeNet2(base=48).eval()
dn.load_state_dict(torch.load(os.path.join(H, "05_isro_experiments/experiments/MODELS/stage2_dehaze_cloudguided.pt"), map_location="cpu", weights_only=True))
regs = ("thin", "ordinary", "opaque"); CL = ("observed", "reconstructed", "extrapolated")
E = {m: {r: {c: [0.0, 0.0, 0] for c in CL} for r in regs + ("all",)} for m in ("P", "D")}   # [sse_out, sse_floor, n]
rows = []
def classes(cp):
    m = (cp > 0.5).astype(np.uint8)
    depth = cv2.distanceTransform(m, cv2.DIST_L2, 5) if m.max() else np.zeros(cp.shape, np.float32)
    return np.where(m > 0, np.where(depth > 128, 2, 1), 0)
def acc(mode, reg, conf, out, y, fl):
    for c, name in enumerate(CL):
        mk = conf == c
        if not mk.any(): continue
        so = float(((out - y) ** 2)[:, mk].sum()); sf = float(((fl - y) ** 2)[:, mk].sum()); n = 3 * int(mk.sum())
        for r in (reg, "all"):
            e = E[mode][r][name]; e[0] += so; e[1] += sf; e[2] += n
def hp(a, sigma=3.0):
    g = np.ascontiguousarray(a.mean(0), np.float32); return g - cv2.GaussianBlur(g, (0, 0), sigma)
def corr(a, b, m):
    u, v = a[m], b[m]
    if u.size < 500: return float("nan")
    u = u - u.mean(); v = v - v.mean(); d = float(np.sqrt((u * u).sum() * (v * v).sum()))
    return float((u * v).sum() / d) if d > 1e-12 else float("nan")
def deep(cp, d=32):
    m = (cp > 0.5).astype(np.uint8)
    return (cv2.distanceTransform(m, cv2.DIST_L2, 5) > d) if m.max() else np.zeros(cp.shape, bool)
ps = lambda a, y: float(10 * np.log10(1.0 / max(float(np.mean((np.clip(a, 0, 1) - y) ** 2)), 1e-12)))
with torch.no_grad():
    for i in idx:
        x = np.asarray(X[i], np.float32); y = np.asarray(Y[i], np.float32); al = np.asarray(M[i], np.float32)
        reg = META[i]["regime"]; fl = y.mean((1, 2), keepdims=True)
        xt = torch.from_numpy(x)[None]; dem = torch.from_numpy(np.asarray(DEM[i], np.float32))[None]
        sar_raw = np.asarray(SAR[i], np.float32)
        # (P) protocol
        cpR = torch.from_numpy(al)[None, None]
        auxR = torch.cat([torch.zeros_like(xt[:, :1]).repeat(1, 4, 1, 1), dem, torch.from_numpy(sar_raw)[None]], 1)
        outP = R35.composite(R35.forward_padded(net, xt, auxR, cpR), xt, cpR)[0].clamp(0, 1)[0].numpy()
        acc("P", reg, classes(al), outP, y, fl)
        # (D) deployed, blind
        det = np.asarray(RF24.detector(x), np.float32); cpD = torch.from_numpy(det)[None, None]
        sar_d = RD.despeckle_sar(sar_raw, "bil9") if np.abs(sar_raw).max() > 0 else sar_raw
        auxD = torch.cat([torch.zeros_like(xt[:, :1]).repeat(1, 4, 1, 1), dem, torch.from_numpy(np.asarray(sar_d, np.float32))[None]], 1)
        st1 = R35.composite(R35.forward_padded(net, xt, auxD, cpD), xt, cpD)[0].clamp(0, 1)
        _, _, _, A_, a_ = dn(st1, cpD)
        hz = dn(st1, cpD, A=A_, alpha=a_)[0].clamp(0, 1)[0].numpy()
        lv = np.clip(R35.level_match(hz.copy(), x, det, valid=np.ones(det.shape, bool)), 0, 1)
        confD = classes(det); acc("D", reg, confD, lv, y, fl)
        dm = deep(al); hs = hp(sar_raw); hsd = hp(np.asarray(sar_d, np.float32)); hy = hp(y)
        echo = {"deep_px": int(dm.sum()), "corr_fill_sar_P": corr(hp(outP), hs, dm), "corr_truth_sar": corr(hy, hs, dm),
                "corr_fill_sar_P_bil": corr(hp(outP), hsd, dm), "corr_fill_sar_D": corr(hp(lv), hsd, dm), "corr_truth_sar_D": corr(hy, hsd, dm)}
        if dm.sum() >= 500:
            echo["deep_psnr_P"] = float(10 * np.log10(1.0 / max(float(((outP - y) ** 2)[:, dm].mean()), 1e-12)))
            echo["deep_psnr_floor"] = float(10 * np.log10(1.0 / max(float(((fl - y) ** 2)[:, dm].mean()), 1e-12)))
            gy = np.abs(np.gradient(y.mean(0))).sum(0); go = np.abs(np.gradient(outP.mean(0))).sum(0)
            echo["deep_detail_P"] = float(go[dm].mean() / max(gy[dm].mean(), 1e-9))
        rows.append({**echo, "i": int(i), "regime": reg, "psnr_P": ps(outP, y), "psnr_st1": ps(st1[0].numpy(), y), "psnr_dehaze": ps(hz, y),
                     "psnr_level": ps(lv, y), "psnr_floor": ps(np.broadcast_to(fl, y.shape), y),
                     "share_D": [float((confD == k).mean()) for k in range(3)], "share_P": [float((classes(al) == k).mean()) for k in range(3)]})
        if len(rows) % 64 == 0: print(len(rows), "tiles", flush=True)
res = {"n_tiles": len(rows), "trust": {}, "deployed_psnr": {}}
for mode in ("P", "D"):
    for r, d in E[mode].items():
        tot = sum(v[2] for v in d.values())
        for c, (so, sf, n) in d.items():
            if n: res["trust"][f"{mode}/{r}/{c}"] = {"psnr_out": 10 * np.log10(n / max(so, 1e-12)), "psnr_floor": 10 * np.log10(n / max(sf, 1e-12)), "pixel_share": n / tot}
for r in regs + ("all",):
    rr = [q for q in rows if r == "all" or q["regime"] == r]
    res["deployed_psnr"][r] = {k: float(np.mean([q[k] for q in rr])) for k in ("psnr_P", "psnr_st1", "psnr_dehaze", "psnr_level", "psnr_floor")}
dr = [q for q in rows if q["deep_px"] >= 500]
res["echo"] = {"n_tiles": len(dr), **{k: float(np.nanmean([q.get(k, np.nan) for q in dr])) for k in
               ("corr_fill_sar_P", "corr_truth_sar", "corr_fill_sar_P_bil", "corr_fill_sar_D", "corr_truth_sar_D", "deep_psnr_P", "deep_psnr_floor", "deep_detail_P")}}
json.dump({**res, "rows": rows}, open("map_eval2.json", "w"), indent=1)
print(json.dumps(res, indent=1))
