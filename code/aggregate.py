"""Aggregate per-tile benchmark JSONs: overall, by regime, by cloud class, unseen location;
pair-level bootstrap CI for differences vs a reference method."""
import json, glob, os, sys, numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else "bench"
meta = json.load(open("release/akash-liss4-cr/test/meta.json"))
K = ("psnr", "psnr_cloud", "psnr_clear", "ssim", "sam", "sam_cloud", "ndvi_cloud", "detail")
res = {}
for f in sorted(glob.glob(f"{D}/*.json")):
    j = json.load(open(f)); rows = {r["i"]: r for r in j["rows"]}
    res[j["method"]] = rows
def agg(rows, sel):
    R = [rows[i] for i in sel if i in rows]
    return {k: float(np.nanmean([r.get(k, np.nan) for r in R])) for k in K} | {"n": len(R)}
groups = {"all": lambda m: True}
for reg in ("thin", "ordinary", "opaque"): groups[reg] = (lambda reg: lambda m: m["regime"] == reg)(reg)
for cc in ("heavy", "moderate"): groups[cc] = (lambda cc: lambda m: m["cloud_class"] == cc)(cc)
groups["unseen"] = lambda m: m["unseen_location"]; groups["seen"] = lambda m: not m["unseen_location"]
groups["opaque_full"] = None
out = {}
for name, rows in res.items():
    ids = sorted(rows)
    out[name] = {g: agg(rows, [i for i in ids if fn(meta[i])]) for g, fn in groups.items() if fn}
# pair bootstrap of cPSNR difference vs floor and vs ref
pairs = sorted({m["pair"] for m in meta}); rng = np.random.default_rng(0)
def boot(a, b, key="psnr", reg=None, B=2000):
    common = sorted(set(res[a]) & set(res[b]))
    byp = {}
    for i in common:
        if reg and meta[i]["regime"] != reg: continue
        d = res[a][i].get(key, np.nan) - res[b][i].get(key, np.nan)
        if np.isfinite(d): byp.setdefault(meta[i]["pair"], []).append(d)
    P = list(byp); means = []; r_ = np.random.default_rng(0)        # per-interval seed: independent of call order
    for _ in range(B):
        s = r_.choice(len(P), len(P)); v = np.concatenate([byp[P[k]] for k in s]); means.append(v.mean())
    allv = np.concatenate(list(byp.values()))
    return {"mean": float(allv.mean()), "lo": float(np.percentile(means, 2.5)), "hi": float(np.percentile(means, 97.5)),
            "win": float((allv > 0).mean()), "n": int(len(allv))}
out["_boot"] = {}
if "Mean-colour floor" in res:
    for n in res:
        if n == "Mean-colour floor": continue
        for reg in (None, "thin", "ordinary", "opaque"):
            out["_boot"][f"{n} - floor [{reg or 'all'}]"] = boot(n, "Mean-colour floor", reg=reg)
json.dump(out, open(f"{D}_summary.json", "w"), indent=1)
hdr = f"{'method':30s} {'PSNR':>6} {'cPSNR':>6} {'SSIM':>6} {'SAM':>5} {'NDVI':>6} {'det':>5} | PSNR thin ord opq | unseen PSNR"
print(hdr)
for n, g in out.items():
    if n.startswith("_"): continue
    a = g["all"]
    print(f"{n:30s} {a['psnr']:6.2f} {a['psnr_cloud']:6.2f} {a['ssim']:6.3f} {a['sam']:5.2f} {a['ndvi_cloud']:6.3f} {a['detail']:5.3f} | "
          f"{g['thin']['psnr']:6.2f} {g['ordinary']['psnr']:6.2f} {g['opaque']['psnr']:6.2f} | {g['unseen']['psnr']:6.2f} n={a['n']}")
