"""Every bootstrap interval the paper prints, recomputed with rb_numbers.py's procedure (2,000 resamples of test pairs,
seed 0 per interval), once grouping tiles by the archive's pair name (47 entries, as before) and once by the distinct
pair (location + both dates; 46 pairs). usage: python3 -I ci_distinct.py <scratchpad>"""
import json, re, sys
import numpy as np
S = sys.argv[1]
meta = json.load(open(f"{S}/release/akash-liss4-cr/test/meta.json"))
RX = re.compile(r'(P\d+_R\d+_D[A-F])__(\d{2}[A-Z]{3}\d{4})_vs_(\d{2}[A-Z]{3}\d{4})')
GROUP = {"name": lambda i: meta[i]["pair"], "distinct": lambda i: "|".join(RX.search(meta[i]["pair"]).groups())}
rows = lambda p: {r["i"]: r for r in json.load(open(f"{S}/{p}"))["rows"]}
def boot(A, Bm, ids, g, k="psnr", B=2000):
    byp = {}
    for i in ids:
        if i in A and i in Bm: byp.setdefault(GROUP[g](i), []).append(A[i][k] - Bm[i][k])
    P = list(byp); v = np.concatenate([byp[p] for p in P]); r_ = np.random.default_rng(0)
    bs = [np.concatenate([byp[P[j]] for j in r_.choice(len(P), len(P))]).mean() for _ in range(B)]
    return len(P), round(float(v.mean()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)
ALL = list(range(len(meta))); reg = {r: [i for i in ALL if meta[i]["regime"] == r] for r in ("thin", "ordinary", "opaque")}
s512 = sorted(np.unique(np.linspace(0, len(meta) - 1, 512).round().astype(int)).tolist())
F = rows("bench/Mean-colour_floor.json"); R = rows("bench/R44_(shipped).json")
FN = rows("bench/FusionNet_(LISS-IV_ft).json"); UN = rows("bench/UnCRtainTS_(LISS-IV_ft).json")
AB = {k: rows(f"bench_sub/{k}.json") for k in ("R44_no_radar", "R44_no_DEM", "R44_no_radar,_no_DEM")}
Q = {"release-floor all": (R, F, ALL), "release-floor thin": (R, F, reg["thin"]), "release-floor ordinary": (R, F, reg["ordinary"]),
     "release-floor opaque": (R, F, reg["opaque"]), "FusionNet ft - UnCRtainTS ft": (FN, UN, ALL), "release - FusionNet ft": (R, FN, ALL)}
for k, Z in AB.items():
    zi = {s512[j]: r for j, r in enumerate(sorted(Z.values(), key=lambda r: r["i"]))} if max(Z) < 600 else Z
    Q[f"release - {k} (512)"] = (R, zi, s512)
out = {}
for name, (A, Bm, ids) in Q.items():
    out[name] = {g: boot(A, Bm, ids, g) for g in GROUP}
    a, b = out[name]["name"], out[name]["distinct"]
    print(f"{name:34s} 47-name n={a[0]:2d} {a[1]:+.2f} [{a[2]:+.2f},{a[3]:+.2f}]   distinct n={b[0]:2d} {b[1]:+.2f} [{b[2]:+.2f},{b[3]:+.2f}]")
json.dump(out, open(f"{S}/ci_distinct.json", "w"), indent=1)
