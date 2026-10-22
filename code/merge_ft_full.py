"""bench_ft/<m>.json (fixed 1,024-tile subset) + bench_ft/<m>.comp.json (the other 1,984) -> bench/<m>.json (all 3,008)."""
import glob, json, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
for f in sorted(glob.glob("bench_ft/*_(LISS-IV_ft).json")):
    c = f[:-5] + ".comp.json"; o = os.path.join("bench", os.path.basename(f))
    if not os.path.exists(c): print("no complement yet:", f); continue
    a, b = json.load(open(f)), json.load(open(c)); rows = sorted(a["rows"] + b["rows"], key=lambda r: r["i"])
    assert len({r["i"] for r in rows}) == len(rows) == 3008, (f, len(rows))
    json.dump({"method": a["method"], "n": len(rows), "sec": a["sec"] + b["sec"], "rows": rows}, open(o, "w")); print("full:", o)
