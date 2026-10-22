"""Pixel-level check of repeated tiles: range-read the same tile from both places it is stored and compare bytes.
usage: python3 -I pixcheck.py <scratchpad> <set: v3|pool> <n samples> <seed>"""
import json, re, sys, random, subprocess, collections, hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
S, SET, N, SEED = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
URL = "https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/resolve/main/"
RX = re.compile(r'(P\d+_R\d+_D[A-F])__(\d{2}[A-Z]{3}\d{4})_vs_(\d{2}[A-Z]{3}\d{4})')
lst, dl = (f"{S}/yxdl3/list.txt", f"{S}/yxdl3") if SET == "v3" else (f"{S}/yxdl/list.txt", f"{S}/yxdl")
loc = collections.defaultdict(list)
for i, p in enumerate(open(lst).read().split(), 1):
    pre = p[:-len("_yx.npy")]; meta = json.load(open(f"{S}/hfdl/{pre}_meta.json")); yx = np.load(f"{dl}/{i}.npy")
    for t, (nm, (y, x)) in enumerate(zip(meta, yx.tolist())): loc[RX.search(nm).groups() + (y, x)].append((pre, t))
rep = [k for k, v in loc.items() if len(v) > 1]
if SET == "pool":   # keep only repeats whose two shards are different files (shard-identical repeats are trivially equal)
    tr = json.load(open(f"{S}/tree17/tree.json"))
    def walk(n):
        if n.get("type") == "file": yield n
        for c in n.get("children", []) or []: yield from walk(c)
    oid = {f["path"]: f["oid"] for f in walk(tr) if f["path"].endswith("_cloudy.npy")}
    rep = [k for k in rep if oid[loc[k][0][0] + "_cloudy.npy"] != oid[loc[k][1][0] + "_cloudy.npy"]]
rng = random.Random(SEED); sample = rng.sample(rep, min(N, len(rep)))
# controls: two different tiles of the same pair (should differ)
singles = [k for k, v in loc.items() if len(v) == 1]; bypair = collections.defaultdict(list)
for k in singles: bypair[k[:3]].append(k)
ctrl = [tuple(rng.sample(v, 2)) for v in rng.sample([v for v in bypair.values() if len(v) > 1], min(10, len(bypair)))]
H, TB = 128, 3 * 256 * 256 * 2
def read(pre, t, kind):
    nb = TB if kind in ("cloudy", "clear") else 256 * 256 * 2
    a = H + t * nb
    r = subprocess.run(["curl", "-sSL", "--retry", "4", "-m", "180", "-r", f"{a}-{a + nb - 1}", URL + f"{pre}_{kind}.npy"], capture_output=True)
    assert len(r.stdout) == nb, (pre, t, kind, len(r.stdout)); return hashlib.sha256(r.stdout).hexdigest()
jobs = []
for k in sample:
    (p1, t1), (p2, t2) = loc[k][:2]
    for kind in ("cloudy", "clear", "alpha"): jobs.append(("rep", k, kind, (p1, t1), (p2, t2)))
for a, b in ctrl:
    for kind in ("cloudy", "clear"): jobs.append(("ctrl", (a, b), kind, loc[a][0], loc[b][0]))
def run(j):
    typ, k, kind, A, B = j; return typ, kind, read(*A, kind) == read(*B, kind), A[0].split("/")[1:3] + B[0].split("/")[1:3]
with ThreadPoolExecutor(8) as ex: res = list(ex.map(run, jobs))
c = collections.Counter((typ, kind, same) for typ, kind, same, _ in res)
print(f"{SET}: {len(rep):,} repeated tile keys; sampled {len(sample)} repeats and {len(ctrl)} control pairs")
for k in sorted(c): print("  ", k, c[k])
json.dump({"set": SET, "repeated_keys": len(rep), "sampled": len(sample), "controls": len(ctrl), "seed": SEED,
           "result": {"|".join(map(str, k)): v for k, v in c.items()}}, open(f"{S}/pixcheck_{SET}.json", "w"), indent=1)
