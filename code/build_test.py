"""Build the fixed Akash-LISS4-CR exact-GT TEST set from pairs whose clear and cloudy
acquisitions never appear in the curated training split (target-disjoint), 64 tiles per pair.

Tiles: 12 clean pairs of the curated validation split (local shards) + clean pool pairs (tile
bytes fetched by HTTP range from the archive). Each tile gets one real transplanted cloud from the
Chhaya bank with the archive's own R34ExactGT code; regimes rotate thin / ordinary / opaque.
Outputs fixed arrays + per-tile metadata so every method is scored on identical inputs."""
import os, sys, json, re, ast, collections
import numpy as np, requests
from huggingface_hub import hf_hub_url, snapshot_download

HERE = os.path.dirname(os.path.abspath(__file__)); H = os.path.join(HERE, "hfdl")
REPO = "khamirdesai/Akash-LISS4-CR-archive"
sys.path.insert(0, os.path.join(H, "05_isro_experiments/experiments"))
os.environ["LISS4_SAR_STORE"] = os.path.join(H, "04_models_and_runs/r34/sar_store")
os.environ["LISS4_DEM_STORE"] = os.path.join(H, "03_liss4_dem/dem_store")
import liss4_chhaya as CH
CH.CL, CH.CA, CH.CS = [os.path.join(H, f"03_liss4_dem/cache/chhaya_{c}.npy") for c in "LAS"]
import r34_data as RD, liss4_data as LD

PER_PAIR, TILE = 64, 3 * 256 * 256 * 2
OUT = os.path.join(HERE, "testset"); os.makedirs(OUT, exist_ok=True)
P = lambda n: re.search(r'(P\d+_R\d+_D[A-F])__(\d{2}[A-Z]{3}\d{4})_vs_(\d{2}[A-Z]{3}\d{4})', n).groups()
CITY = {"P111_R55_DC": "Agartala", "P112_R55_DC": "Aizawl", "P112_R52_DC": "Itanagar", "P110_R54_DB": "Shillong"}

# training locations, for the unseen-location flag
tr_loc = set()
for f in __import__("glob").glob(os.path.join(H, "04_models_and_runs/r34/patches_v3/pairs_train/*meta.json")):
    tr_loc |= {P(n)[0] for n in set(json.load(open(f)))}

# ---------------------------------------------------------------- candidate tiles per pair
cand = collections.defaultdict(list)          # pair -> [(source, shard, idx)]
cs = json.load(open(os.path.join(HERE, "clean_set.json")))
V3 = os.path.join(H, "04_models_and_runs/r34/patches_v3/pairs_val")
for s in cs["shards"]:
    for k, n in enumerate(json.load(open(os.path.join(V3, f"{s}_meta.json")))):
        if n in set(cs["clean"]):
            cand[n].append(("v3", os.path.join(V3, s), k))
pc = json.load(open(os.path.join(HERE, "pool_clean.json")))
for s in pc["shards"]:
    for k, n in enumerate(json.load(open(os.path.join(H, s + "_meta.json")))):
        if n in pc["pool_clean"]:
            cand[n].append(("pool", s, k))
print(f"pairs {len(cand)} | candidate tiles {sum(map(len, cand.values()))}", flush=True)

# radar / DEM stores for every pair (per-pair arrays)
names = sorted({n.split('/')[-1] for n in cand})
snapshot_download(REPO, repo_type="dataset", local_dir=H, max_workers=8,
                  allow_patterns=[f"04_models_and_runs/r34/sar_store/*{x}*" for x in names] +
                                 [f"03_liss4_dem/dem_store/*{x}*" for x in names])

_small = {}
def small(src, shard, f):
    key = (shard, f)
    if key not in _small:
        if src == "v3":
            _small[key] = np.load(f"{shard}_{f}.npy")
        else:
            p = snapshot_download(REPO, repo_type="dataset", local_dir=H, allow_patterns=[f"{shard}_{f}.npy"])
            _small[key] = np.load(os.path.join(H, f"{shard}_{f}.npy"))
    return _small[key]

def clear_tile(src, shard, k):
    if src == "v3":
        return np.load(f"{shard}_clear.npy", mmap_mode="r")[k]
    u = hf_hub_url(REPO, shard + "_clear.npy", repo_type="dataset")
    off = 128 + k * TILE
    r = requests.get(u, headers={"Range": f"bytes={off}-{off + TILE - 1}"}, timeout=120)
    assert r.status_code == 206 and len(r.content) == TILE, (r.status_code, len(r.content))
    return np.frombuffer(r.content, "<u2").reshape(3, 256, 256)

def qc(u16):
    R = LD.refl(u16)
    nodata = (u16.min(0) == 0).mean()
    bright = (R.mean(0) > 0.5).mean()
    return nodata < 0.01 and bright < 0.02

# ---------------------------------------------------------------- select + transplant
REG = [("thin", dict(thin_frac=1.0)), ("ordinary", dict()), ("opaque", dict(opaque_frac=1.0, opaque_hard=0.5))]
class Base:
    def __init__(self): self.rows, self.store = [], {}
    def _get(self, j, f): return self.store[j][f]
base = Base()
gens = {r: RD.R34ExactGT(base, n=1, seed=2026, **kw) for r, kw in REG}
X, Y, M, S, D, meta = [], [], [], [], [], []
for pi, pair in enumerate(sorted(cand)):
    c = cand[pair]
    order = np.unique(np.linspace(0, len(c) - 1, min(len(c), 4 * PER_PAIR)).round().astype(int))
    got = 0
    for oi in order:
        if got >= PER_PAIR: break
        src, shard, k = c[oi]
        u16 = np.asarray(clear_tile(src, shard, k))
        if not qc(u16): continue
        j = len(meta)
        base.store[j] = {"clear": u16, "sid": small(src, shard, "sid")[k], "yx": small(src, shard, "yx")[k]}
        base.rows = list(range(j + 1))
        regime = REG[j % 3][0]
        g = gens[regime]; g.idx = [j]; g.seed = 2026 + j   # per-tile deterministic cloud
        b = g[0]
        X.append(b["cloudy"].numpy().astype(np.float16)); Y.append(b["target"].numpy().astype(np.float16))
        M.append(b["cmask"].numpy()[0].astype(np.float16))
        D.append(b["sar"].numpy()[4:6].astype(np.float16)); S.append(b["sar"].numpy()[6:8].astype(np.float16))
        loc = P(pair)[0]
        meta.append({"i": j, "pair": pair, "location": loc, "tier": pair.split('/')[1],
                     "regime": regime, "source": src, "unseen_location": loc not in tr_loc,
                     "city": CITY.get(loc, ""), "shard": os.path.basename(shard), "tile": int(k)})
        del base.store[j]["clear"]
        got += 1
    print(f"  [{pi+1}/{len(cand)}] {pair}: {got} tiles", flush=True)

for nm, arr in (("cloudy", X), ("target", Y), ("cloudmask", M), ("sar", S), ("dem", D)):
    np.save(os.path.join(OUT, f"{nm}.npy"), np.stack(arr))
json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), indent=0)
print(f"test set: {len(meta)} tiles | regimes {collections.Counter(m['regime'] for m in meta)} "
      f"| unseen-location {sum(m['unseen_location'] for m in meta)} | tiers {collections.Counter(m['tier'] for m in meta)}")
