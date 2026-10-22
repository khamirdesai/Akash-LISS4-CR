"""Training subset for an equal-budget LISS-IV adaptation of every SEN12MS-CR model: 12 curated
TRAIN pairs (6 heavy / 4 moderate / 2 light, distinct locations, largest first), ~170 QC'd clear
tiles each (no-data < 1%, residual bright cloud < 2%), plus their radar/terrain stores. No tile
from any validation or test pair is used."""
import os, sys, json, ast, time, numpy as np, requests
from huggingface_hub import hf_hub_url, hf_hub_download, snapshot_download
H = "hfdl"; REPO = "khamirdesai/Akash-LISS4-CR-archive"; TR = "04_models_and_runs/r34/patches_v3/pairs_train"
sys.path.insert(0, os.path.join(H, "05_isro_experiments/experiments")); import liss4_data as LD
train = json.load(open("release/akash-liss4-cr/splits/train.json"))
pick, used = [], set()
for cls, k in (("heavy", 6), ("moderate", 4), ("light", 2)):
    for p in sorted([p for p in train if p["cloud_class"] == cls], key=lambda p: -p["tiles"]):
        if p["location"] in used: continue
        pick.append(p["pair"]); used.add(p["location"])
        if sum(1 for q in pick if q in {x["pair"] for x in train if x["cloud_class"] == cls}) >= k: break
print("pairs:", [p.split("/")[-1][:34] for p in pick], flush=True)
loc = {p: [] for p in pick}
import glob
for f in sorted(glob.glob(os.path.join(H, TR, "*_meta.json"))):
    sh = os.path.basename(f)[:-10]
    for k, n in enumerate(json.load(open(f))):
        if n in loc: loc[n].append((sh, k))
SESS = requests.Session(); _H = {}
def header(path):
    if path not in _H:
        r = SESS.get(hf_hub_url(REPO, f"{TR}/{path}", repo_type="dataset"), headers={"Range": "bytes=0-255"}, allow_redirects=True, timeout=120)
        h = r.content; _H[path] = (r.url, 10 + int.from_bytes(h[8:10], "little"))
    return _H[path]
def tile(sh, k):
    u, hl = header(f"{sh}_clear.npy"); n = 3 * 256 * 256 * 2; off = hl + k * n
    for t in range(4):
        r = SESS.get(u, headers={"Range": f"bytes={off}-{off + n - 1}"}, timeout=120)
        if r.status_code == 206 and len(r.content) == n: return np.frombuffer(r.content, "<u2").reshape(3, 256, 256)
        _H.clear(); time.sleep(2 ** t); u, hl = header(f"{sh}_clear.npy")
    raise RuntimeError("range read failed")
small = {}
def sidyx(sh):
    if sh not in small:
        small[sh] = tuple(np.load(hf_hub_download(REPO, f"{TR}/{sh}_{f}.npy", repo_type="dataset", local_dir=H)) for f in ("sid", "yx"))
    return small[sh]
X, meta = [], []
for pair in pick:
    c = loc[pair]; order = np.unique(np.linspace(0, len(c) - 1, min(len(c), 400)).round().astype(int)); got = 0
    for oi in order:
        if got >= 170: break
        sh, k = c[oi]; u16 = tile(sh, k); R = LD.refl(u16)
        if (u16.min(0) == 0).mean() >= 0.01 or (R.mean(0) > 0.5).mean() >= 0.02: continue
        sid, yx = sidyx(sh); X.append(np.array(u16)); meta.append({"pair": pair, "sid": str(sid[k]), "yx": np.asarray(yx[k]).tolist(), "shard": sh, "tile": int(k)})
        got += 1
    print(f"  {pair.split('/')[-1][:44]}: {got}", flush=True)
os.makedirs("ft", exist_ok=True); np.save("ft/clear_u16.npy", np.stack(X)); json.dump({"pairs": pick, "tiles": meta}, open("ft/meta.json", "w"))
names = sorted({p.split("/")[-1] for p in pick})
snapshot_download(REPO, repo_type="dataset", local_dir=H, max_workers=8,
                  allow_patterns=[f"04_models_and_runs/r34/sar_store/*{x}*" for x in names] + [f"03_liss4_dem/dem_store/*{x}*" for x in names])
print("ft subset:", len(meta), "tiles from", len(pick), "train pairs")
