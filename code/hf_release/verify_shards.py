"""Download every published Parquet shard anonymously, one at a time, and compare every array bit for bit with the
arrays the paper scored. usage: python3 -I verify_shards.py <scratchpad>"""
import io, json, os, sys
import numpy as np, pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, HfApi
S = sys.argv[1]; REPO = "khamirdesai/Akash-LISS4-CR"; T = f"{S}/testset"; P = f"{S}/dspkg/akash-liss4-cr"
dec = lambda b: np.load(io.BytesIO(b), allow_pickle=False)
files = sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset") if f.startswith("data/"))
A = {k: np.load(f"{T}/{k}.npy", mmap_mode="r") for k in ("cloudy", "target", "cloudmask", "sar", "dem")}
R = {"cloudy": np.load(f"{S}/realset/cloudy_u16.npy", mmap_mode="r"), "clear_partner": np.load(f"{S}/realset/clear_u16.npy", mmap_mode="r"),
     "alpha": np.load(f"{S}/realset/alpha.npy", mmap_mode="r"), "scoring_mask": np.load(f"{P}/test_realcloud/mask.npy", mmap_mode="r")}
meta = json.load(open(f"{P}/test/meta.json")); rmeta = json.load(open(f"{P}/test_realcloud/meta.json"))
rep = {"files": len(files), "benchmark_rows": 0, "realcloud_rows": 0, "mismatch": [], "meta_mismatch": 0}
seen = {"benchmark": set(), "realcloud": set()}
for f in files:
    p = hf_hub_download(REPO, f, repo_type="dataset", local_dir=f"{S}/hfrel/verify_ds/dl")
    t = pq.read_table(p).to_pylist(); cfg = f.split("/")[1]
    for r in t:
        i = r["tile_index"]; seen[cfg].add(i)
        cols = {"cloudy": "cloudy", "target": "target", "cloud_opacity": "cloudmask", "radar": "sar", "terrain": "dem"} if cfg == "benchmark" \
            else {k: k for k in R}
        for c, k in cols.items():
            ref = A[k][i] if cfg == "benchmark" else R[k][i]; got = dec(r[c])
            if got.dtype != ref.dtype or got.shape != ref.shape or not np.array_equal(got, ref): rep["mismatch"].append((cfg, i, c))
        m = meta[i] if cfg == "benchmark" else rmeta[i]
        if r["pair_name"] != m["pair"]: rep["meta_mismatch"] += 1
        rep[f"{cfg}_rows"] += 1
    os.remove(p); print(f, len(t), "rows ok so far:", not rep["mismatch"], flush=True)
rep["benchmark_indices_complete"] = seen["benchmark"] == set(range(3008))
rep["realcloud_indices_complete"] = seen["realcloud"] == set(range(259))
json.dump(rep, open(f"{S}/hfrel/verify_ds/verify_shards.json", "w"), indent=1); print(json.dumps(rep))
