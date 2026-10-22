"""Re-score the flagship release model on all 3,008 benchmark tiles, everything read from the Hub anonymously, and
compare each tile's PSNR with the paper's stored per-tile score (metadata/benchmark_scores/R44_(shipped).json).
Resumable per Parquet file.

    python3 -I rescore_release.py <out dir> [threads]"""
import io, json, os, sys, time
import numpy as np, pyarrow as pa, pyarrow.parquet as pq, requests, torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

DS, MODELS = "khamirdesai/Akash-LISS4-CR", "khamirdesai/Akash-LISS4-CR-models"
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
CA = os.environ.get("REQUESTS_CA_BUNDLE", True)
sys.path.insert(0, snapshot_download(MODELS, allow_patterns="akash_cr/*")); import akash_cr as A
net = A.load("release/stage1_fusionnet_R44")
ref = {r["i"]: r["psnr"] for r in json.load(open(hf_hub_download(DS, "metadata/benchmark_scores/R44_(shipped).json", repo_type="dataset")))["rows"]}
RES = os.path.join(OUT, "rescore.jsonl")
done = {json.loads(l)["file"] for l in open(RES)} if os.path.exists(RES) else set()
files = sorted(f for f in HfApi().list_repo_files(DS, repo_type="dataset") if f.startswith("data/benchmark/"))
t = lambda b: torch.from_numpy(np.load(io.BytesIO(b)).astype("float32"))
out = open(RES, "a", buffering=1)
for f in files:
    if f in done: continue
    t0 = time.time()
    b = requests.get(f"https://huggingface.co/datasets/{DS}/resolve/main/{f}", timeout=600, verify=CA).content
    rows, got = pq.read_table(pa.BufferReader(b)).to_pylist(), []
    with torch.no_grad():
        for k in range(0, len(rows), 8):
            g = rows[k:k + 8]
            st = lambda c: torch.stack([t(r[c]) for r in g])
            pred = A.reconstruct(net, st("cloudy"), st("radar"), st("terrain"), st("cloud_opacity")[:, None])
            mse = ((pred - st("target")) ** 2).flatten(1).mean(1)
            got += [(r["tile_index"], float(10 * torch.log10(1 / m))) for r, m in zip(g, mse)]
    out.write(json.dumps({"file": f, "tiles": [[i, round(p, 6), round(ref[i], 6)] for i, p in got], "sec": round(time.time() - t0, 1)}) + "\n")
    print(f, len(got), f"max |diff| {max(abs(p - ref[i]) for i, p in got):.6f}", flush=True)
R = [x for l in open(RES) for x in json.loads(l)["tiles"]]
s = {"tiles": len(R), "distinct": len({x[0] for x in R}), "mean_psnr": float(np.mean([x[1] for x in R])),
     "paper_mean_psnr": float(np.mean([x[2] for x in R])), "max_abs_tile_diff": float(max(abs(x[1] - x[2]) for x in R)),
     "tiles_within_1e-3_dB": int(sum(abs(x[1] - x[2]) <= 1e-3 for x in R))}
json.dump(s, open(os.path.join(OUT, "rescore_summary.json"), "w"), indent=1); print(json.dumps(s))
