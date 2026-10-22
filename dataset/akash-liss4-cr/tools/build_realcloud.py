"""Rebuild the real-cloud test subset's tile arrays from the curated validation shards.

    python tools/build_realcloud.py --root <dataset_root>

Reads test_realcloud/meta.json (source shard and tile of each of the 259 tiles) and writes
test_realcloud/cloudy_u16.npy and clear_u16.npy. The scoring mask (test_realcloud/mask.npy) ships
with the package: the larger of the tile's `alpha` and the reference detector's cloud probability.
"""
import os, json, argparse
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); a = ap.parse_args()
T = os.path.join(a.root, "test_realcloud"); meta = json.load(open(os.path.join(T, "meta.json")))
src = os.path.join(a.root, "curated", "val"); cache = {}
def load(shard, f):
    k = (shard, f)
    if k not in cache: cache[k] = np.load(os.path.join(src, f"{shard}_{f}.npy"), mmap_mode="r")
    return cache[k]
cl = np.zeros((len(meta), 3, 256, 256), np.uint16); cr = np.zeros_like(cl)
for j, m in enumerate(meta):
    cl[j] = load(m["source_shard"], "cloudy")[m["source_tile"]]; cr[j] = load(m["source_shard"], "clear")[m["source_tile"]]
np.save(os.path.join(T, "cloudy_u16.npy"), cl); np.save(os.path.join(T, "clear_u16.npy"), cr)
print(f"wrote {len(meta)} tiles to {T}")
