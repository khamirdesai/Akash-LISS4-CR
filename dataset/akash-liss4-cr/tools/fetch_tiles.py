"""Fetch any selection of Akash-LISS4-CR training tiles (curated set or extended pool) straight from the project
archive, without downloading whole shards.

    python fetch_tiles.py --index curated --split train --limit 2000 --out my_tiles.npz
    python fetch_tiles.py --index pool --cloud-class heavy --location P112_R52_DC --limit 500 --aux --out pool_sample.npz

The index (index/curated.parquet, index/pool.parquet in khamirdesai/Akash-LISS4-CR) lists every DISTINCT tile once,
with the archive shard that holds it and its row in that shard; the pool index already excludes every tile that shares
an acquisition with the test pairs. This script reads each selected tile with HTTP range requests from
khamirdesai/Akash-LISS4-CR-archive (the project archive, mirrored with identical paths) and writes one .npz with

    cloudy, clear   uint16 [N,3,256,256]   LISS-IV B2/B3/B4 (green, red, NIR), 10-bit DN (divide by 1023 for [0,1])
    alpha           float16 [N,256,256]    cloud opacity of the cloudy tile, [0,1]
    radar, terrain  float32 [N,2,S,S]      with --aux: Sentinel-1 VV/VH gamma0 and elevation/hillshade, cropped exactly as
                                           the training code crops them (liss4_sar.sar_tile, liss4_geo.dem_tile);
                                           S = 64 (native 20 m) or 256 with --aux-size 256 (resized as in training)
    plus the index columns of every tile (pair_id, location, dates, cloud_class, split, y, x, archive_shard, shard_tile)

Requires: numpy, pandas, pyarrow, requests, huggingface_hub; opencv-python for --aux-size 256.
Source: NRSC, ISRO/DOS (www.nrsc.gov.in). Non-commercial use only; see LICENSE.md."""
import argparse, ast, io, json, os, struct
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, requests
from huggingface_hub import hf_hub_download

RELEASE = "khamirdesai/Akash-LISS4-CR"; ARCHIVE = "khamirdesai/Akash-LISS4-CR-archive"
URL = f"https://huggingface.co/datasets/{ARCHIVE}/resolve/main/"
SAR_STORE, DEM_STORE, DOWN, ELEV_HEADROOM = "04_models_and_runs/r34/sar_store", "03_liss4_dem/dem_store", 4, 1.5
_hdr = {}


def _get(path, a, b, tries=4):
    for t in range(tries):
        try:
            r = requests.get(URL + path, headers={"Range": f"bytes={a}-{b}"}, timeout=120)
            if r.status_code in (200, 206) and len(r.content) == b - a + 1: return r.content
        except requests.RequestException:
            pass
    raise IOError(f"range read failed: {path} [{a}, {b}]")


def header(path):
    """(dtype, shape, data offset) of a remote .npy, read from its first bytes"""
    if path not in _hdr:
        h = _get(path, 0, 1023); assert h[:6] == b"\x93NUMPY", path
        if h[6] == 1: n, off = struct.unpack("<H", h[8:10])[0], 10
        else: n, off = struct.unpack("<I", h[8:12])[0], 12
        d = ast.literal_eval(h[off:off + n].decode("latin1"))
        _hdr[path] = (np.dtype(d["descr"]), tuple(d["shape"]), off + n)
    return _hdr[path]


def read_row(path, i):
    dt, shape, off = header(path); per = int(np.prod(shape[1:])) * dt.itemsize
    return np.frombuffer(_get(path, off + i * per, off + (i + 1) * per - 1), dt).reshape(shape[1:])


def aux_tile(store, pair_name, y, x, size, cache, elev=False):
    f = f"{store}/{pair_name.replace('/', '__')}.npy"
    if f not in cache:
        try: cache[f] = np.load(hf_hub_download(ARCHIVE, f, repo_type="dataset"), mmap_mode="r")
        except Exception: cache[f] = None                      # the scene has no store: the model sees zeros
    a = cache[f]; s = 256 // DOWN
    if a is None: return np.zeros((2, size, size), np.float32)
    y0, x0 = int(y) // DOWN, int(x) // DOWN
    c = np.asarray(a[:, max(0, y0):y0 + s, max(0, x0):x0 + s], np.float32)
    if c.shape[1] < s or c.shape[2] < s:
        c = np.pad(c, ((0, 0), (0, s - c.shape[1]), (0, s - c.shape[2])), mode="edge") if c.shape[1] and c.shape[2] \
            else np.zeros((2, s, s), np.float32)
    if size != s:
        import cv2
        c = np.stack([cv2.resize(c[k], (size, size)) for k in range(2)]).astype(np.float32)
    if elev:
        c[0] /= ELEV_HEADROOM; c = np.clip(c, 0, 1)
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", choices=["curated", "pool"], required=True)
    ap.add_argument("--split", help="curated: train, val or test_pair; pool: pool")
    ap.add_argument("--location"); ap.add_argument("--cloud-class", choices=["heavy", "moderate", "light"])
    ap.add_argument("--limit", type=int, default=1000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--aux", action="store_true"); ap.add_argument("--aux-size", type=int, default=64, choices=[64, 256])
    ap.add_argument("--threads", type=int, default=16); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    df = pd.read_parquet(hf_hub_download(RELEASE, f"index/{a.index}.parquet", repo_type="dataset"))
    if a.split: df = df[df.split == a.split]
    if a.location: df = df[df.location == a.location]
    if a.cloud_class: df = df[df.cloud_class == a.cloud_class]
    if len(df) > a.limit: df = df.sample(a.limit, random_state=a.seed)
    df = df.sort_values(["archive_shard", "shard_tile"]).reset_index(drop=True)
    print(f"fetching {len(df):,} tiles from {df.archive_shard.nunique()} shards")
    jobs = [(r.archive_shard, int(r.shard_tile)) for r in df.itertuples()]
    with ThreadPoolExecutor(a.threads) as ex:
        out = {k: np.stack(list(ex.map(lambda j: read_row(f"{j[0]}_{k}.npy", j[1]), jobs))) for k in ("cloudy", "clear", "alpha")}
    if a.aux:
        cache = {}
        out["radar"] = np.stack([aux_tile(SAR_STORE, r.pair_name, r.y, r.x, a.aux_size, cache) for r in df.itertuples()])
        out["terrain"] = np.stack([aux_tile(DEM_STORE, r.pair_name, r.y, r.x, a.aux_size, cache, elev=True) for r in df.itertuples()])
    meta = {c: df[c].to_numpy() for c in df.columns}
    np.savez(a.out, **out, **{f"meta_{c}": v for c, v in meta.items()})
    print("wrote", a.out, {k: (v.shape, str(v.dtype)) for k, v in out.items()})


if __name__ == "__main__":
    main()
