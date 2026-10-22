"""Build the `pool` and `curated` configs of khamirdesai/Akash-LISS4-CR from the project archive: every distinct tile
listed in index/{pool,curated}.parquet, with its cloudy and clear LISS-IV arrays, cloud opacity, and the radar and
terrain crops the training code uses. One Parquet file per archive shard; resumable (files already in the repo are
skipped).

    HF_TOKEN=... python3 -I build_pool.py <work dir> <index dir> pool|curated [--dry N]

Arrays are .npy bytes (decode with numpy.load(io.BytesIO(b))), exactly the archive's values:
  cloudy, clear  uint16 [3,256,256]   LISS-IV B2/B3/B4 (G/R/NIR), 10-bit DN
  alpha          float16 [256,256]    cloud opacity of the cloudy tile
  radar          float16 [2,64,64]    Sentinel-1 VV, VH gamma0 store values at 20 m (the training crop before resizing)
  terrain        float16 [2,64,64]    elevation (stored with 1.5 headroom) and hillshade at 20 m, same crop
curated also carries coherent (uint8), weight (uint8) and harmonisation_gain_bias [3,2] (per band)."""
import io, os, shutil, sys, threading, time, queue, collections
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download

SRC, DST = "Earther/research10-archive", "khamirdesai/Akash-LISS4-CR"
WORK, IDX, WHICH = sys.argv[1], sys.argv[2], sys.argv[3]
DRY = int(sys.argv[sys.argv.index("--dry") + 1]) if "--dry" in sys.argv else 0
SAR_STORE, DEM_STORE, DOWN, S = "04_models_and_runs/r34/sar_store", "03_liss4_dem/dem_store", 4, 64
FILES_PER_COMMIT = int(os.environ.get("FILES_PER_COMMIT", "16" if WHICH == "pool" else "4"))
STORE_CACHE_BYTES = int(float(os.environ.get("STORE_CACHE_GB", "3")) * 10**9)
api = HfApi(token=os.environ.get("HF_TOKEN"))
os.makedirs(WORK, exist_ok=True)
LOG = open(os.path.join(WORK, f"build_{WHICH}.log"), "a", buffering=1)
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, file=LOG, flush=True)
SPLIT_NAME = {"train": "train", "val": "validation", "test_pair": "test_pair"}

idx = pq.read_table(os.path.join(IDX, f"{WHICH}.parquet")).to_pandas()
idx["index_row"] = np.arange(len(idx), dtype=np.int64)
groups = idx.groupby("archive_shard").indices          # archive shard -> row positions in the index
shards = sorted(groups)
rank = {s: k for k, s in enumerate(shards)}


def out_names(shard):
    k = rank[shard]
    if WHICH == "pool":
        return {"pool": f"data/pool/train-{k:05d}-of-{len(shards):05d}.parquet"}
    sp = sorted(idx.split.iloc[groups[shard]].unique())
    return {s: f"data/curated/{SPLIT_NAME[s]}/{SPLIT_NAME[s]}-{k:05d}.parquet" for s in sp}


have = set()
if not DRY:
    try: have = {f.path for f in api.list_repo_tree(DST, repo_type="dataset", recursive=True, path_in_repo=f"data/{WHICH}") if getattr(f, "size", None) is not None}
    except Exception: pass                                 # nothing uploaded yet
todo = [s for s in shards if not set(out_names(s).values()) <= have][: DRY or None]
log(f"start {WHICH}: {len(shards)} archive shards, {len(todo)} to build, {len(have)} files already in the repo")


def dl(path, d):
    for t in range(8):
        try: return hf_hub_download(SRC, path, repo_type="dataset", local_dir=d)
        except Exception as e:
            log(f"retry download {path}: {type(e).__name__} {str(e)[:200]}"); time.sleep(min(600, 15 * 2 ** t))
    raise RuntimeError(f"download failed {path}")


class Stores:
    """LRU cache of per-scene radar and terrain stores (float16 [2, H/4, W/4])."""
    def __init__(self): self.d = os.path.join(WORK, f"stores_{WHICH}"); os.makedirs(self.d, exist_ok=True); self.lru = collections.OrderedDict(); self.lock = threading.Lock()

    def get(self, store, pair_name):
        f = f"{store}/{pair_name.replace('/', '__')}.npy"
        with self.lock:
            if f in self.lru: self.lru.move_to_end(f); return self.lru[f][0]
        p = dl(f, self.d); a = np.load(p, mmap_mode="r")
        with self.lock:
            self.lru[f] = (a, p, os.path.getsize(p))
            while sum(v[2] for v in self.lru.values()) > STORE_CACHE_BYTES and len(self.lru) > 2:
                _, (_, op, _) = self.lru.popitem(last=False); os.remove(op)
        return a


stores = Stores()


def crop(a, y, x):
    """The training crop (liss4_sar.sar_tile / liss4_geo.dem_tile, as in tools/fetch_tiles.py) at native 20 m."""
    y0, x0 = int(y) // DOWN, int(x) // DOWN
    c = np.asarray(a[:, max(0, y0):y0 + S, max(0, x0):x0 + S], np.float32)
    if c.shape[1] < S or c.shape[2] < S:
        c = np.pad(c, ((0, 0), (0, S - c.shape[1]), (0, S - c.shape[2])), mode="edge") if c.shape[1] and c.shape[2] else np.zeros((2, S, S), np.float32)
    return c.astype(np.float16)


def npy(a):
    b = io.BytesIO(); np.save(b, np.ascontiguousarray(a), allow_pickle=False); return b.getvalue()


def fetch(shard):
    d = os.path.join(WORK, f"src_{WHICH}", str(rank[shard]))
    kinds = ["cloudy", "clear", "alpha"] + (["coh", "w", "hab"] if WHICH == "curated" else [])
    with ThreadPoolExecutor(len(kinds)) as ex:
        paths = dict(zip(kinds, ex.map(lambda k: dl(f"{shard}_{k}.npy", d), kinds)))
    return d, paths


def build(shard, d, paths):
    rows = idx.iloc[groups[shard]].sort_values("shard_tile")
    A = {k: np.load(p, mmap_mode="r") for k, p in paths.items()}
    outs = {}
    for split, name in out_names(shard).items():
        r = rows if WHICH == "pool" else rows[rows.split == split]
        t = r.shard_tile.to_numpy()
        cols = {"index_row": r.index_row.to_numpy(), "pair_id": r.pair_id.tolist(), "pair_name": r.pair_name.tolist(),
                "location": r.location.tolist(), "clear_date": r.clear_date.tolist(), "cloudy_date": r.cloudy_date.tolist(),
                "cloud_class": r.cloud_class.tolist(), "y": r.y.to_numpy(np.int32), "x": r.x.to_numpy(np.int32),
                "archive_shard": r.archive_shard.tolist(), "shard_tile": t.astype(np.int32),
                "cloudy": [npy(A["cloudy"][i]) for i in t], "clear": [npy(A["clear"][i]) for i in t], "alpha": [npy(A["alpha"][i]) for i in t],
                "radar": [npy(crop(stores.get(SAR_STORE, n), yy, xx)) for n, yy, xx in zip(r.pair_name, r.y, r.x)],
                "terrain": [npy(crop(stores.get(DEM_STORE, n), yy, xx)) for n, yy, xx in zip(r.pair_name, r.y, r.x)]}
        if WHICH == "curated":
            cols["split"] = r.split.tolist()
            cols["coherent"] = A["coh"][t].astype(np.uint8); cols["weight"] = A["w"][t].astype(np.uint8)
            cols["harmonisation_gain_bias"] = [A["hab"][i].astype(np.float32).tolist() for i in t]
        tab = pa.table(cols)
        local = os.path.join(WORK, f"out_{WHICH}", name); os.makedirs(os.path.dirname(local), exist_ok=True)
        pq.write_table(tab, local, compression="zstd", compression_level=3, row_group_size=64)
        outs[name] = local
    shutil.rmtree(d, ignore_errors=True)
    return outs, len(rows)


upq = queue.Queue(maxsize=3); stats = {"files": 0, "rows": 0, "bytes": 0}; t0 = time.time()


def uploader():
    pend = []
    while True:
        item = upq.get()
        if item is not None: pend.append(item)
        if pend and (item is None or len(pend) >= FILES_PER_COMMIT):
            ops = [CommitOperationAdd(path_in_repo=n, path_or_fileobj=p) for outs, _ in pend for n, p in outs.items()]
            if not DRY:
                for t in range(8):
                    try:
                        api.create_commit(DST, ops, repo_type="dataset", num_threads=8,
                                          commit_message=f"{WHICH}: {len(ops)} shard files ({', '.join(os.path.basename(o.path_in_repo) for o in ops[:2])}...)")
                        break
                    except Exception as e:
                        log(f"retry commit: {type(e).__name__} {str(e)[:200]}"); time.sleep(min(600, 15 * 2 ** t))
                else: raise RuntimeError("commit failed")
                for outs, _ in pend:
                    for p in outs.values(): os.remove(p)
            stats["files"] += len(ops); stats["rows"] += sum(n for _, n in pend)
            el = time.time() - t0
            left = sum(len(groups[s]) for s in todo) - stats["rows"]
            log(f"{stats['files']} files, {stats['rows']:,} tiles uploaded; {stats['rows'] / el:.0f} tiles/s; ETA {left / max(stats['rows'] / el, 1e-9) / 3600:.1f} h")
            pend = []
        if item is None: return


def wait_for_disk(gb=4):
    while shutil.disk_usage(WORK).free < gb * 10**9:
        log(f"waiting for disk: {shutil.disk_usage(WORK).free / 1e9:.1f} GB free"); time.sleep(60)


up = threading.Thread(target=uploader, daemon=True); up.start()
try:
    with ThreadPoolExecutor(2) as pre:
        futs = [pre.submit(fetch, s) for s in todo[:2]]
        for i, shard in enumerate(todo):
            d, paths = futs[i].result()
            if i + 2 < len(todo): futs.append(pre.submit(fetch, todo[i + 2]))
            wait_for_disk()
            upq.put(build(shard, d, paths))
finally:                                   # on any error, flush what is built and exit so the watchdog restarts the job
    upq.put(None); up.join()
log("all done")
