"""Check every tile of the `pool` and `curated` configs of khamirdesai/Akash-LISS4-CR, one by one, against the archive.

For each archive shard the source arrays are streamed from the archive mirror and their sha256 is checked against the
original archive's listing, so the comparison is against the original bytes. Each release Parquet file is streamed,
its sha256 checked against the Hub, and every row decoded: cloudy, clear and alpha must equal the source arrays at
shard_tile exactly (dtype, shape, values); radar and terrain must equal the training crop of the scene's stores;
curated's coherence, weight and harmonisation must equal the source; every metadata column must equal the index row.
Each index row must appear exactly once. Nothing is written to disk but the results. Resumable.

    [PART=k/n] python3 -I verify_tiles.py <out dir> <index dir> <listing.json> [workers]"""
import collections, hashlib, io, json, os, sys, threading, time
from urllib.parse import quote
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pyarrow as pa, pyarrow.parquet as pq, requests
from huggingface_hub import HfApi

MIRROR, REL = "khamirdesai/Akash-LISS4-CR-archive", "khamirdesai/Akash-LISS4-CR"
OUT, IDX, LISTING = sys.argv[1:4]
WORKERS = int(sys.argv[4]) if len(sys.argv) > 4 else 4
SAR_STORE, DEM_STORE, DOWN, S = "04_models_and_runs/r34/sar_store", "03_liss4_dem/dem_store", 4, 64
CA = os.environ.get("REQUESTS_CA_BUNDLE", True)
SPLIT_NAME = {"train": "train", "val": "validation", "test_pair": "test_pair"}
META = ["pair_id", "pair_name", "location", "clear_date", "cloudy_date", "cloud_class", "y", "x", "archive_shard", "shard_tile"]
os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "verify_tiles.log"), "a", buffering=1)
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, file=LOG, flush=True)
RES = os.path.join(OUT, "verify_tiles.jsonl")
src = {r["path"]: r for r in json.load(open(LISTING))}
tl = threading.local()


def fetch(repo, path, size, sha256):
    """Stream one file into memory; return its bytes after checking size and sha256."""
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{quote(path, safe='/')}"     # paths may hold "?" or spaces
    for t in range(12):
        try:
            if not hasattr(tl, "s"): tl.s = requests.Session(); tl.s.verify = CA
            buf, n, h = bytearray(size), 0, hashlib.sha256()
            with tl.s.get(url, stream=True, timeout=(30, 300)) as r:
                if r.status_code == 429: time.sleep(int(r.headers.get("Retry-After", 60)) + 1); continue
                r.raise_for_status()
                for c in r.iter_content(1 << 22):
                    buf[n:n + len(c)] = c; n += len(c); h.update(c)
            if n != size: raise IOError(f"short read {n}/{size}")
            return buf, h.hexdigest() == sha256
        except Exception as e:
            log(f"retry {t + 1} {path}: {type(e).__name__} {str(e)[:160]}"); time.sleep(min(300, 10 * 2 ** t))
    raise RuntimeError(f"download failed {repo}/{path}")


def npy(b):
    """Zero-copy view of an .npy file held in memory."""
    f = io.BytesIO(b[:1 << 16]); v = np.lib.format.read_magic(f)
    shape, fortran, dt = (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(f)
    a = np.frombuffer(b, dt, count=int(np.prod(shape)), offset=f.tell())
    return a.reshape(shape, order="F" if fortran else "C")


class Stores:
    """Per-scene radar and terrain stores, each fetched and hash-checked once, kept while their pair is in use."""
    def __init__(self, keep=12): self.d, self.lock, self.keep, self.busy, self.bad = collections.OrderedDict(), threading.Lock(), keep, {}, []

    def get(self, store, pair):
        p = f"{store}/{pair.replace('/', '__')}.npy"
        with self.lock:
            ev = self.busy.get(p)
            if ev is None and p not in self.d: self.busy[p] = ev = threading.Event(); mine = True
            else: mine = False
        if mine:
            b, ok = fetch(MIRROR, p, src[p]["size"], src[p]["sha256"])
            if not ok: self.bad.append(p)
            with self.lock:
                self.d[p] = npy(b); self.busy.pop(p).set()
                while len(self.d) > self.keep: self.d.popitem(last=False)
        elif ev is not None: ev.wait()
        with self.lock:
            if p not in self.d: return self.get(store, pair)   # evicted meanwhile; fetch again
            self.d.move_to_end(p); return self.d[p]


stores = Stores(int(os.environ.get("STORE_KEEP", "6")))


def crop(a, y, x):
    y0, x0 = int(y) // DOWN, int(x) // DOWN
    c = np.asarray(a[:, max(0, y0):y0 + S, max(0, x0):x0 + S], np.float32)
    padded = c.shape[1] < S or c.shape[2] < S
    if padded:
        c = np.pad(c, ((0, 0), (0, S - c.shape[1]), (0, S - c.shape[2])), mode="edge") if c.shape[1] and c.shape[2] else np.zeros((2, S, S), np.float32)
    return c.astype(np.float16), padded


def same(b, ref):
    g = npy(b)
    return g.dtype == ref.dtype and g.shape == ref.shape and np.array_equal(g, ref)


def check(job):
    cfg, shard, files = job
    idx = IX[cfg]; rows = idx.iloc[G[cfg][shard]]
    kinds = ["cloudy", "clear", "alpha"] + (["coh", "w", "hab"] if cfg == "curated" else [])
    rep = {"cfg": cfg, "shard": shard, "rows": 0, "src_hash_bad": [], "rel_hash_bad": [], "bad": [], "missing_rows": 0,
           "qa": collections.Counter()}
    with ThreadPoolExecutor(len(kinds) + len(files)) as ex:
        fs = {k: ex.submit(fetch, MIRROR, f"{shard}_{k}.npy", src[f"{shard}_{k}.npy"]["size"], src[f"{shard}_{k}.npy"]["sha256"]) for k in kinds}
        rf = {n: ex.submit(fetch, REL, n, TREE[n][0], TREE[n][1]) for n in files}
        A = {}
        for k, f in fs.items():
            b, ok = f.result(); A[k] = npy(b)
            if not ok: rep["src_hash_bad"].append(k)
        R = {}
        for n, f in rf.items():
            b, ok = f.result(); R[n] = b
            if not ok: rep["rel_hash_bad"].append(n)
    if os.environ.get("NEGTEST"):                    # self-test: flip one bit of one source tile; that tile must fail
        A["clear"] = A["clear"].copy(); A["clear"][int(rows.shard_tile.iloc[0]), 0, 0, 0] ^= 1
    seen = []
    for n, b in R.items():
        pf = pq.ParquetFile(pa.BufferReader(pa.py_buffer(b)))
        for g in range(pf.num_row_groups):
            for r in pf.read_row_group(g).to_pylist():
                i, t = r["index_row"], r["shard_tile"]; seen.append(i); m = idx.iloc[i]; bad = []
                for c in META:
                    if r[c] != (int(m[c]) if c in ("y", "x", "shard_tile") else m[c]): bad.append(c)
                if cfg == "curated" and (r["split"] != m["split"] or not n.startswith(f"data/curated/{SPLIT_NAME[m['split']]}/")): bad.append("split")
                if m["archive_shard"] != shard: bad.append("wrong_shard")
                for c in ("cloudy", "clear", "alpha"):
                    if not same(r[c], A[c][t]): bad.append(c)
                for c, st in (("radar", SAR_STORE), ("terrain", DEM_STORE)):
                    ref, padded = crop(stores.get(st, m["pair_name"]), m["y"], m["x"])
                    if not same(r[c], ref): bad.append(c)
                    rep["qa"][f"{c}_edge_padded"] += padded
                    if not np.isfinite(ref).all(): rep["qa"][f"{c}_nonfinite"] += 1
                if cfg == "curated":
                    if not (r["coherent"] == A["coh"][t] and r["weight"] == A["w"][t]): bad.append("coherent/weight")
                    if not np.array_equal(np.asarray(r["harmonisation_gain_bias"], np.float32), A["hab"][t].astype(np.float32)): bad.append("harmonisation")
                cl, cr, al = A["cloudy"][t], A["clear"][t], A["alpha"][t]
                rep["qa"]["cloudy_over_10bit"] += int(cl.max() > 1023); rep["qa"]["clear_over_10bit"] += int(cr.max() > 1023)
                rep["qa"]["clear_all_zero"] += int(not cr.any()); rep["qa"]["alpha_out_of_0_1"] += int(not (np.isfinite(al).all() and al.min() >= 0 and al.max() <= 1))
                if bad: rep["bad"].append([i, bad])
                rep["rows"] += 1
    want = set(int(x) for x in rows.index_row)
    rep["missing_rows"] = len(want - set(seen)); rep["extra_or_dup_rows"] = len(seen) - len(set(seen)) + len(set(seen) - want)
    rep["bad_count"] = len(rep["bad"]); rep["bad"] = rep["bad"][:5]; rep["qa"] = dict(rep["qa"])
    rep["ok"] = not (rep["src_hash_bad"] or rep["rel_hash_bad"] or rep["bad_count"] or rep["missing_rows"] or rep["extra_or_dup_rows"])
    return rep


def safe(job):
    try: return check(job)
    except Exception as e: log(f"error {job[1]}: {type(e).__name__} {str(e)[:300]} (left for the next run)")


IX, G, jobs = {}, {}, []
for cfg in ("curated", "pool"):
    d = pq.read_table(os.path.join(IDX, f"{cfg}.parquet")).to_pandas(); d["index_row"] = np.arange(len(d), dtype=np.int64)
    IX[cfg] = d; G[cfg] = d.groupby("archive_shard").indices
    shards = sorted(G[cfg]); rank = {s: k for k, s in enumerate(shards)}
    for s in shards:
        k = rank[s]
        files = [f"data/pool/train-{k:05d}-of-{len(shards):05d}.parquet"] if cfg == "pool" else \
            [f"data/curated/{SPLIT_NAME[p]}/{SPLIT_NAME[p]}-{k:05d}.parquet" for p in sorted(d.split.iloc[G[cfg][s]].unique())]
        jobs.append((cfg, s, files))
jobs.sort(key=lambda j: (IX[j[0]].pair_name.iloc[G[j[0]][j[1]][0]], j[1]))     # one pair at a time keeps its stores warm
TREE = {f.path: (f.size, f.lfs.sha256) for f in HfApi().list_repo_tree(REL, repo_type="dataset", recursive=True, path_in_repo="data")
        if getattr(f, "lfs", None) and f.path.split("/")[1] in ("pool", "curated")}
expected = {n for _, _, fs in jobs for n in fs}
part, nparts = map(int, os.environ.get("PART", "0/1").split("/"))   # contiguous slices keep each pair in one process
mine = jobs[part * len(jobs) // nparts:(part + 1) * len(jobs) // nparts]
done = {(j["cfg"], j["shard"]) for j in map(json.loads, open(RES))} if os.path.exists(RES) else set()
todo = [j for j in mine if (j[0], j[1]) not in done][: int(os.environ.get("LIMIT", 0)) or None]
log(f"start: {len(jobs)} shards ({len(expected)} release files, Hub has {len(TREE)}; missing {len(expected - set(TREE))}, "
    f"unexpected {len(set(TREE) - expected)}); {len(todo)} to check")
out = open(RES, "a", buffering=1); lock = threading.Lock(); t0 = time.time(); n_rows = 0
with ThreadPoolExecutor(WORKERS) as ex:
    for k, rep in enumerate(ex.map(safe, todo)):
        if rep is None: continue
        with lock:
            out.write(json.dumps(rep) + "\n"); n_rows += rep["rows"]
        if not rep["ok"]: log("FAIL", json.dumps(rep))
        if k % 20 == 0:
            el = time.time() - t0; log(f"{k + 1}/{len(todo)} shards, {n_rows:,} tiles checked, {n_rows / el:.0f} tiles/s, "
                                       f"ETA {(len(todo) - k - 1) * el / (k + 1) / 3600:.1f} h; store hash failures {len(stores.bad)}")
log(f"store hash failures: {stores.bad}")
log("all done")
